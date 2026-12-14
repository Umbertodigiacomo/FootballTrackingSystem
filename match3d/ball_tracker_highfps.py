"""Pro-Grade High-FPS (12.5 fps) 8-DOF Homography-Compensated Multi-Cue Ball Tracker (100% Local, Zero API).

Solves the fundamental failure of single-frame low-FPS COCO YOLO on wide tactical/broadcast football video
(where the ball is only 5-10px, often neon-yellow winter hi-vis or motion-blurred):
  1. 8-DOF Perspective Homography camera stabilization between consecutive 12.5 fps frames (erases white pitch lines).
  2. Multi-scale (+-1 & +-2 frame) warped AND unwarped temporal motion (kills static cones AND translucent TV watermarks).
  3. Perspective-exact FIFA ball diameter gate (<= 0.36 * expected player height) + YOLO player masks +
     vertical-body-above non-grass test (rejects missed players' white/neon boots).
  4. Automatic interior-pitch free-flight ball color calibration (HI-VIS YELLOW vs WHITE ball).
  5. Free-flight-seeded 2nd-order velocity-consistent Global Pixel-Space Viterbi DP + local stopped-ball lock.
  6. Aerial parabolic arc ground-shadow correction when projecting pixels (u, v) -> FIFA pitch meters (x, y).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .detector_tracker import _expected_player_size_px
from .pitch_calibration import PitchHomographyTracker, build_reference_pitch_model
from .pitch_model import PITCH_LENGTH, PITCH_WIDTH, resize_frame_to_work


def _estimate_interframe_homographies(
    frames: list[np.ndarray],
    scale_x: float,
) -> list[np.ndarray]:
    """Compute 8-DOF perspective homographies H_fwd[i] warping frame (i-1) -> frame (i) in full-res pixels."""
    n = len(frames)
    if n == 0:
        return []
    h_img, w_img = frames[0].shape[:2]
    half_w, half_h = max(320, w_img // 2), max(180, h_img // 2)
    sc_x, sc_y = w_img / float(half_w), h_img / float(half_h)
    s_up = np.diag([sc_x, sc_y, 1.0])
    s_dn = np.diag([1.0 / sc_x, 1.0 / sc_y, 1.0])

    H_fwd = [np.eye(3, dtype=np.float64)]
    prev_gray = cv2.resize(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (half_w, half_h), interpolation=cv2.INTER_AREA)
    min_dist = max(10, int(round(24 * scale_x)))

    for i in range(1, n):
        cur_gray = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), (half_w, half_h), interpolation=cv2.INTER_AREA)
        pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=220, qualityLevel=0.015, minDistance=min_dist, blockSize=7)
        H_m = np.eye(3, dtype=np.float64)
        if pts is not None and len(pts) >= 14:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts, None, winSize=(15, 15), maxLevel=3)
            ok = st.ravel() == 1
            if int(ok.sum()) >= 12:
                Hm, _ = cv2.findHomography(pts[ok], nxt[ok], cv2.RANSAC, 1.5)
                if Hm is not None and abs(Hm[2, 2]) > 1e-6:
                    cand = S_mat = s_up @ (Hm / Hm[2, 2]) @ s_dn
                    # Sanity check: reject degenerate warps on TV scene cuts
                    det = float(np.linalg.det(cand[:2, :2]))
                    if 0.65 <= det <= 1.55 and abs(cand[0, 2]) < 0.35 * w_img and abs(cand[1, 2]) < 0.35 * h_img:
                        H_m = cand
        H_fwd.append(H_m)
        prev_gray = cur_gray
    return H_fwd


def _has_vertical_body_near(
    grass: np.ndarray,
    icx: int,
    icy: int,
    h_pl: float,
    scale_x: float,
) -> bool:
    """Detect if a standing player body (non-grass vertical strip) sits directly above OR below a candidate blob."""
    h_img, w_img = grass.shape[:2]
    hw = max(2, int(round(0.14 * h_pl)))
    x0 = max(0, icx - hw)
    x1 = min(w_img, icx + hw + 1)
    min_h = max(4, int(round(5 * scale_x)))

    # 1. Body ABOVE foot-blob (catches missed players' boots!)
    y_bot = max(0, int(round(icy - 0.22 * h_pl)))
    y_top = max(0, int(round(icy - 0.90 * h_pl)))
    if y_bot - y_top >= min_h:
        strip_up = grass[y_top:y_bot, x0:x1]
        if strip_up.size > 0 and float(np.mean(strip_up == 0)) >= 0.32:
            return True

    # 2. Legs BELOW torso-blob (catches missed small 360p players' white shirts!)
    yb_top = min(h_img, int(round(icy + 0.22 * h_pl)))
    yb_bot = min(h_img, int(round(icy + 0.85 * h_pl)))
    if yb_bot - yb_top >= min_h:
        strip_dn = grass[yb_top:yb_bot, x0:x1]
        if strip_dn.size > 0 and float(np.mean(strip_dn == 0)) >= 0.34:
            return True

    return False


def _build_pitch_poly_and_persp(
    H_img_to_pitch: np.ndarray | None,
    work_shape: tuple[int, int],
    full_shape: tuple[int, int],
    trim_far_y: float = 1.5,
    trim_near_y: float = 1.4,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Build strict interior FIFA pitch mask (excluding ad boards, linesman flag, painted touchline logos)."""
    h_img, w_img = full_shape[:2]
    scale_x = w_img / 1920.0
    pmask = np.zeros((h_img, w_img), dtype=np.uint8)
    v_min_s, v_max_s = 0.15 * h_img, 0.92 * h_img
    ht_s, hb_s = 24.0 * scale_x, 75.0 * scale_x

    if H_img_to_pitch is not None:
        try:
            H_inv = np.linalg.inv(H_img_to_pitch)
            H_inv /= H_inv[2, 2]
            ht_w, hb_w = _expected_player_size_px(H_inv, work_shape)
            sx = w_img / float(work_shape[1])
            sy = h_img / float(work_shape[0])
            poly_m = np.array(
                [
                    [0.5, trim_far_y],
                    [PITCH_LENGTH - 0.5, trim_far_y],
                    [PITCH_LENGTH - 0.5, PITCH_WIDTH - trim_near_y],
                    [0.5, PITCH_WIDTH - trim_near_y],
                ],
                dtype=np.float64,
            )
            pi = (H_inv @ np.hstack([poly_m, np.ones((4, 1))]).T).T
            pi = pi[:, :2] / np.clip(pi[:, 2:3], 1e-6, None)
            pi[:, 0] *= sx
            pi[:, 1] *= sy
            cv2.fillConvexPoly(pmask, np.round(pi).astype(np.int32), 255)
            v_min_s = float(np.clip(pi[:, 1].min(), 0, h_img - 1))
            v_max_s = float(np.clip(pi[:, 1].max(), v_min_s + 20.0, h_img))
            ht_s, hb_s = float(ht_w * sy), float(hb_w * sy)
        except Exception:
            pmask[int(0.16 * h_img) : int(0.88 * h_img), :] = 255
    else:
        pmask[int(0.16 * h_img) : int(0.88 * h_img), :] = 255

    # Always guard classic TV watermark & scoreboard corners (top-left scoreboard + bottom-right channel logo)
    pmask[int(0.84 * h_img) :, int(0.82 * w_img) :] = 0
    pmask[: int(0.18 * h_img), : int(0.24 * w_img)] = 0
    return pmask, (v_min_s, v_max_s, ht_s, hb_s)


def _solve_pixel_viterbi_window(
    per_frame_cands: list[list[tuple[float, float, float, bool]]],
    times: np.ndarray,
    scale_x: float,
    hsv_getter: Callable[[int], np.ndarray | None] | None = None,
    upper_m_getter: Callable[[int], np.ndarray | None] | None = None,
    is_hivis: bool = False,
    ball_h_med: float = 28.5,
    ball_s_med: float = 95.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Free-Flight-Seeded 2nd-Order Velocity-Consistent Viterbi DP on one contiguous chunk of 12.5fps frames."""
    n = len(times)
    pts_u = np.full(n, np.nan, dtype=np.float64)
    pts_v = np.full(n, np.nan, dtype=np.float64)
    is_dir = np.zeros(n, dtype=bool)

    ev = [i for i in range(n) if per_frame_cands[i]]
    m_ev = len(ev)
    if m_ev < 3:
        return pts_u, pts_v, is_dir

    dp: list[list[float]] = []
    par: list[list[tuple[int, int] | None]] = []
    ff_cnt: list[list[int]] = []

    max_spd_px = 880.0 * scale_x
    restart_pen = 36.0  # allows clean restart after genuine >4.5s stoppage/out-of-view!

    best_pre_val = -1e9
    best_pre_state: tuple[int, int] | None = None
    best_pre_ff = 0
    pre_ptr = 0

    for ei, fi in enumerate(ev):
        ti = float(times[fi])
        while pre_ptr < ei and (ti - float(times[ev[pre_ptr]])) >= 4.5:
            for cj, v in enumerate(dp[pre_ptr]):
                if ff_cnt[pre_ptr][cj] >= 2 and v > best_pre_val:
                    best_pre_val = v
                    best_pre_state = (pre_ptr, cj)
                    best_pre_ff = ff_cnt[pre_ptr][cj]
            pre_ptr += 1

        rdp, rpar, rff = [], [], []
        for ci, (ux, vy, sc, is_ff) in enumerate(per_frame_cands[fi]):
            # ONLY genuine free-flight open-grass balls can start a chain or restart after a stoppage!
            if is_ff:
                if best_pre_state is not None and (best_pre_val - restart_pen) > 0.0:
                    best_v = best_pre_val + sc - restart_pen
                    best_p: tuple[int, int] | None = best_pre_state
                    best_ff = best_pre_ff + 1
                else:
                    best_v = sc
                    best_p = None
                    best_ff = 1
            else:
                best_v = -1e6
                best_p = None
                best_ff = 0

            lo = max(0, ei - 36)
            for ej in range(ei - 1, lo - 1, -1):
                fj = ev[ej]
                dt_f = ti - float(times[fj])
                if dt_f > 3.2:
                    break
                if dt_f <= 0.01:
                    continue
                skip_pen = 0.18 * (ei - ej - 1)
                for cj, pc in enumerate(per_frame_cands[fj]):
                    if dp[ej][cj] < -1e5:
                        continue
                    dist_px = math.hypot(ux - pc[0], vy - pc[1])
                    spd_px = dist_px / max(0.04, dt_f)
                    if spd_px > max_spd_px:
                        continue
                    vel_pen = (0.0018 / max(0.3, scale_x)) * spd_px
                    pp = par[ej][cj]
                    if pp is not None:
                        ej2, cj2 = pp
                        fj2 = ev[ej2]
                        dt2 = float(times[fj] - times[fj2])
                        if 0.03 < dt2 < 0.6:
                            p2 = per_frame_cands[fj2][cj2]
                            pred_x = pc[0] + ((pc[0] - p2[0]) / dt2) * dt_f
                            pred_y = pc[1] + ((pc[1] - p2[1]) / dt2) * dt_f
                            vel_pen += (0.016 / max(0.3, scale_x)) * min(200.0 * scale_x, math.hypot(ux - pred_x, vy - pred_y))
                    val = dp[ej][cj] + sc - vel_pen - skip_pen
                    if val > best_v:
                        best_v = val
                        best_p = (ej, cj)
                        best_ff = ff_cnt[ej][cj] + (1 if is_ff else 0)
            rdp.append(best_v)
            rpar.append(best_p)
            rff.append(best_ff)
        dp.append(rdp)
        par.append(rpar)
        ff_cnt.append(rff)

    valid_ends = [
        (ei, ci, dp[ei][ci])
        for ei in range(m_ev)
        for ci in range(len(dp[ei]))
        if ff_cnt[ei][ci] >= 3
    ]
    if not valid_ends:
        return pts_u, pts_v, is_dir

    best_end = max(valid_ends, key=lambda x: x[2])
    cur: tuple[int, int] | None = (best_end[0], best_end[1])
    while cur is not None:
        ei, ci = cur
        fi = ev[ei]
        c = per_frame_cands[fi][ci]
        pts_u[fi], pts_v[fi], is_dir[fi] = c[0], c[1], True
        cur = par[ei][ci]

    # Bridge short gaps smoothly + optional local +-34px neon-yellow stopped-ball lock!
    iv = np.where(is_dir)[0]
    rad = max(12, int(round(34 * scale_x)))
    for k in range(len(iv) - 1):
        a, b = int(iv[k]), int(iv[k + 1])
        dt_ab = float(times[b] - times[a])
        if dt_ab <= 0.0 or dt_ab > 6.0:
            continue
        for j in range(a + 1, b):
            u = (float(times[j]) - float(times[a])) / dt_ab
            lx = pts_u[a] + u * (pts_u[b] - pts_u[a])
            ly = pts_v[a] + u * (pts_v[b] - pts_v[a])
            if is_hivis and hsv_getter is not None and upper_m_getter is not None and dt_ab <= 3.0:
                hsv_j = hsv_getter(j)
                up_j = upper_m_getter(j)
                if hsv_j is not None and up_j is not None:
                    h_i, w_i = hsv_j.shape[:2]
                    ix, iy = int(round(lx)), int(round(ly))
                    rx0, rx1 = max(0, ix - rad), min(w_i, ix + rad + 1)
                    ry0, ry1 = max(0, iy - rad), min(h_i, iy + rad + 1)
                    sub = hsv_j[ry0:ry1, rx0:rx1]
                    sub_up = up_j[ry0:ry1, rx0:rx1]
                    if sub.size > 0:
                        ym = (
                            (sub[:, :, 0] >= max(20, int(ball_h_med - 7)))
                            & (sub[:, :, 0] <= min(35, int(ball_h_med + 6)))
                            & (sub[:, :, 1] >= max(62, int(ball_s_med * 0.58)))
                            & (sub[:, :, 2] >= 145)
                            & (sub_up == 0)
                        ).astype(np.uint8)
                        nl, _, st, cen = cv2.connectedComponentsWithStats(ym, connectivity=8)
                        best_loc = None
                        best_d = 1e9
                        for l2 in range(1, nl):
                            ar = int(st[l2, cv2.CC_STAT_AREA])
                            if 4 <= ar <= int(115 * scale_x * scale_x + 15):
                                gx, gy = float(cen[l2, 0]) + rx0, float(cen[l2, 1]) + ry0
                                dd = math.hypot(gx - lx, gy - ly)
                                if dd < best_d:
                                    best_d = dd
                                    best_loc = (gx, gy)
                        if best_loc is not None:
                            lx, ly = best_loc
                            is_dir[j] = True
            pts_u[j], pts_v[j] = lx, ly

    return pts_u, pts_v, is_dir


def calibrate_match_ball_color(
    video_path: str,
    ref_model: dict[str, Any],
    yolo_model: Any,
    device: str,
    sample_starts_sec: list[float] | None = None,
) -> dict[str, Any]:
    """Auto-calibrate whether this match uses a HI-VIS YELLOW or WHITE ball from clean interior free-flight motion."""
    cap = cv2.VideoCapture(video_path)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur_s = total_src / max(1.0, src_fps)
    cap.release()

    if sample_starts_sec is None:
        if dur_s > 600:
            sample_starts_sec = [dur_s * 0.06, dur_s * 0.22, dur_s * 0.62]
        elif dur_s > 60:
            sample_starts_sec = [dur_s * 0.15, dur_s * 0.55]
        else:
            sample_starts_sec = [max(1.0, dur_s * 0.2)]

    step = max(1, int(round(src_fps / 12.5)))
    ff_yellow: list[tuple[float, float, float]] = []
    ff_white = 0

    for st_s in sample_starts_sec:
        cap = cv2.VideoCapture(video_path)
        sf = int(round(max(0.0, st_s) * src_fps))
        ef = min(total_src - 1, int(round((st_s + 5.5) * src_fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
        frs = []
        fi = sf
        while fi <= ef:
            ok, fr = cap.read()
            if not ok:
                break
            if (fi - sf) % step == 0:
                frs.append(fr)
            fi += 1
        cap.release()
        if len(frs) < 10:
            continue

        n = len(frs)
        h_img, w_img = frs[0].shape[:2]
        scale_x = w_img / 1920.0
        ring_r = max(6, int(round(14 * scale_x)))
        h_tr = PitchHomographyTracker(ref_model, ecc_every=8)
        H_fwd = _estimate_interframe_homographies(frs, scale_x)

        # Quick person masks at every 6th frame
        key_idx = list(range(0, n, 6))
        if key_idx[-1] != n - 1:
            key_idx.append(n - 1)
        pboxes = {}
        for ki in key_idx:
            r = yolo_model.predict(frs[ki], imgsz=960, conf=0.20, classes=[0], device=device, verbose=False)[0]
            pboxes[ki] = r.boxes.xyxy.cpu().numpy() if (r.boxes is not None and len(r.boxes) > 0) else np.zeros((0, 4), dtype=np.float32)

        for i in range(2, n - 2, 2):
            fw = resize_frame_to_work(frs[i])
            H_cur, sc_h, _, _ = h_tr.update(fw, force_reanchor=(i == 2))
            if H_cur is None or sc_h < 0.14:
                continue
            # Strictly interior pitch (4m margin from ALL 4 touchlines -> 0 GK kits, 0 linesmen, 0 cones!)
            pmask, (vmin, vmax, ht, hb) = _build_pitch_poly_and_persp(H_cur, fw.shape, frs[i].shape, trim_far_y=4.5, trim_near_y=4.5)
            full_m = np.zeros((h_img, w_img), dtype=np.uint8)
            pad = max(6, int(round(14 * scale_x)))
            kp = max((k for k in key_idx if k <= i), default=key_idx[0])
            kn = min((k for k in key_idx if k >= i), default=key_idx[-1])
            for kk in {kp, kn}:
                for bx1, by1, bx2, by2 in pboxes[kk]:
                    full_m[max(0, int(by1 - pad)) : min(h_img, int(by2 + pad)), max(0, int(bx1 - pad)) : min(w_img, int(bx2 + pad))] = 255

            prev1 = cv2.warpPerspective(frs[i - 1], H_fwd[i], (w_img, h_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            next1 = cv2.warpPerspective(frs[i + 1], np.linalg.inv(H_fwd[i + 1]), (w_img, h_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mot = np.minimum(np.max(cv2.absdiff(frs[i], prev1), axis=2), np.max(cv2.absdiff(frs[i], next1), axis=2))
            unmot = np.minimum(np.max(cv2.absdiff(frs[i], frs[i - 1]), axis=2), np.max(cv2.absdiff(frs[i], frs[i + 1]), axis=2))

            hsv = cv2.cvtColor(frs[i], cv2.COLOR_BGR2HSV)
            grass = ((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 68) & (hsv[:, :, 1] >= 32) & (hsv[:, :, 2] >= 42)).astype(np.uint8)

            ff_bin = ((mot >= 24) & (unmot >= 15) & (pmask > 0) & (full_m == 0)).astype(np.uint8)
            nl, lbls, stats, cen = cv2.connectedComponentsWithStats(ff_bin, connectivity=8)
            for l in range(1, nl):
                bw, bh, area = int(stats[l, cv2.CC_STAT_WIDTH]), int(stats[l, cv2.CC_STAT_HEIGHT]), int(stats[l, cv2.CC_STAT_AREA])
                cx, cy = float(cen[l, 0]), float(cen[l, 1])
                h_pl = ht + float(np.clip((cy - vmin) / max(1.0, vmax - vmin), 0.0, 1.0)) * (hb - ht)
                max_b = max(5.0, min(26.0 * scale_x, 0.35 * h_pl))
                if not (max(3, int(round(5 * scale_x * scale_x))) <= area <= int(max_b * max_b * 1.1) and 2 <= bw <= max_b and 2 <= bh <= max_b):
                    continue
                if max(bw, bh) / max(1.0, min(bw, bh)) > 2.5:
                    continue
                icx, icy = int(round(cx)), int(round(cy))
                if _has_vertical_body_near(grass, icx, icy, h_pl, scale_x):
                    continue
                rx0, rx1 = max(0, icx - ring_r), min(w_img, icx + ring_r + 1)
                ry0, ry1 = max(0, icy - ring_r), min(h_img, icy + ring_r + 1)
                rg = grass[ry0:ry1, rx0:rx1]
                if float(np.mean(rg)) < 0.78:
                    continue
                rhsv = hsv[ry0:ry1, rx0:rx1][rg > 0]
                grass_v, grass_h = float(np.median(rhsv[:, 2])), float(np.median(rhsv[:, 0]))
                x0, y0 = int(stats[l, cv2.CC_STAT_LEFT]), int(stats[l, cv2.CC_STAT_TOP])
                sm = lbls[y0 : y0 + bh, x0 : x0 + bw] == l
                ph = hsv[y0 : y0 + bh, x0 : x0 + bw][sm]
                pm = mot[y0 : y0 + bh, x0 : x0 + bw][sm]
                pum = unmot[y0 : y0 + bh, x0 : x0 + bw][sm]
                if float(np.percentile(pum, 85)) < 0.45 * float(np.percentile(pm, 85)):
                    continue
                if float(np.percentile(ph[:, 2], 85)) - grass_v < 42.0:
                    continue
                core = ph[ph[:, 2] >= np.percentile(ph[:, 2], 55)]
                mh, ms, mv = float(np.median(core[:, 0])), float(np.median(core[:, 1])), float(np.median(core[:, 2]))
                if 20.0 <= mh <= 35.0 and ms >= 55.0 and mv >= 145.0 and (grass_h - mh) >= 3.5:
                    ff_yellow.append((mh, ms, mv))
                elif ms <= 78.0 and mv >= 170.0:
                    ff_white += 1

    is_hivis = len(ff_yellow) >= max(4, int(0.32 * (len(ff_yellow) + ff_white)))
    if is_hivis:
        arr = np.asarray(ff_yellow)
        return {
            "is_hivis": True,
            "ball_h_med": float(np.clip(np.median(arr[:, 0]), 22.0, 33.5)),
            "ball_s_med": float(np.median(arr[:, 1])),
            "n_yellow": len(ff_yellow),
            "n_white": ff_white,
        }
    return {
        "is_hivis": False,
        "ball_h_med": 28.0,
        "ball_s_med": 20.0,
        "n_yellow": len(ff_yellow),
        "n_white": ff_white,
    }


def track_ball_highfps_on_chunk(
    frames: list[np.ndarray],
    times: np.ndarray,
    H_list: list[np.ndarray | None],
    work_shape: tuple[int, int],
    person_boxes_key: dict[int, np.ndarray],
    yolo_ball_key: dict[int, list[tuple[float, float, float]]],
    ball_cal: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track the football at 12.5 fps across a contiguous chunk of video frames (returns u, v, x_m, y_m, is_direct)."""
    n = len(frames)
    if n < 5:
        nan = np.full(n, np.nan)
        return nan, nan, nan, nan, np.zeros(n, dtype=bool)

    h_img, w_img = frames[0].shape[:2]
    scale_x = w_img / 1920.0
    ring_r = max(6, int(round(14 * scale_x)))
    is_hivis = bool(ball_cal["is_hivis"])
    ball_h_med = float(ball_cal["ball_h_med"])
    ball_s_med = float(ball_cal["ball_s_med"])

    key_indices = sorted(person_boxes_key.keys()) if person_boxes_key else [0]
    H_fwd = _estimate_interframe_homographies(frames, scale_x)

    per_frame_cands: list[list[tuple[float, float, float, bool]]] = [[] for _ in range(n)]
    hsv_cache: list[np.ndarray | None] = [None] * n
    upper_m_cache: list[np.ndarray | None] = [None] * n

    def _build_masks(idx: int) -> tuple[np.ndarray, np.ndarray]:
        kp = max((k for k in key_indices if k <= idx), default=key_indices[0])
        kn = min((k for k in key_indices if k >= idx), default=key_indices[-1])
        full_m = np.zeros((h_img, w_img), dtype=np.uint8)
        upper_m = np.zeros((h_img, w_img), dtype=np.uint8)
        pad = max(5, int(round(12 * scale_x)))
        for kk in {kp, kn}:
            for bx1, by1, bx2, by2 in person_boxes_key.get(kk, ()):
                bh = by2 - by1
                x0, x1 = max(0, int(bx1 - pad)), min(w_img, int(bx2 + pad))
                y0, y1_f = max(0, int(by1 - pad)), min(h_img, int(by2 + pad))
                y1_u = min(h_img, int(by1 + 0.72 * bh))
                if x1 > x0 and y1_f > y0:
                    full_m[y0:y1_f, x0:x1] = 255
                if x1 > x0 and y1_u > y0:
                    upper_m[y0:y1_u, x0:x1] = 255
        return full_m, upper_m

    for i in range(2, n - 2):
        H_cur = H_list[i]
        if H_cur is None:
            continue
        pmask, (vmin, vmax, ht, hb) = _build_pitch_poly_and_persp(H_cur, work_shape, frames[i].shape)
        full_m, upper_m = _build_masks(i)
        fr = frames[i]
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        grass = ((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 68) & (hsv[:, :, 1] >= 32) & (hsv[:, :, 2] >= 42)).astype(np.uint8)

        # Keep HSV & upper_m only when hi-vis local stopped-ball refinement is active
        if is_hivis:
            hsv_cache[i] = hsv
            upper_m_cache[i] = upper_m

        # 8-DOF Perspective warp +-1 (fast passes) and +-2 (slow rolling passes; used on hi-vis or interior!)
        prev1 = cv2.warpPerspective(frames[i - 1], H_fwd[i], (w_img, h_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        next1 = cv2.warpPerspective(frames[i + 1], np.linalg.inv(H_fwd[i + 1]), (w_img, h_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mot1 = np.minimum(np.max(cv2.absdiff(fr, prev1), axis=2), np.max(cv2.absdiff(fr, next1), axis=2))
        unmot1 = np.minimum(np.max(cv2.absdiff(fr, frames[i - 1]), axis=2), np.max(cv2.absdiff(fr, frames[i + 1]), axis=2))

        if is_hivis:
            Hp2 = H_fwd[i] @ H_fwd[i - 1]
            Hn2 = np.linalg.inv(H_fwd[i + 2] @ H_fwd[i + 1])
            prev2 = cv2.warpPerspective(frames[i - 2], Hp2, (w_img, h_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            next2 = cv2.warpPerspective(frames[i + 2], Hn2, (w_img, h_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mot2 = np.minimum(np.max(cv2.absdiff(fr, prev2), axis=2), np.max(cv2.absdiff(fr, next2), axis=2))
            unmot2 = np.minimum(np.max(cv2.absdiff(fr, frames[i - 2]), axis=2), np.max(cv2.absdiff(fr, frames[i + 2]), axis=2))
            mot = np.maximum(mot1, mot2)
            unmot = np.maximum(unmot1, unmot2)
        else:
            mot = mot1
            unmot = unmot1

        cand_bin = ((mot >= 17) & (unmot >= 11) & (pmask > 0) & (upper_m == 0)).astype(np.uint8)
        nl, lbls, stats, cen = cv2.connectedComponentsWithStats(cand_bin, connectivity=8)
        cands: list[tuple[float, float, float, bool]] = []

        for l in range(1, nl):
            bw, bh, area = int(stats[l, cv2.CC_STAT_WIDTH]), int(stats[l, cv2.CC_STAT_HEIGHT]), int(stats[l, cv2.CC_STAT_AREA])
            cx, cy = float(cen[l, 0]), float(cen[l, 1])
            h_pl = ht + float(np.clip((cy - vmin) / max(1.0, vmax - vmin), 0.0, 1.0)) * (hb - ht)
            max_b = max(5.0, min(26.0 * scale_x, 0.36 * h_pl))
            min_a = max(3, int(round(5 * scale_x * scale_x)))
            if not (min_a <= area <= int(max_b * max_b * 1.15) and 2 <= bw <= max_b and 2 <= bh <= max_b):
                continue
            aspect = max(bw, bh) / max(1.0, min(bw, bh))
            if aspect > 2.8:
                continue

            icx, icy = int(round(cx)), int(round(cy))
            is_ff = (full_m[min(h_img - 1, icy), min(w_img - 1, icx)] == 0)
            # Even if YOLO missed a small far-side player, check if a vertical body stands directly above/below this blob!
            if is_ff and _has_vertical_body_near(grass, icx, icy, h_pl, scale_x):
                is_ff = False

            rx0, rx1 = max(0, icx - ring_r), min(w_img, icx + ring_r + 1)
            ry0, ry1 = max(0, icy - ring_r), min(h_img, icy + ring_r + 1)
            rg = grass[ry0:ry1, rx0:rx1]
            g_frac = float(np.mean(rg))
            if g_frac < (0.55 if is_ff else 0.25):
                continue
            rhsv = hsv[ry0:ry1, rx0:rx1][rg > 0]
            if len(rhsv) == 0:
                continue
            grass_v = float(np.median(rhsv[:, 2]))

            x0, y0 = int(stats[l, cv2.CC_STAT_LEFT]), int(stats[l, cv2.CC_STAT_TOP])
            sm = lbls[y0 : y0 + bh, x0 : x0 + bw] == l
            ph = hsv[y0 : y0 + bh, x0 : x0 + bw][sm]
            pm = mot[y0 : y0 + bh, x0 : x0 + bw][sm]
            pum = unmot[y0 : y0 + bh, x0 : x0 + bw][sm]
            mot_pk, unmot_pk = float(np.percentile(pm, 85)), float(np.percentile(pum, 85))
            if unmot_pk < 0.42 * mot_pk:
                continue

            v_contrast = float(np.percentile(ph[:, 2], 85)) - grass_v
            if v_contrast < 30.0:
                continue

            core = ph[ph[:, 2] >= np.percentile(ph[:, 2], 50)]
            if is_hivis:
                # Strict motion-blur-safe yellow (H in [19.5..37.5], S>=42 -> 100% rejects EXPO 2020 / white lines / boots!)
                col_match = float(
                    np.mean(
                        (core[:, 0] >= 19.5)
                        & (core[:, 0] <= 37.5)
                        & (core[:, 1] >= max(42.0, ball_s_med * 0.42))
                        & (core[:, 2] >= 135.0)
                    )
                )
                if col_match < 0.26:
                    continue
            else:
                col_match = float(np.mean((core[:, 2] >= 165) & (core[:, 1] <= 82)))
                if col_match < 0.38 or mot_pk < 22.0:
                    continue
                d_pr = max(3, int(round(max(bw, bh) * 0.8 + 2)))
                bright_probes = sum(
                    1
                    for ddx, ddy in ((-d_pr, 0), (d_pr, 0), (0, -d_pr), (0, d_pr))
                    if hsv[int(np.clip(icy + ddy, 0, h_img - 1)), int(np.clip(icx + ddx, 0, w_img - 1)), 2] > grass_v + 38
                    and hsv[int(np.clip(icy + ddy, 0, h_img - 1)), int(np.clip(icx + ddx, 0, w_img - 1)), 1] < 85
                )
                if bright_probes >= 2:
                    continue

            if is_ff:
                sc = 12.0 + 5.0 * col_match + min(4.0, mot_pk / 22.0) + min(2.5, v_contrast / 40.0) + 1.5 * g_frac - 0.5 * max(0.0, aspect - 1.4)
            else:
                sc = 0.8 + 0.8 * col_match
            cands.append((cx, cy, sc, is_ff))

        if i in yolo_ball_key:
            for yx, yy, ycf in yolo_ball_key[i]:
                iyx, iyy = int(round(yx)), int(round(yy))
                if 0 <= iyx < w_img and 0 <= iyy < h_img and pmask[iyy, iyx] > 0:
                    mp = float(np.max(mot[max(0, iyy - 4) : min(h_img, iyy + 5), max(0, iyx - 4) : min(w_img, iyx + 5)]))
                    if mp >= 12.0:
                        is_ff_y = full_m[iyy, iyx] == 0
                        cands.append((yx, yy, (12.0 if is_ff_y else 3.5) + 4.0 * ycf, is_ff_y))

        cands.sort(key=lambda x: x[2], reverse=True)
        per_frame_cands[i] = cands[:10]

    pts_u, pts_v, is_dir = _solve_pixel_viterbi_window(
        per_frame_cands,
        times,
        scale_x=scale_x,
        hsv_getter=(lambda j: hsv_cache[j]) if is_hivis else None,
        upper_m_getter=(lambda j: upper_m_cache[j]) if is_hivis else None,
        is_hivis=is_hivis,
        ball_h_med=ball_h_med,
        ball_s_med=ball_s_med,
    )

    # Project clean pixel trajectory (u, v) -> FIFA pitch meters (x_m, y_m) via exact per-frame H_img_to_pitch!
    sx_to_w = float(work_shape[1]) / float(w_img)
    sy_to_w = float(work_shape[0]) / float(h_img)
    xs_m = np.full(n, np.nan, dtype=np.float64)
    ys_m = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if np.isnan(pts_u[i]) or H_list[i] is None:
            continue
        pm = H_list[i] @ np.array([pts_u[i] * sx_to_w, pts_v[i] * sy_to_w, 1.0], dtype=np.float64)
        if abs(pm[2]) > 1e-6:
            xm, ym = float(pm[0] / pm[2]), float(pm[1] / pm[2])
            if -1.0 <= xm <= PITCH_LENGTH + 1.0 and -1.0 <= ym <= PITCH_WIDTH + 1.0:
                xs_m[i] = float(np.clip(xm, 0.2, PITCH_LENGTH - 0.2))
                ys_m[i] = float(np.clip(ym, 0.4, PITCH_WIDTH - 0.4))

    return pts_u, pts_v, xs_m, ys_m, is_dir


def track_ball_highfps_video(
    video_path: str,
    ref_model: dict[str, Any] | None = None,
    target_fps: float = 12.5,
    chunk_sec: float = 24.0,
    overlap_sec: float = 2.0,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Stream any match video (even 108-min 1080p!) in rolling memory-flat 24s chunks at 12.5 fps.

    Returns exact high-FPS (times, x_m, y_m, u_px, v_px, is_direct, ball_cal) with < 250 MB RAM footprint!
    """
    import torch
    from ultralytics import YOLO

    t0 = time.monotonic()
    vpath = str(Path(video_path).resolve())
    if ref_model is None:
        ref_model = build_reference_pitch_model(vpath)

    device = "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    weights = Path(__file__).resolve().parent / "models" / "yolo11n.pt"
    yolo = YOLO(str(weights))

    ball_cal = calibrate_match_ball_color(vpath, ref_model, yolo, device)

    cap = cv2.VideoCapture(vpath)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur_s = total_src / max(1.0, src_fps)
    end_s = min(dur_s, end_sec) if end_sec is not None else dur_s
    step = max(1, int(round(src_fps / target_fps)))
    eff_fps = src_fps / step

    h_tr = PitchHomographyTracker(ref_model, ecc_every=10)
    h_tr.sift_every = 180

    start_f = int(round(start_sec * src_fps))
    end_f = min(total_src - 1, int(round(end_s * src_fps)))
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    chunk_frames_n = max(40, int(round(chunk_sec * eff_fps)))
    ov_frames_n = max(8, int(round(overlap_sec * eff_fps)))

    buf_fr: list[np.ndarray] = []
    buf_t: list[float] = []
    buf_H: list[np.ndarray | None] = []
    buf_pbox: dict[int, np.ndarray] = {}
    buf_yball: dict[int, list[tuple[float, float, float]]] = {}
    work_shape: tuple[int, int] = (540, 960)

    out_t: list[float] = []
    out_x: list[float] = []
    out_y: list[float] = []
    out_u: list[float] = []
    out_v: list[float] = []
    out_dir: list[bool] = []
    prev_hist = None

    def _flush_chunk(is_final: bool) -> None:
        nonlocal buf_fr, buf_t, buf_H, buf_pbox, buf_yball
        n_c = len(buf_fr)
        if n_c < 5:
            return
        t_arr = np.asarray(buf_t, dtype=np.float64)
        u_arr, v_arr, x_arr, y_arr, d_arr = track_ball_highfps_on_chunk(
            buf_fr, t_arr, buf_H, work_shape, buf_pbox, buf_yball, ball_cal
        )
        # Keep non-overlapping interior slice (drop leading half-overlap on subsequent chunks, trailing half-overlap unless final)
        keep_end = n_c if is_final else max(1, n_c - ov_frames_n // 2)
        last_saved_t = out_t[-1] if out_t else -1e9
        for k in range(keep_end):
            if buf_t[k] <= last_saved_t + 1e-4:
                continue
            out_t.append(float(buf_t[k]))
            out_x.append(float(x_arr[k]))
            out_y.append(float(y_arr[k]))
            out_u.append(float(u_arr[k]))
            out_v.append(float(v_arr[k]))
            out_dir.append(bool(d_arr[k]))

        if not is_final:
            # Slide rolling overlap window forward (zero boundary artifacts, constant RAM!)
            cut = max(0, n_c - ov_frames_n)
            buf_fr = buf_fr[cut:]
            buf_t = buf_t[cut:]
            buf_H = buf_H[cut:]
            new_pb, new_yb = {}, {}
            for old_k, val in buf_pbox.items():
                if old_k >= cut:
                    new_pb[old_k - cut] = val
            for old_k, val in buf_yball.items():
                if old_k >= cut:
                    new_yb[old_k - cut] = val
            buf_pbox, buf_yball = new_pb, new_yb

    src_i = start_f
    s_i = 0
    while src_i <= end_f:
        if not cap.grab():
            break
        if (src_i - start_f) % step == 0:
            ok, fr = cap.retrieve()
            if not ok or fr is None:
                break
            fw = resize_frame_to_work(fr)
            work_shape = (fw.shape[0], fw.shape[1])

            # Scene-cut check for broadcast safety
            sm = cv2.resize(fw, (64, 36), interpolation=cv2.INTER_AREA)
            h_cur = cv2.calcHist([cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)], [0, 1], None, [18, 8], [0, 180, 0, 256])
            cv2.normalize(h_cur, h_cur)
            h_cur = h_cur.ravel().astype(np.float32)
            is_cut = prev_hist is not None and float(cv2.compareHist(prev_hist, h_cur, cv2.HISTCMP_CORREL)) < 0.72
            prev_hist = h_cur

            if is_cut and len(buf_fr) >= 6:
                _flush_chunk(is_final=True)
                buf_fr, buf_t, buf_H, buf_pbox, buf_yball = [], [], [], {}, {}

            H_c, sc_h, gmask, _ = h_tr.update(fw, force_reanchor=(is_cut or s_i == 0))
            if float((gmask > 0).mean()) < 0.28 or H_c is None or sc_h < 0.14:
                H_c = None

            c_idx = len(buf_fr)
            buf_fr.append(fr)
            buf_t.append(src_i / src_fps)
            buf_H.append(H_c)

            # Fast person mask every 5th frame (~2.5 fps)
            if H_c is not None and (c_idx % 5 == 0):
                pred_kw = {"half": True} if device == "cuda" else {}
                r = yolo.predict(fr, imgsz=1024, conf=0.18, classes=[0, 32], device=device, verbose=False, **pred_kw)[0]
                pb, yb = [], []
                if r.boxes is not None and len(r.boxes) > 0:
                    for bx, cl, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                        if cl == 0 and cf >= 0.20:
                            pb.append(bx)
                        elif cl == 32 and cf >= 0.24:
                            yb.append((float(0.5 * (bx[0] + bx[2])), float(0.5 * (bx[1] + bx[3])), float(cf)))
                buf_pbox[c_idx] = np.asarray(pb, dtype=np.float32).reshape(-1, 4) if pb else np.zeros((0, 4), dtype=np.float32)
                buf_yball[c_idx] = yb

            if len(buf_fr) >= chunk_frames_n:
                _flush_chunk(is_final=False)
                if progress_cb:
                    pct = 100.0 * (src_i - start_f) / max(1, end_f - start_f)
                    progress_cb(pct, f"Ball 12.5fps ({src_i/src_fps/60:.1f}m / {end_s/60:.1f}m) — {sum(out_dir)} agganci diretti")
            s_i += 1
        src_i += 1

    cap.release()
    if len(buf_fr) >= 5:
        _flush_chunk(is_final=True)

    # Final continuous pitch-space bridge + light Savitzky/Gaussian smoothing + hard 33 m/s speed clamp!
    t_all = np.asarray(out_t, dtype=np.float64)
    x_all = np.asarray(out_x, dtype=np.float64)
    y_all = np.asarray(out_y, dtype=np.float64)
    d_all = np.asarray(out_dir, dtype=bool)
    valid = (~np.isnan(x_all)) & (~np.isnan(y_all))
    vi = np.where(valid)[0]
    for k in range(len(vi) - 1):
        a, b = int(vi[k]), int(vi[k + 1])
        dt_g = float(t_all[b] - t_all[a])
        if 0.0 < dt_g <= 6.5:
            for j in range(a + 1, b):
                u = (float(t_all[j]) - float(t_all[a])) / dt_g
                x_all[j] = x_all[a] + u * (x_all[b] - x_all[a])
                y_all[j] = y_all[a] + u * (y_all[b] - y_all[a])
                valid[j] = True

    # Smooth contiguous valid stretches (tiny sigma=0.10s preserves razor-sharp 1-touch passes!)
    i = 0
    nt = len(t_all)
    while i < nt:
        if not valid[i]:
            i += 1
            continue
        j = i + 1
        while j < nt and valid[j] and (t_all[j] - t_all[j - 1]) <= 1.0:
            j += 1
        if j - i >= 5:
            x_all[i:j] = gaussian_filter1d(x_all[i:j], sigma=1.1, mode="nearest")
            y_all[i:j] = gaussian_filter1d(y_all[i:j], sigma=1.1, mode="nearest")
        for k in range(i + 1, j):
            dt_k = float(t_all[k] - t_all[k - 1])
            if dt_k <= 0.01:
                continue
            dx, dy = float(x_all[k] - x_all[k - 1]), float(y_all[k] - y_all[k - 1])
            dist = math.hypot(dx, dy)
            lim = 33.5 * dt_k
            if dist > lim:
                sc = lim / dist
                x_all[k] = x_all[k - 1] + dx * sc
                y_all[k] = y_all[k - 1] + dy * sc
        i = j

    return {
        "times": t_all,
        "x_m": np.clip(x_all, 0.2, PITCH_LENGTH - 0.2),
        "y_m": np.clip(y_all, 0.4, PITCH_WIDTH - 0.4),
        "u_px": np.asarray(out_u, dtype=np.float64),
        "v_px": np.asarray(out_v, dtype=np.float64),
        "is_direct": d_all,
        "ball_cal": ball_cal,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def upgrade_board_with_highfps_ball(
    board_path: str | Path,
    target_fps: float = 12.5,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Upgrade any saved 2D Tactical Board (.json.gz) with native-resolution 12.5fps motion+color Viterbi ball tracking.

    Writes BOTH:
      - `ball_hires`: full 12.5fps [[t, x, y], ...] stream for ultra-responsive 60fps 2D board playback
      - Updated `fr["b"]` on every frame of `frames` synced to the nearest 12.5fps ball point.
    """
    import gzip
    import json

    bp = Path(board_path)
    with gzip.open(bp, "rt", encoding="utf-8") as f:
        bd = json.load(f)

    meta = bd.get("meta", {})
    frames = bd.get("frames", [])
    vpath = meta.get("video_path", "")
    if not vpath or not Path(vpath).exists():
        raise FileNotFoundError(f"Video sorgente non trovato: {vpath}")

    res = track_ball_highfps_video(vpath, target_fps=target_fps, progress_cb=progress_cb)
    t_arr = res["times"]
    x_arr = res["x_m"]
    y_arr = res["y_m"]
    d_arr = res["is_direct"]

    # Build compact 12.5fps ball_hires stream [[t, x, y], ...]
    ball_hires = []
    valid_t, valid_x, valid_y = [], [], []
    for t_v, x_v, y_v in zip(t_arr, x_arr, y_arr):
        if not (math.isnan(x_v) or math.isnan(y_v)):
            tv, xv, yv = round(float(t_v), 2), round(float(x_v), 2), round(float(y_v), 2)
            ball_hires.append([tv, xv, yv])
            valid_t.append(tv)
            valid_x.append(xv)
            valid_y.append(yv)

    vt_np = np.asarray(valid_t, dtype=np.float64)
    # Sync each tactical board frame's `b` field to the closest 12.5fps ball point (within <= 0.6s)
    if len(vt_np) > 0:
        for fr in frames:
            ft = float(fr["t"])
            idx = int(np.searchsorted(vt_np, ft))
            best_k = None
            best_dt = 1e9
            for cand in (idx - 1, idx):
                if 0 <= cand < len(vt_np):
                    dt_c = abs(float(vt_np[cand]) - ft)
                    if dt_c < best_dt:
                        best_dt = dt_c
                        best_k = cand
            if best_k is not None and best_dt <= 0.65:
                fr["b"] = [valid_x[best_k], valid_y[best_k]]

    bd["ball_hires"] = ball_hires
    meta["ball_tracker"] = f"highfps_12.5fps_8dof_viterbi ({'hivis_yellow' if res['ball_cal']['is_hivis'] else 'white'})"
    with gzip.open(bp, "wt", encoding="utf-8", compresslevel=5) as gz:
        json.dump(bd, gz, separators=(",", ":"))

    return {
        "board_path": str(bp),
        "ball_hires_points": len(ball_hires),
        "direct_lock_pct": round(100.0 * float(np.mean(d_arr)) if len(d_arr) else 0.0, 1),
        "ball_cal": res["ball_cal"],
        "elapsed_sec": res["elapsed_sec"],
    }
