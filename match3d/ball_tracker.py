"""High-precision zero-API ball tracker v4:
- Dual-baseline (0.08s + 0.24s) 3-frame positive motion intersection (catches fast shots AND slow rolls; 0 pitch-line noise)
- Difference-of-Gaussians small-ball detector + vertical human-body column veto (eliminates red/white player boots & heads)
- Projected tracked-player body masking + unconditional player-glued ghost rejection
- Global Viterbi DP anchored on unmistakable open-grass free-ball flights + player-carry bridging + 3D parallax/ballistics
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.signal import savgol_filter

from .pitch_model import PITCH_LENGTH, PITCH_WIDTH, resize_frame_to_work, work_dimensions


@dataclass
class BallDet2D:
    frame_k: int
    x_m: float
    y_m: float
    u: float
    v: float
    score: float
    pos3: float
    dog: float
    cam_dist: float
    min_player_dist: float = 99.0


@dataclass
class BallTracklet:
    tid: int
    dets: list[BallDet2D] = field(default_factory=list)
    quality: float = 0.0
    vx_start: float = 0.0
    vy_start: float = 0.0
    vx_end: float = 0.0
    vy_end: float = 0.0
    is_open_flight: bool = False

    @property
    def t0(self) -> int:
        return self.dets[0].frame_k

    @property
    def t1(self) -> int:
        return self.dets[-1].frame_k


def _interpolate_homographies(
    src_indices: list[int],
    H_src: list[np.ndarray | None],
    target_indices: list[int],
    frame_shape: tuple[int, int],
) -> list[np.ndarray | None]:
    """Smoothly interpolate calibrated H_img_to_pitch from coarse tracking rate to dense ball-tracking rate."""
    h, w = frame_shape[:2]
    ctrl_px = np.array(
        [[w * 0.2, h * 0.3], [w * 0.8, h * 0.3], [w * 0.8, h * 0.75], [w * 0.2, h * 0.75]],
        dtype=np.float32,
    )
    ctrl_h = np.hstack([ctrl_px.astype(np.float64), np.ones((4, 1))])

    valid_s = []
    valid_pts = []
    for idx, H in zip(src_indices, H_src):
        if H is None:
            continue
        p = (H @ ctrl_h.T).T
        if np.any(np.abs(p[:, 2]) < 1e-6):
            continue
        valid_s.append(idx)
        valid_pts.append(p[:, :2] / p[:, 2:3])

    if len(valid_s) < 2:
        return [H_src[0] if H_src else None] * len(target_indices)

    vs = np.asarray(valid_s, dtype=np.float64)
    vp = np.asarray(valid_pts, dtype=np.float64)
    ti = np.asarray(target_indices, dtype=np.float64)

    interp_pts = np.zeros((len(target_indices), 4, 2), dtype=np.float64)
    for c in range(4):
        for d in range(2):
            interp_pts[:, c, d] = np.interp(ti, vs, vp[:, c, d])

    H_out: list[np.ndarray | None] = []
    for k, fidx in enumerate(target_indices):
        pos = int(np.searchsorted(vs, fidx))
        nearest_gap = 999999
        if pos < len(vs):
            nearest_gap = min(nearest_gap, abs(int(vs[pos]) - fidx))
        if pos > 0:
            nearest_gap = min(nearest_gap, abs(int(vs[pos - 1]) - fidx))
        if nearest_gap > 50:
            H_out.append(None)
            continue
        H_k = cv2.getPerspectiveTransform(ctrl_px, interp_pts[k].astype(np.float32)).astype(np.float64)
        H_k /= H_k[2, 2]
        H_out.append(H_k)
    return H_out


def _align_neighbor_L(src_gray: np.ndarray, dst_gray: np.ndarray, src_L: np.ndarray) -> np.ndarray:
    """Fast sub-pixel affine alignment of a nearby frame onto the current frame."""
    pts0 = cv2.goodFeaturesToTrack(src_gray, maxCorners=100, qualityLevel=0.02, minDistance=20, blockSize=7)
    if pts0 is None or len(pts0) < 10:
        return src_L
    pts1, st, err = cv2.calcOpticalFlowPyrLK(src_gray, dst_gray, pts0, None, winSize=(15, 15), maxLevel=2)
    if pts1 is None or st is None:
        return src_L
    ok = (st.ravel() == 1) & (err.ravel() < 12.0)
    if ok.sum() < 8:
        return src_L
    M, _ = cv2.estimateAffinePartial2D(pts0[ok], pts1[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if M is None:
        return src_L
    return cv2.warpAffine(src_L, M, (dst_gray.shape[1], dst_gray.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _extract_ball_candidates_frame(
    bgr: np.ndarray,
    L_cur: np.ndarray,
    L_prev1_w: np.ndarray,
    L_next1_w: np.ndarray,
    L_prev3_w: np.ndarray | None,
    L_next3_w: np.ndarray | None,
    H_img_to_pitch: np.ndarray,
    frame_k: int,
    cam_cx: float,
    cam_cy: float,
    px_frame: np.ndarray,
    py_frame: np.ndarray,
) -> list[BallDet2D]:
    """Detect pure football candidates while vetoing player boots, heads, torsos, and pitch lines."""
    h, w = bgr.shape[:2]
    try:
        H_p2i = np.linalg.inv(H_img_to_pitch)
    except np.linalg.LinAlgError:
        return []

    # 1. Playable pitch interior polygon (excludes touchline assistant refs at y~0 & y~68, dugouts, corner flags)
    poly_m = np.array(
        [[0.4, 1.4], [PITCH_LENGTH - 0.4, 1.4], [PITCH_LENGTH - 0.4, PITCH_WIDTH - 1.4], [0.4, PITCH_WIDTH - 1.4]],
        dtype=np.float64,
    )
    poly_img = (H_p2i @ np.hstack([poly_m, np.ones((4, 1))]).T).T
    poly_img = poly_img[:, :2] / np.clip(poly_img[:, 2:3], 1e-6, None)
    pitch_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(pitch_mask, np.round(poly_img).astype(np.int32), 255)
    pitch_mask[:4, :] = 0
    pitch_mask[-4:, :] = 0
    pitch_mask[:, :4] = 0
    pitch_mask[:, -4:] = 0

    # 2. Mask out tracked player bodies (head/torso/shorts/boots) projected into image space!
    #    Keep mask tight horizontally (+-4px) so a ball just outside a player's boot is preserved!
    player_body_mask = np.zeros((h, w), dtype=np.uint8)
    valid_p = ~np.isnan(px_frame)
    if valid_p.any():
        pts_p = np.column_stack([px_frame[valid_p], py_frame[valid_p], np.ones(int(valid_p.sum()))])
        proj_p = (H_p2i @ pts_p.T).T
        z_p = proj_p[:, 2]
        ok_p = z_p > 1e-4
        us = proj_p[ok_p, 0] / z_p[ok_p]
        vs = proj_p[ok_p, 1] / z_p[ok_p]
        for pu, pv in zip(us, vs):
            iu, iv = int(round(pu)), int(round(pv))
            if -10 <= iu < w + 10 and -10 <= iv < h + 10:
                # Standing player occupies [iu-4..iu+4, iv-15..iv+1] (torso/head/legs/boots)
                cv2.rectangle(
                    player_body_mask,
                    (max(0, iu - 4), max(0, iv - 15)),
                    (min(w - 1, iu + 4), min(h - 1, iv + 1)),
                    255,
                    -1,
                )

    # 3. Dual-baseline positive 3-frame motion intersection:
    #    Short baseline (0.08s) catches fast shots/passes; wide baseline (0.24s) catches slow rolling balls!
    pos_short = np.maximum(0.0, np.minimum(L_cur - L_prev1_w, L_cur - L_next1_w))
    if L_prev3_w is not None and L_next3_w is not None:
        pos_wide = np.maximum(0.0, np.minimum(L_cur - L_prev3_w, L_cur - L_next3_w))
        pos3 = np.maximum(pos_short, 0.85 * pos_wide)
    else:
        pos3 = pos_short

    # Small circular bright-blob DoG
    dog = np.maximum(0.0, cv2.GaussianBlur(L_cur, (0, 0), 0.85) - cv2.GaussianBlur(L_cur, (0, 0), 2.8))
    resp = pos3 * np.clip(dog / 16.0, 0.0, 1.8)
    resp *= ((pitch_mask > 0) & (player_body_mask == 0)).astype(np.float32)

    dil = cv2.dilate(resp, np.ones((9, 9), dtype=np.uint8))
    ys, xs = np.where((resp == dil) & (resp > 12.0))
    if len(xs) == 0:
        return []

    order = np.argsort(resp[ys, xs])[::-1][:24]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Estimate frame's exact median grass Lab (subsampled 4x4 for speed)
    pm_sub = pitch_mask[::4, ::4] > 0
    if pm_sub.sum() > 40:
        lab_sub = lab[::4, ::4]
        grass_L = float(np.median(lab_sub[:, :, 0][pm_sub]))
        grass_a = float(np.median(lab_sub[:, :, 1][pm_sub]))
        grass_b = float(np.median(lab_sub[:, :, 2][pm_sub]))
    else:
        grass_L, grass_a, grass_b = 110.0, 112.0, 152.0

    ring_offsets = [(4, 0), (-4, 0), (0, 4), (0, -4), (3, 3), (3, -3), (-3, 3), (-3, -3)]

    cands: list[BallDet2D] = []
    for idx in order:
        u = int(xs[idx])
        v = int(ys[idx])
        if u < 7 or u >= w - 7 or v < 14 or v >= h - 14:
            continue

        # Filter A: Bright non-red football check — supports BOTH classic WHITE balls AND HI-VIS YELLOW winter balls!
        # Note: in yuv420p video, 2x2 chroma subsampling gives a white ball on green grass a_pk ~ 105..128;
        # a yellow winter ball (e.g. Premier League Nike Flight) has high L (>145), high b (>148), yellow H in [15..44],
        # and low-to-moderate a (<=138). Orange jerseys/bibs have a > 148 & H < 15 and stay strictly rejected!
        patch_L = lab[v - 1 : v + 2, u - 1 : u + 2, 0]
        patch_a = lab[v - 1 : v + 2, u - 1 : u + 2, 1]
        patch_b = lab[v - 1 : v + 2, u - 1 : u + 2, 2]
        patch_H = hsv[v - 1 : v + 2, u - 1 : u + 2, 0]
        patch_S = hsv[v - 1 : v + 2, u - 1 : u + 2, 1]
        peak_L = float(patch_L.max())
        bi = int(np.argmax(patch_L))
        by_p, bx_p = divmod(bi, 3)
        a_pk = float(patch_a[by_p, bx_p])
        b_pk = float(patch_b[by_p, bx_p])
        H_pk = float(patch_H[by_p, bx_p])
        S_pk = float(patch_S[by_p, bx_p])

        is_white_ball = (peak_L >= 148.0) and (S_pk <= 135.0) and (a_pk <= 136.0)
        is_yellow_ball = (peak_L >= 142.0) and (a_pk <= 138.0) and (b_pk >= 148.0) and (15.0 <= H_pk <= 44.0)
        if not (is_white_ball or is_yellow_ball):
            continue

        # Filter B: VERTICAL HUMAN-BODY COLUMN VETO!
        # Checks directly ABOVE (v-12..v-3) for torso above white boots, and BELOW (v+3..v+12) for torso below head!
        col_up = lab[v - 12 : v - 3, u - 2 : u + 3]    # (9, 5, 3) = 45 px
        col_dn = lab[v + 3 : v + 12, u - 2 : u + 3]    # (9, 5, 3) = 45 px

        def count_body_pixels(patch: np.ndarray) -> int:
            # Red/orange jersey (high a), white jersey (high L + low b), sky-blue/cyan (low b), dark/navy (low L)
            is_red_orange = patch[:, :, 1] > grass_a + 14.0
            is_white = (patch[:, :, 0] > grass_L + 24.0) & (patch[:, :, 2] < grass_b - 10.0)
            is_blue = patch[:, :, 2] < grass_b - 20.0
            is_dark = patch[:, :, 0] < grass_L - 28.0
            return int((is_red_orange | is_white | is_blue | is_dark).sum())

        up_body = count_body_pixels(col_up)
        dn_body = count_body_pixels(col_dn)
        # A white boot has >=10 red/white/dark torso pixels directly above it; a head has >=10 directly below it!
        # A real football on grass has grass directly above & below it!
        if up_body >= 8 or dn_body >= 8:
            continue

        # Filter C: Compact circular bright blob check in 13x13 neighborhood
        sub_L = L_cur[v - 6 : v + 7, u - 6 : u + 7]
        border_vals = np.concatenate([sub_L[0, :], sub_L[-1, :], sub_L[1:-1, 0], sub_L[1:-1, -1]])
        bg_L = float(np.median(border_vals))
        thresh = max(bg_L + 22.0, bg_L + 0.42 * (peak_L - bg_L))
        bw_bin = (sub_L >= thresh).astype(np.uint8)
        nl, lbls, stats, _ = cv2.connectedComponentsWithStats(bw_bin, connectivity=8)
        center_lbl = int(lbls[6, 6])
        if center_lbl == 0:
            c3 = lbls[5:8, 5:8]
            nz = c3[c3 > 0]
            if nz.size == 0:
                continue
            center_lbl = int(nz[0])

        blob_w = int(stats[center_lbl, cv2.CC_STAT_WIDTH])
        blob_h = int(stats[center_lbl, cv2.CC_STAT_HEIGHT])
        blob_a = int(stats[center_lbl, cv2.CC_STAT_AREA])
        if blob_h > 6 or blob_w > 6 or blob_a > 22 or blob_a < 2:
            continue
        aspect = max(blob_w, blob_h) / max(1.0, min(blob_w, blob_h))
        if aspect > 2.2:
            continue

        # Filter D: Grass-surround ring check (ball surrounded by green grass at r=4px!)
        grass_ring = 0
        for du, dv in ring_offsets:
            rl = float(L_cur[v + dv, u + du])
            ra = float(lab[v + dv, u + du, 1])
            rb = float(lab[v + dv, u + du, 2])
            # True grass pixel near the ball is darker than ball AND close to frame grass chroma
            if rl < peak_L - 18.0 and abs(ra - grass_a) < 15.0 and abs(rb - grass_b) < 20.0:
                grass_ring += 1
        if grass_ring < 5:
            continue

        # Sub-pixel centroid
        by0, bx0 = np.where(lbls == center_lbl)
        u_sub = (u - 6) + float(bx0.mean())
        v_sub = (v - 6) + float(by0.mean())

        pm = H_img_to_pitch @ np.array([u_sub, v_sub, 1.0])
        if abs(pm[2]) < 1e-6:
            continue
        xm, ym = float(pm[0] / pm[2]), float(pm[1] / pm[2])
        if not (0.0 <= xm <= PITCH_LENGTH and 0.0 <= ym <= PITCH_WIDTH):
            continue

        min_pd = 99.0
        if valid_p.any():
            min_pd = float(np.min(np.hypot(px_frame[valid_p] - xm, py_frame[valid_p] - ym)))

        cam_d = math.hypot(xm - cam_cx, ym - cam_cy)
        ring_bonus = 1.0 + 0.14 * (grass_ring - 5) + (0.25 if blob_h <= 4 and blob_w <= 4 else 0.0)
        sc = float(resp[v, u]) * ring_bonus
        cands.append(
            BallDet2D(
                frame_k=frame_k,
                x_m=xm,
                y_m=ym,
                u=u_sub,
                v=v_sub,
                score=sc,
                pos3=float(pos3[v, u]),
                dog=float(dog[v, u]),
                cam_dist=cam_d,
                min_player_dist=min_pd,
            )
        )

    cands.sort(key=lambda c: c.score, reverse=True)
    return cands[:8]


def _build_physical_tracklets(
    all_cands: list[list[BallDet2D]],
    dt_b: float,
    player_xs_b: np.ndarray,
    player_ys_b: np.ndarray,
) -> list[BallTracklet]:
    """Build physically verified ballistic tracklets and UNCONDITIONALLY reject player-glued ghosts."""
    n_k = len(all_cands)
    active: list[BallTracklet] = []
    finished: list[BallTracklet] = []
    next_tid = 1
    max_spd = 37.0

    for k in range(n_k):
        cands = all_cands[k]
        used_c = set()

        active.sort(key=lambda t: len(t.dets), reverse=True)
        next_active: list[BallTracklet] = []

        for tr in active:
            last = tr.dets[-1]
            gap = k - last.frame_k
            if gap > 2:
                finished.append(tr)
                continue
            step_dt = gap * dt_b

            if len(tr.dets) >= 2:
                prev = tr.dets[-2]
                pdt = max(dt_b, (last.frame_k - prev.frame_k) * dt_b)
                vx = (last.x_m - prev.x_m) / pdt
                vy = (last.y_m - prev.y_m) / pdt
                pred_x = last.x_m + vx * step_dt
                pred_y = last.y_m + vy * step_dt
                spd_prev = math.hypot(vx, vy)
            else:
                vx = vy = 0.0
                pred_x, pred_y = last.x_m, last.y_m
                spd_prev = 0.0

            best_ci = -1
            best_err = 1e9
            for ci, c in enumerate(cands):
                if ci in used_c:
                    continue
                d_step = math.hypot(c.x_m - last.x_m, c.y_m - last.y_m)
                if d_step > max_spd * step_dt + 1.4:
                    continue
                if len(tr.dets) >= 2:
                    d_pred = math.hypot(c.x_m - pred_x, c.y_m - pred_y)
                    gate = max(1.6, 0.36 * spd_prev * step_dt + 1.15)
                    if d_pred > gate:
                        continue
                    nvx = (c.x_m - last.x_m) / step_dt
                    nvy = (c.y_m - last.y_m) / step_dt
                    nspd = math.hypot(nvx, nvy)
                    if spd_prev > 4.5 and nspd > 4.5:
                        cos_a = (vx * nvx + vy * nvy) / (spd_prev * nspd + 1e-6)
                        if cos_a < 0.65:
                            continue
                    err = d_pred
                else:
                    if d_step < 0.14 or d_step > max_spd * step_dt + 1.0:
                        continue
                    err = d_step
                if err < best_err:
                    best_err = err
                    best_ci = ci

            if best_ci >= 0:
                tr.dets.append(cands[best_ci])
                used_c.add(best_ci)
                next_active.append(tr)
            elif gap < 2:
                next_active.append(tr)
            else:
                finished.append(tr)

        for ci, c in enumerate(cands):
            if ci not in used_c:
                next_active.append(BallTracklet(tid=next_tid, dets=[c]))
                next_tid += 1

        active = next_active

    finished.extend(active)

    P = player_xs_b.shape[0]
    validated: list[BallTracklet] = []
    for tr in finished:
        m = len(tr.dets)
        if m < 2:
            continue
        xs = np.array([d.x_m for d in tr.dets], dtype=np.float64)
        ys = np.array([d.y_m for d in tr.dets], dtype=np.float64)
        ks = np.array([d.frame_k for d in tr.dets], dtype=np.int32)
        ts = (ks - ks[0]) * dt_b
        dur = max(dt_b, float(ts[-1]))
        total_disp = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
        mean_sc = float(np.mean([d.score for d in tr.dets]))
        mean_cam_d = float(np.mean([d.cam_dist for d in tr.dets]))
        avg_spd = total_disp / dur

        if total_disp < 0.8 and m < 4:
            continue
        if m == 2 and (mean_sc < 68.0 or avg_spd < 4.5):
            continue

        # UNCONDITIONAL player-glued ghost rejection (regardless of tracklet length m!):
        # If a tracklet stays within 1.9m of ANY SINGLE player for >= 75% of its frames at human speed (<9.2 m/s),
        # it is a player's sock/head/shadow — NEVER let it hijack Viterbi DP!
        if P > 0 and avg_spd < 9.5:
            is_glued = False
            for pi in range(P):
                d_to_p = np.hypot(player_xs_b[pi, ks] - xs, player_ys_b[pi, ks] - ys)
                if np.all(np.isnan(d_to_p)):
                    continue
                close_frac = float(np.nanmean(d_to_p < 1.9))
                max_d = float(np.nanpercentile(d_to_p, 90))
                if close_frac >= 0.75 and max_d < 2.2:
                    is_glued = True
                    break
            if is_glued:
                continue

        # Smooth quadratic trajectory fit
        if m >= 4:
            px_coef = np.polyfit(ts, xs, min(2, m - 1))
            py_coef = np.polyfit(ts, ys, min(2, m - 1))
            rms = float(np.sqrt(np.mean((xs - np.polyval(px_coef, ts)) ** 2 + (ys - np.polyval(py_coef, ts)) ** 2)))
            if rms > 1.7:
                continue
            tr.vx_start = float(np.polyval(np.polyder(px_coef), 0.0))
            tr.vy_start = float(np.polyval(np.polyder(py_coef), 0.0))
            tr.vx_end = float(np.polyval(np.polyder(px_coef), dur))
            tr.vy_end = float(np.polyval(np.polyder(py_coef), dur))
        else:
            rms = 0.25
            tr.vx_start = tr.vx_end = (xs[-1] - xs[0]) / dur
            tr.vy_start = tr.vy_end = (ys[-1] - ys[0]) / dur

        # Unmistakable open-grass free-ball flight check!
        # Nothing on a football pitch moves across open grass >2.2m from all players at >7 m/s EXCEPT the football!
        max_open_dist = max(d.min_player_dist for d in tr.dets)
        med_open_dist = float(np.median([d.min_player_dist for d in tr.dets]))
        tr.is_open_flight = (avg_spd >= 7.0 and max_open_dist >= 2.2) or (avg_spd >= 10.5)

        # Bonus if tracklet starts/ends near a player (pass origin / reception)
        player_end_bonus = 0.0
        if P > 0:
            d_s = float(np.nanmin(np.hypot(player_xs_b[:, ks[0]] - xs[0], player_ys_b[:, ks[0]] - ys[0])))
            d_e = float(np.nanmin(np.hypot(player_xs_b[:, ks[-1]] - xs[-1], player_ys_b[:, ks[-1]] - ys[-1])))
            if d_s < 3.5:
                player_end_bonus += 3.0
            if d_e < 3.5:
                player_end_bonus += 3.0

        cam_factor = math.exp(-(mean_cam_d / 32.0) ** 2)
        open_mult = 2.6 if tr.is_open_flight else (1.4 if med_open_dist >= 2.0 else 0.7)
        smooth_factor = min(2.2, 1.0 / (0.35 + rms))

        tr.quality = (
            (m ** 1.15) * (min(mean_sc, 180.0) / 42.0) * (0.40 + 0.60 * cam_factor) * open_mult * smooth_factor
            + player_end_bonus
        )
        validated.append(tr)

    validated.sort(key=lambda t: (t.t0, t.t1))
    return validated


def _solve_global_viterbi_ball_path(
    tracklets: list[BallTracklet],
    dt_b: float,
    player_xs_b: np.ndarray,
    player_ys_b: np.ndarray,
) -> list[BallTracklet]:
    """Exact global Dynamic Programming over verified physical tracklets."""
    M = len(tracklets)
    if M == 0:
        return []

    P = player_xs_b.shape[0]
    start_near_p = []
    end_near_p = []
    for tr in tracklets:
        if P > 0:
            ds = np.hypot(player_xs_b[:, tr.t0] - tr.dets[0].x_m, player_ys_b[:, tr.t0] - tr.dets[0].y_m)
            de = np.hypot(player_xs_b[:, tr.t1] - tr.dets[-1].x_m, player_ys_b[:, tr.t1] - tr.dets[-1].y_m)
            sp = [int(i) for i in np.where(ds < 4.0)[0]]
            ep = [int(i) for i in np.where(de < 4.0)[0]]
        else:
            sp, ep = [], []
        start_near_p.append(set(sp))
        end_near_p.append(set(ep))

    dp = np.array([tr.quality for tr in tracklets], dtype=np.float64)
    parent = np.full(M, -1, dtype=np.int32)
    max_gap_frames = int(round(32.0 / dt_b))

    for j in range(M):
        tj = tracklets[j]
        xj0, yj0 = tj.dets[0].x_m, tj.dets[0].y_m
        best_val = dp[j]
        best_i = -1

        for i in range(j - 1, -1, -1):
            ti = tracklets[i]
            gap_f = tj.t0 - ti.t1
            if gap_f > max_gap_frames or gap_f < 0:
                continue

            gap_s = max(dt_b, gap_f * dt_b)
            xi1, yi1 = ti.dets[-1].x_m, ti.dets[-1].y_m
            dist = math.hypot(xj0 - xi1, yj0 - yi1)
            req_spd = dist / gap_s

            max_reach = 34.0 * gap_s + (1.6 if gap_s <= 0.35 else 3.2)
            if dist > max_reach:
                continue

            trans = 0.0
            # 1. Extrapolated flight continuity bonus
            if gap_s <= 1.4:
                ex_x = xi1 + ti.vx_end * gap_s
                ex_y = yi1 + ti.vy_end * gap_s
                err_proj = math.hypot(xj0 - ex_x, yj0 - ex_y)
                if err_proj < 4.0:
                    trans += 12.0 * (1.0 - err_proj / 4.0)

            # 2. Same-player dribble/hold carry bonus
            if (end_near_p[i] & start_near_p[j]) and gap_s <= 7.0:
                trans += 9.5
            elif dist < 5.0 and gap_s <= 3.5:
                trans += 5.5

            # 3. Teleport / distance penalty
            if req_spd > 24.0 and gap_s < 2.5:
                trans -= 2.2 * (req_spd - 24.0)
            trans -= 0.24 * dist + 0.16 * gap_s

            cand_val = dp[i] + trans + tj.quality
            if cand_val > best_val:
                best_val = cand_val
                best_i = i

        dp[j] = best_val
        parent[j] = best_i

    end_idx = int(np.argmax(dp))
    path: list[BallTracklet] = []
    cur = end_idx
    while cur >= 0:
        path.append(tracklets[cur])
        cur = int(parent[cur])
    path.reverse()
    return path


def track_ball_high_precision(
    video_path: str,
    sampled_indices: list[int],
    H_smooth: list[np.ndarray | None],
    player_tracks: list[dict[str, Any]],
    camera_pos_3d: np.ndarray,
    ball_fps: float = 12.5,
    progress_cb=None,
    yolo_ball_seeds: list[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run dedicated zero-API high-precision ball tracker v6 (white + yellow hi-vis + YOLO neural seeds)."""
    cap = cv2.VideoCapture(video_path)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width, height = work_dimensions(src_w, src_h)

    if total_src / max(src_fps, 1.0) <= 1200.0:
        b_stride = max(1, int(round(src_fps / ball_fps)))
    else:
        b_stride = max(2, int(round(src_fps / min(ball_fps, 6.25))))
    eff_b_fps = src_fps / b_stride
    dt_b = 1.0 / eff_b_fps

    max_src = sampled_indices[-1] if sampled_indices else total_src - 1
    b_indices = list(range(0, max_src + 1, b_stride))
    n_k = len(b_indices)

    H_b = _interpolate_homographies(sampled_indices, H_smooth, b_indices, (height, width))

    s_idx_arr = np.asarray(sampled_indices, dtype=np.float64)
    b_idx_arr = np.asarray(b_indices, dtype=np.float64)
    P = len(player_tracks)
    player_xs_b = np.full((P, n_k), np.nan, dtype=np.float32)
    player_ys_b = np.full((P, n_k), np.nan, dtype=np.float32)
    for pi, tr in enumerate(player_tracks):
        v = ~np.isnan(tr["xs"])
        if v.sum() >= 2:
            player_xs_b[pi] = np.interp(b_idx_arr, s_idx_arr[v], tr["xs"][v])
            player_ys_b[pi] = np.interp(b_idx_arr, s_idx_arr[v], tr["ys"][v])
        elif v.sum() == 1:
            player_xs_b[pi] = float(tr["xs"][v][0])
            player_ys_b[pi] = float(tr["ys"][v][0])

    cam_cx = np.full(n_k, PITCH_LENGTH * 0.5, dtype=np.float32)
    cam_cy = np.full(n_k, PITCH_WIDTH * 0.5, dtype=np.float32)
    for k, H in enumerate(H_b):
        if H is not None:
            p = H @ np.array([width * 0.5, height * 0.52, 1.0])
            if abs(p[2]) > 1e-6:
                cam_cx[k] = float(np.clip(p[0] / p[2], 0.0, PITCH_LENGTH))
                cam_cy[k] = float(np.clip(p[1] / p[2], 0.0, PITCH_WIDTH))

    # 7-frame rolling buffer [k-3, k-2, k-1, k, k+1, k+2, k+3] for dual-baseline positive motion!
    all_cands: list[list[BallDet2D]] = [[] for _ in range(n_k)]
    buf_bgr: list[np.ndarray] = []
    buf_gray: list[np.ndarray] = []
    buf_L: list[np.ndarray] = []
    buf_k: list[int] = []

    src_i = 0
    b_ptr = 0
    while b_ptr < n_k:
        if not cap.grab():
            break
        if src_i == b_indices[b_ptr]:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            frame = resize_frame_to_work(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            L_ch = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

            buf_bgr.append(frame)
            buf_gray.append(gray)
            buf_L.append(L_ch)
            buf_k.append(b_ptr)

            if len(buf_bgr) == 7:
                mid_k = buf_k[3]
                H_mid = H_b[mid_k]
                if H_mid is not None:
                    L_p1 = _align_neighbor_L(buf_gray[2], buf_gray[3], buf_L[2])
                    L_n1 = _align_neighbor_L(buf_gray[4], buf_gray[3], buf_L[4])
                    L_p3 = _align_neighbor_L(buf_gray[0], buf_gray[3], buf_L[0])
                    L_n3 = _align_neighbor_L(buf_gray[6], buf_gray[3], buf_L[6])
                    all_cands[mid_k] = _extract_ball_candidates_frame(
                        buf_bgr[3],
                        buf_L[3],
                        L_p1,
                        L_n1,
                        L_p3,
                        L_n3,
                        H_mid,
                        mid_k,
                        float(cam_cx[mid_k]),
                        float(cam_cy[mid_k]),
                        player_xs_b[:, mid_k] if P > 0 else np.empty(0),
                        player_ys_b[:, mid_k] if P > 0 else np.empty(0),
                    )
                buf_bgr.pop(0)
                buf_gray.pop(0)
                buf_L.pop(0)
                buf_k.pop(0)

            b_ptr += 1
            if progress_cb and b_ptr % 250 == 0:
                progress_cb(b_ptr / max(1, n_k))
        src_i += 1
    cap.release()

    # Fuse local YOLO neural sports-ball seeds directly into nearest ball-rate frames!
    # Catches stationary set-piece balls, close-dribble balls near boots, and HD yellow/white balls cleanly.
    n_yolo_fused = 0
    if yolo_ball_seeds:
        for seed in yolo_ball_seeds:
            k_near = int(round(seed.src_frame_idx / max(1, b_stride)))
            if not (0 <= k_near < n_k):
                continue
            min_pd = 99.0
            if P > 0:
                valid_p = ~np.isnan(player_xs_b[:, k_near])
                if valid_p.any():
                    min_pd = float(np.min(np.hypot(player_xs_b[valid_p, k_near] - seed.x_m, player_ys_b[valid_p, k_near] - seed.y_m)))
            cam_d = math.hypot(seed.x_m - float(cam_cx[k_near]), seed.y_m - float(cam_cy[k_near]))
            # Avoid duplicating an existing motion candidate right on the same spot; instead boost its score!
            merged_existing = False
            for c in all_cands[k_near]:
                if math.hypot(c.x_m - seed.x_m, c.y_m - seed.y_m) < 1.8:
                    c.score = max(c.score, 115.0 + 140.0 * seed.conf)
                    merged_existing = True
                    break
            if not merged_existing:
                all_cands[k_near].append(
                    BallDet2D(
                        frame_k=k_near,
                        x_m=float(seed.x_m),
                        y_m=float(seed.y_m),
                        u=float(seed.u_work),
                        v=float(seed.v_work),
                        score=95.0 + 145.0 * float(seed.conf),
                        pos3=40.0,
                        dog=35.0,
                        cam_dist=cam_d,
                        min_player_dist=min_pd,
                    )
                )
            n_yolo_fused += 1

    tracklets = _build_physical_tracklets(all_cands, dt_b, player_xs_b, player_ys_b)
    selected = _solve_global_viterbi_ball_path(tracklets, dt_b, player_xs_b, player_ys_b)

    bx_b = np.full(n_k, np.nan, dtype=np.float32)
    by_b = np.full(n_k, np.nan, dtype=np.float32)
    conf_b = np.zeros(n_k, dtype=np.float32)
    flight_segments: list[tuple[int, int, float, float]] = []

    for tr in selected:
        ks = [d.frame_k for d in tr.dets]
        xs = [d.x_m for d in tr.dets]
        ys = [d.y_m for d in tr.dets]
        for idx_d in range(len(ks)):
            k = ks[idx_d]
            bx_b[k] = xs[idx_d]
            by_b[k] = ys[idx_d]
            conf_b[k] = min(1.0, tr.dets[idx_d].score / 100.0)
            if idx_d > 0 and ks[idx_d] - ks[idx_d - 1] == 2:
                km = ks[idx_d - 1] + 1
                bx_b[km] = 0.5 * (xs[idx_d - 1] + xs[idx_d])
                by_b[km] = 0.5 * (ys[idx_d - 1] + ys[idx_d])
                conf_b[km] = 0.7

        k0, k1 = ks[0], ks[-1]
        dur = max(dt_b, (k1 - k0) * dt_b)
        dist = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
        if dist >= 10.0 and dur >= 0.45:
            y_chord = np.interp(ks, [k0, k1], [ys[0], ys[-1]])
            dy_up = y_chord - np.asarray(ys)
            max_dy_up = float(np.max(dy_up))
            Yc = max(PITCH_WIDTH + 18.0, float(camera_pos_3d[1]))
            Zc = max(18.0, float(camera_pos_3d[2]))
            mid_y = 0.5 * (ys[0] + ys[-1])
            parallax_z = 0.0
            if max_dy_up > 0.65:
                parallax_z = Zc * max_dy_up / max(15.0, (Yc - mid_y) + max_dy_up)
                parallax_z = float(np.clip(parallax_z, 0.0, 16.0))
                for idx_d in range(1, len(ks) - 1):
                    if dy_up[idx_d] > 0.4:
                        by_b[ks[idx_d]] = float(y_chord[idx_d])
            flight_segments.append((k0, k1, dist, parallax_z))

    # Intelligent gap bridging: same-player carry locking + smooth occluded pass interpolation
    for idx_t in range(len(selected) - 1):
        ta = selected[idx_t]
        tb = selected[idx_t + 1]
        k1, k2 = ta.t1, tb.t0
        gap = k2 - k1
        if gap <= 1:
            continue
        gap_s = gap * dt_b
        xa, ya = float(bx_b[k1]), float(by_b[k1])
        xb, yb = float(bx_b[k2]), float(by_b[k2])

        carrier_idx = -1
        if P > 0 and gap_s <= 6.5:
            best_cd = 4.0
            for pi in range(P):
                if np.isnan(player_xs_b[pi, k1]) or np.isnan(player_xs_b[pi, k2]):
                    continue
                d1 = math.hypot(float(player_xs_b[pi, k1]) - xa, float(player_ys_b[pi, k1]) - ya)
                d2 = math.hypot(float(player_xs_b[pi, k2]) - xb, float(player_ys_b[pi, k2]) - yb)
                if d1 < 4.0 and d2 < 4.0 and 0.5 * (d1 + d2) < best_cd:
                    best_cd = 0.5 * (d1 + d2)
                    carrier_idx = pi

        if carrier_idx >= 0:
            px_s = player_xs_b[carrier_idx, k1 : k2 + 1]
            py_s = player_ys_b[carrier_idx, k1 : k2 + 1]
            ox0, oy0 = xa - float(px_s[0]), ya - float(py_s[0])
            ox1, oy1 = xb - float(px_s[-1]), yb - float(py_s[-1])
            for f in range(k1 + 1, k2):
                u = (f - k1) / gap
                w_end = (1.0 - math.sin(math.pi * u)) ** 2
                bx_b[f] = float(px_s[f - k1]) + w_end * ((1 - u) * ox0 + u * ox1)
                by_b[f] = float(py_s[f - k1]) + w_end * ((1 - u) * oy0 + u * oy1)
                conf_b[f] = 0.55
        else:
            dist_g = math.hypot(xb - xa, yb - ya)
            if gap_s <= 4.5 and dist_g >= 12.0 and dist_g / gap_s >= 8.5:
                flight_segments.append((k1, k2, dist_g, 0.0))
            for f in range(k1 + 1, k2):
                u = (f - k1) / gap
                bx_b[f] = xa + u * (xb - xa)
                by_b[f] = ya + u * (yb - ya)
                conf_b[f] = 0.25 if gap_s <= 3.0 else 0.1

    valid_k = np.where(~np.isnan(bx_b))[0]
    if valid_k.size >= 2:
        first_k, last_k = int(valid_k[0]), int(valid_k[-1])
        bx_b[:first_k] = bx_b[first_k]
        by_b[:first_k] = by_b[first_k]
        bx_b[last_k + 1 :] = bx_b[last_k]
        by_b[last_k + 1 :] = by_b[last_k]
        still_nan = np.isnan(bx_b)
        if still_nan.any():
            ok = ~still_nan
            bx_b = np.interp(np.arange(n_k), np.where(ok)[0], bx_b[ok]).astype(np.float32)
            by_b = np.interp(np.arange(n_k), np.where(ok)[0], by_b[ok]).astype(np.float32)
    else:
        bx_b = cam_cx.copy()
        by_b = cam_cy.copy()

    # Eliminate any residual 1-2 frame junction spikes (> 36 m/s) smoothly
    if n_k >= 5:
        for _ in range(2):
            sp_step = np.hypot(np.diff(bx_b), np.diff(by_b)) / dt_b
            bad = np.where(sp_step > 36.0)[0]
            if bad.size == 0:
                break
            for bi in bad:
                k_lo = max(0, bi - 1)
                k_hi = min(n_k - 1, bi + 2)
                if k_hi > k_lo + 1:
                    for kk in range(k_lo + 1, k_hi):
                        u = (kk - k_lo) / (k_hi - k_lo)
                        bx_b[kk] = bx_b[k_lo] + u * (bx_b[k_hi] - bx_b[k_lo])
                        by_b[kk] = by_b[k_lo] + u * (by_b[k_hi] - by_b[k_lo])

    if n_k >= 9:
        bx_b = savgol_filter(bx_b, 5, 2).astype(np.float32)
        by_b = savgol_filter(by_b, 5, 2).astype(np.float32)
    bx_b = np.clip(bx_b, 0.0, PITCH_LENGTH)
    by_b = np.clip(by_b, 0.0, PITCH_WIDTH)

    R_BALL = 0.11
    bz_b = np.full(n_k, R_BALL, dtype=np.float32)
    for k0, k1, dist, parallax_z in flight_segments:
        dur = max(dt_b, (k1 - k0) * dt_b)
        avg_spd = dist / dur
        g_apex = 0.5 * 9.81 * ((dur * 0.5) ** 2)

        if parallax_z > 1.2:
            z_max = float(np.clip(0.65 * parallax_z + 0.35 * min(g_apex * 0.65, 14.0), 1.2, 15.0))
        elif dist >= 28.0 and dur >= 1.2:
            z_max = float(np.clip(g_apex * 0.62, 3.5, 14.0))
        elif dist >= 16.0 and dur >= 0.85:
            z_max = float(np.clip(g_apex * 0.45, 1.4, 6.5))
        elif dist >= 10.0 and avg_spd >= 15.0:
            z_max = float(np.clip(0.08 * dist, 0.5, 2.2))
        else:
            continue

        for k in range(k0, k1 + 1):
            u = (k - k0) / max(1, k1 - k0)
            bz_b[k] = max(bz_b[k], R_BALL + 4.0 * z_max * u * (1.0 - u))

        bounce_k = min(n_k - 1 - k1, int(round(0.45 / dt_b)))
        if bounce_k >= 2 and z_max > 2.2:
            b_amp = min(1.3, z_max * 0.16)
            for b in range(1, bounce_k + 1):
                u = b / (bounce_k + 1)
                bz_b[k1 + b] = max(bz_b[k1 + b], R_BALL + 4.0 * b_amp * u * (1.0 - u))

    bx = np.interp(s_idx_arr, b_idx_arr, bx_b).astype(np.float32)
    by = np.interp(s_idx_arr, b_idx_arr, by_b).astype(np.float32)
    bz = np.interp(s_idx_arr, b_idx_arr, bz_b).astype(np.float32)
    conf = np.interp(s_idx_arr, b_idx_arr, conf_b).astype(np.float32)

    direct_frames = sum(len(t.dets) for t in selected)
    open_flights = sum(1 for t in selected if t.is_open_flight)
    stats_info = {
        "ball_fps": round(eff_b_fps, 2),
        "ball_frames": n_k,
        "candidate_tracklets": len(tracklets),
        "selected_tracklets": len(selected),
        "open_flight_tracklets": open_flights,
        "direct_detections": direct_frames,
        "direct_coverage_pct": round(100.0 * direct_frames / max(1, n_k), 1),
        "aerial_flights": len(flight_segments),
    }
    return bx, by, bz, conf, stats_info
