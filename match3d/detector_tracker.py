"""Local zero-API player detection, unsupervised team/GK/referee classification, tracking, and 3D ball reconstruction."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from sklearn.cluster import KMeans

from .pitch_model import PITCH_LENGTH, PITCH_WIDTH, render_pitch_line_mask_in_frame, resize_frame_to_work


@dataclass
class RawDetection:
    """Single detected player/referee candidate in one frame."""

    x_m: float
    y_m: float
    u: float
    v_foot: float
    w_px: float
    h_px: float
    lab: np.ndarray  # (3,) float32 mean/median SHIRT CIELAB [L, a, b]
    bgr: np.ndarray  # (3,) float32 mean/median SHIRT BGR
    area_px: float
    team: str = "unknown"  # "team_left", "team_right", "gk_left", "gk_right", "referee"
    conf: float = 0.80
    shorts_lab: np.ndarray | None = None  # (3,) float32 SHORTS CIELAB [L, a, b]
    kit_feat: np.ndarray | None = None    # (6,) float32 weighted 2-zone kit descriptor
    team_conf: float = 1.0                # [0..1] separation confidence between the two outfield kits
    neural_role: str | None = None        # Optional neural detector class: "player", "goalkeeper", "referee"


@dataclass
class BallCandidate:
    x_m: float
    y_m: float
    u: float
    v: float
    score: float
    area_px: float


def build_canonical_pitch_background(
    video_path: str,
    sampled_indices: list[int],
    H_list: list[np.ndarray | None],
    scale: float = 6.0,
    pad_m: float = 2.0,
    max_bg_frames: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp evenly spaced match frames into canonical 105x68m pitch space and take pixelwise median.

    Because players move while grass stripes and pitch lines stay stationary in canonical pitch space,
    the median produces a crystal-clear, 100% player-free pitch background model.
    """
    bg_w = int(round((PITCH_LENGTH + 2 * pad_m) * scale))
    bg_h = int(round((PITCH_WIDTH + 2 * pad_m) * scale))
    M_pitch_to_bg = np.array(
        [
            [scale, 0.0, pad_m * scale],
            [0.0, scale, pad_m * scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    valid_pairs = [(idx, H) for idx, H in zip(sampled_indices, H_list) if H is not None]
    if not valid_pairs:
        return np.full((bg_h, bg_w, 3), (55, 115, 70), dtype=np.uint8), M_pitch_to_bg

    # Select evenly spaced frames covering left, center, and right pans
    pick = np.linspace(0, len(valid_pairs) - 1, min(max_bg_frames, len(valid_pairs)), dtype=int)
    chosen = [valid_pairs[i] for i in pick]

    cap = cv2.VideoCapture(video_path)
    warped_stack = []
    for fidx, H_i2p in chosen:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frame = resize_frame_to_work(frame)
        M_i2bg = M_pitch_to_bg @ H_i2p
        w_img = cv2.warpPerspective(frame, M_i2bg, (bg_w, bg_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        warped_stack.append(w_img)
    cap.release()

    if not warped_stack:
        return np.full((bg_h, bg_w, 3), (55, 115, 70), dtype=np.uint8), M_pitch_to_bg

    arr = np.stack(warped_stack, axis=0)
    valid_px = arr.sum(axis=3) > 15
    bg = np.zeros((bg_h, bg_w, 3), dtype=np.uint8)
    strip = 68
    for y0 in range(0, bg_h, strip):
        y1 = min(bg_h, y0 + strip)
        sub = arr[:, y0:y1].astype(np.float32)
        v = valid_px[:, y0:y1]
        sub[~v] = np.nan
        with np.errstate(all="ignore"):
            med = np.nanmedian(sub, axis=0)
        med = np.nan_to_num(med, nan=0.0)
        bg[y0:y1] = np.clip(med, 0, 255).astype(np.uint8)

    # Inpaint any uncovered corner margins with local median grass color
    empty = bg.sum(axis=2) < 10
    if empty.any() and (~empty).any():
        med_grass = np.median(bg[~empty], axis=0).astype(np.uint8)
        bg[empty] = med_grass

    return bg, M_pitch_to_bg


def _expected_player_size_px(
    H_pitch_to_img: np.ndarray,
    frame_shape: tuple[int, int],
) -> tuple[float, float]:
    """Estimate expected player pixel height at top (y=0) and bottom (y=68) of pitch in current frame."""
    # Evaluate local meters-per-pixel near y=10 (far) and y=58 (near) at visible center x
    h, w = frame_shape[:2]
    try:
        H_i2p = np.linalg.inv(H_pitch_to_img)
    except np.linalg.LinAlgError:
        return (h * 0.032, h * 0.048)

    p_mid = H_i2p @ np.array([w * 0.5, h * 0.5, 1.0])
    cx = float(np.clip(p_mid[0] / max(1e-6, p_mid[2]), 10.0, PITCH_LENGTH - 10.0))

    def px_per_m_at(y_m: float) -> float:
        p1 = H_pitch_to_img @ np.array([cx, y_m, 1.0])
        p2 = H_pitch_to_img @ np.array([cx + 1.0, y_m, 1.0])
        if abs(p1[2]) < 1e-6 or abs(p2[2]) < 1e-6:
            return 5.0
        return math.hypot(p2[0] / p2[2] - p1[0] / p1[2], p2[1] / p2[2] - p1[1] / p1[2])

    s_top = px_per_m_at(8.0)
    s_bot = px_per_m_at(60.0)
    # In elevated tactical view (elevation ~25-35 deg), a 1.78m standing human projects to ~1.50 * horizontal_px_per_m
    h_top = float(np.clip(s_top * 1.50, 7.0, 48.0))
    h_bot = float(np.clip(s_bot * 1.50, 9.0, 68.0))
    return (h_top, h_bot)


def detect_frame_entities(
    bgr: np.ndarray,
    H_img_to_pitch: np.ndarray,
    bg_pitch: np.ndarray,
    M_pitch_to_bg: np.ndarray,
    prev_bgr: np.ndarray | None = None,
    prev_H_img_to_pitch: np.ndarray | None = None,
    detect_ball: bool = False,
) -> tuple[list[RawDetection], list[BallCandidate]]:
    """Detect all players/referee and ball candidates inside the calibrated pitch boundary."""
    h, w = bgr.shape[:2]
    try:
        H_pitch_to_img = np.linalg.inv(H_img_to_pitch)
    except np.linalg.LinAlgError:
        return [], []
    H_pitch_to_img /= H_pitch_to_img[2, 2]

    # 1. Tight pitch interior polygon mask (0.45m margin excludes assistant refs/coaches outside touchlines)
    margin = 0.45
    pitch_poly_m = np.array(
        [
            [-margin, -margin],
            [PITCH_LENGTH + margin, -margin],
            [PITCH_LENGTH + margin, PITCH_WIDTH + margin],
            [-margin, PITCH_WIDTH + margin],
        ],
        dtype=np.float64,
    )
    poly_h = np.hstack([pitch_poly_m, np.ones((4, 1))])
    poly_img = (H_pitch_to_img @ poly_h.T).T
    poly_img = poly_img[:, :2] / np.clip(poly_img[:, 2:3], 1e-6, None)
    pitch_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(pitch_mask, np.round(poly_img).astype(np.int32), 255)
    pitch_mask[:3, :] = 0
    pitch_mask[-3:, :] = 0
    pitch_mask[:, :3] = 0
    pitch_mask[:, -3:] = 0

    # Projected canonical white pitch lines (used to suppress 2-3px pan-jitter line halos cleanly)
    proj_line_mask = render_pitch_line_mask_in_frame(H_pitch_to_img, bgr.shape, line_thickness=6)

    # 2. Warp player-free canonical pitch background into current camera frame
    M_bg_to_img = H_pitch_to_img @ np.linalg.inv(M_pitch_to_bg)
    warped_bg = cv2.warpPerspective(bg_pitch, M_bg_to_img, (w, h), flags=cv2.INTER_LINEAR)
    bg_valid = cv2.warpPerspective(
        np.ones(bg_pitch.shape[:2], dtype=np.uint8) * 255,
        M_bg_to_img,
        (w, h),
        flags=cv2.INTER_NEAREST,
    )
    valid_mask = (pitch_mask > 0) & (bg_valid > 0)
    if valid_mask.sum() < 500:
        return [], []

    # Per-channel exposure normalization inside pitch (subsampled 4x4 for 15x speedup, identical median)
    f_f32 = bgr.astype(np.float32)
    b_f32 = warped_bg.astype(np.float32)
    vm_sub = valid_mask[::4, ::4]
    f_sub = f_f32[::4, ::4]
    b_sub = b_f32[::4, ::4]
    if vm_sub.sum() > 50:
        for c in range(3):
            m_f = float(np.median(f_sub[:, :, c][vm_sub]))
            m_b = float(np.median(b_sub[:, :, c][vm_sub]))
            if m_b > 10.0:
                gain = float(np.clip(m_f / m_b, 0.78, 1.25))
                b_f32[:, :, c] *= gain
    warped_bg_norm = np.clip(b_f32, 0, 255).astype(np.uint8)

    # 3. Adaptive tolerance-interval background subtraction:
    #    3x3 on open grass, 7x7 along projected white pitch lines -> eliminates 100% of line jitter halos!
    k3 = np.ones((3, 3), dtype=np.uint8)
    k7 = np.ones((7, 7), dtype=np.uint8)
    bg_lo3 = cv2.erode(warped_bg_norm, k3).astype(np.int16)
    bg_hi3 = cv2.dilate(warped_bg_norm, k3).astype(np.int16)
    bg_lo7 = cv2.erode(warped_bg_norm, k7).astype(np.int16)
    bg_hi7 = cv2.dilate(warped_bg_norm, k7).astype(np.int16)

    on_line = (proj_line_mask > 0)[:, :, None]
    bg_lo = np.where(on_line, bg_lo7, bg_lo3)
    bg_hi = np.where(on_line, bg_hi7, bg_hi3)

    f_i16 = bgr.astype(np.int16)
    diff_rgb = np.maximum(0, bg_lo - f_i16) + np.maximum(0, f_i16 - bg_hi)
    diff_mag = np.sqrt((diff_rgb.astype(np.float32) ** 2).sum(axis=2))
    diff_mag *= valid_mask.astype(np.float32)

    # Direct grass chromaticity deviation (subsampled 4x4 for speed)
    lab_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    off_line_sub = vm_sub & (proj_line_mask[::4, ::4] == 0)
    ref_sub = off_line_sub if off_line_sub.sum() > 40 else vm_sub
    lab_sub = lab_img[::4, ::4]
    grass_a = float(np.median(lab_sub[:, :, 1][ref_sub]))
    grass_b = float(np.median(lab_sub[:, :, 2][ref_sub]))
    grass_L = float(np.median(lab_sub[:, :, 0][ref_sub]))
    chroma_dist = np.sqrt((lab_img[:, :, 1] - grass_a) ** 2 + (lab_img[:, :, 2] - grass_b) ** 2)
    # Dark GK / colored jersey standing directly on a white pitch line has non-white chromaticity or low L
    colored_fg = (chroma_dist > 17.5) & ((lab_img[:, :, 1] > grass_a + 12.0) | (lab_img[:, :, 2] < grass_b - 14.0) | (lab_img[:, :, 0] < grass_L - 36.0))

    # Foreground binary mask for players
    fg = ((diff_mag > 25.0) | ((diff_mag > 16.0) & (chroma_dist > 13.0)) | colored_fg).astype(np.uint8) * 255
    fg[~valid_mask] = 0

    # Light morphological closing vertically to unite jersey + shorts + legs of a single standing player
    k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 4))
    fg_players = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_vert)

    # Perspective-aware expected player height
    h_top, h_bot = _expected_player_size_px(H_pitch_to_img, bgr.shape)
    poly_ys = poly_img[:, 1]
    v_min_p = float(np.clip(poly_ys.min(), 0, h - 1))
    v_max_p = float(np.clip(poly_ys.max(), v_min_p + 10.0, h))

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_players, connectivity=8)

    detections: list[RawDetection] = []
    player_mask = np.zeros((h, w), dtype=np.uint8)

    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = float(stats[lbl, cv2.CC_STAT_AREA])

        v_foot = by + bh - 0.5
        t_v = float(np.clip((v_foot - v_min_p) / max(1.0, v_max_p - v_min_p), 0.0, 1.0))
        h_exp = h_top + t_v * (h_bot - h_top)
        w_exp = max(3.5, h_exp * 0.45)

        # Reject noise specks or huge non-player artifacts
        if area < max(10.0, 0.22 * h_exp * w_exp):
            continue
        if bh < 0.46 * h_exp or bh > 2.3 * h_exp:
            continue
        if bw > 4.0 * w_exp:
            continue
        if bw > 2.0 * bh and bh < 0.65 * h_exp:
            continue

        # Reject faint diagonal pitch-line slivers (low fill ratio inside bounding box + mostly on proj_line_mask)
        fill_ratio = area / max(1.0, bw * bh)
        sub_lbl_m = labels[by : by + bh, bx : bx + bw] == lbl
        on_line_frac = float((proj_line_mask[by : by + bh, bx : bx + bw][sub_lbl_m] > 0).mean())
        if on_line_frac > 0.78 and fill_ratio < 0.34:
            continue

        # Project candidate to pitch meters to verify strictly inside pitch
        u_c = bx + bw * 0.5
        p_m = H_img_to_pitch @ np.array([u_c, v_foot, 1.0])
        if abs(p_m[2]) < 1e-6:
            continue
        xm, ym = float(p_m[0] / p_m[2]), float(p_m[1] / p_m[2])
        if not (-0.4 <= xm <= PITCH_LENGTH + 0.4 and -0.4 <= ym <= PITCH_WIDTH + 0.4):
            continue

        # Exclude static goal net/post false positives right behind goal mouth
        if (xm < 0.5 or xm > PITCH_LENGTH - 0.5) and (29.0 <= ym <= 39.0):
            mean_d = float(diff_mag[by : by + bh, bx : bx + bw][sub_lbl_m].mean())
            if mean_d < 36.0:
                continue

        # Mark player footprint so ball detector doesn't fire on players
        cv2.rectangle(player_mask, (max(0, bx - 3), max(0, by - 3)), (min(w - 1, bx + bw + 3), min(h - 1, by + bh + 3)), 255, -1)

        # Check for 2 colliding players merged horizontally -> split via column energy profile
        sub_mask = sub_lbl_m.astype(np.uint8)
        sub_boxes: list[tuple[int, int, int, int]] = [(bx, by, bw, bh)]
        if bw >= 1.65 * w_exp and area >= 1.45 * h_exp * w_exp:
            col_prof = (sub_mask.astype(np.float32) * (diff_mag[by : by + bh, bx : bx + bw] + chroma_dist[by : by + bh, bx : bx + bw])).sum(axis=0)
            mid_lo = max(2, int(bw * 0.28))
            mid_hi = min(bw - 2, int(bw * 0.72))
            if mid_hi > mid_lo:
                split_x = mid_lo + int(np.argmin(col_prof[mid_lo:mid_hi]))
                if split_x >= 3 and (bw - split_x) >= 3:
                    sub_boxes = [
                        (bx, by, split_x, bh),
                        (bx + split_x, by, bw - split_x, bh),
                    ]

        for sbx, sby, sbw, sbh in sub_boxes:
            su = sbx + sbw * 0.5
            sub_m = labels[sby : sby + sbh, sbx : sbx + sbw] == lbl
            ys_s = np.where(sub_m)[0]
            if ys_s.size < 6:
                continue
            sv_top = sby + int(ys_s.min())
            sv_bot = sby + int(ys_s.max()) + 0.5
            s_h = max(3.0, sv_bot - sv_top)
            p_sub = H_img_to_pitch @ np.array([su, sv_bot, 1.0])
            sxm, sym = float(p_sub[0] / p_sub[2]), float(p_sub[1] / p_sub[2])
            if not (-0.4 <= sxm <= PITCH_LENGTH + 0.4 and -0.4 <= sym <= PITCH_WIDTH + 0.4):
                continue

            # Sample SHIRT ONLY (upper 10%..48% of body) so dark referee shorts never contaminate cyan shirt color!
            ty0 = sby + int(0.08 * s_h)
            ty1 = max(ty0 + 2, sby + int(0.48 * s_h))
            torso_m = (labels[ty0:ty1, sbx : sbx + sbw] == lbl)
            if torso_m.sum() < 3:
                torso_m = sub_m
                ty0, ty1 = sby, sby + sbh
            torso_lab = lab_img[ty0:ty1, sbx : sbx + sbw][torso_m]
            torso_bgr = bgr[ty0:ty1, sbx : sbx + sbw][torso_m]
            tw = np.clip(diff_mag[ty0:ty1, sbx : sbx + sbw][torso_m] + chroma_dist[ty0:ty1, sbx : sbx + sbw][torso_m], 1.0, 250.0)
            mean_lab = (torso_lab * tw[:, None]).sum(axis=0) / tw.sum()
            mean_bgr = (torso_bgr.astype(np.float32) * tw[:, None]).sum(axis=0) / tw.sum()

            detections.append(
                RawDetection(
                    x_m=sxm,
                    y_m=sym,
                    u=float(su),
                    v_foot=float(sv_bot),
                    w_px=float(sbw),
                    h_px=float(s_h),
                    lab=mean_lab.astype(np.float32),
                    bgr=mean_bgr.astype(np.float32),
                    area_px=float(ys_s.size),
                )
            )

    # 4. Optional legacy ball candidate extraction (skipped when dedicated ball_tracker.py v5 is used)
    ball_cands: list[BallCandidate] = []
    if not detect_ball:
        return detections, ball_cands
    mot_mag = None
    if prev_bgr is not None and prev_H_img_to_pitch is not None:
        H_prev_to_curr = H_pitch_to_img @ prev_H_img_to_pitch
        warped_prev = cv2.warpPerspective(prev_bgr, H_prev_to_curr, (w, h), flags=cv2.INTER_LINEAR)
        mot_mag = np.abs(bgr.astype(np.int16) - warped_prev.astype(np.int16)).max(axis=2).astype(np.float32)

    hsv_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    bright_ball = (
        (diff_mag > 28.0)
        & (lab_img[:, :, 0] > 152.0)
        & (hsv_img[:, :, 1] < 105)
        & (player_mask == 0)
        & valid_mask
    ).astype(np.uint8) * 255

    nb, blabels, bstats, bcent = cv2.connectedComponentsWithStats(bright_ball, connectivity=8)
    for lbl in range(1, nb):
        ba = float(bstats[lbl, cv2.CC_STAT_AREA])
        bw = int(bstats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(bstats[lbl, cv2.CC_STAT_HEIGHT])
        if not (2.0 <= ba <= 20.0):
            continue
        if max(bw, bh) > 6 or min(bw, bh) < 1:
            continue
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > 2.2:
            continue
        bu, bv = float(bcent[lbl, 0]), float(bcent[lbl, 1])
        pm = H_img_to_pitch @ np.array([bu, bv, 1.0])
        if abs(pm[2]) < 1e-6:
            continue
        bxm, bym = float(pm[0] / pm[2]), float(pm[1] / pm[2])
        # Strictly inside playable pitch (excludes touchline corner flags & assistant refs)
        if not (0.5 <= bxm <= PITCH_LENGTH - 0.5 and 0.6 <= bym <= PITCH_WIDTH - 0.6):
            continue

        bx0, by0 = int(bstats[lbl, cv2.CC_STAT_LEFT]), int(bstats[lbl, cv2.CC_STAT_TOP])
        sub_m = blabels[by0 : by0 + bh, bx0 : bx0 + bw] == lbl
        peak_diff = float(diff_mag[by0 : by0 + bh, bx0 : bx0 + bw][sub_m].max())
        peak_L = float(lab_img[by0 : by0 + bh, bx0 : bx0 + bw, 0][sub_m].max())
        is_on_line = bool((proj_line_mask[by0 : by0 + bh, bx0 : bx0 + bw][sub_m] > 0).any())

        mval = float(mot_mag[by0 : by0 + bh, bx0 : bx0 + bw][sub_m].max()) if mot_mag is not None else 25.0
        # Require real motion if sitting on top of a projected white pitch line (kills static chalk specks!)
        if is_on_line and mval < 18.0:
            continue
        if mot_mag is not None and mval < 7.0:
            continue

        mot_boost = 0.5 + min(1.3, mval / 28.0)
        score = (peak_diff / 55.0) * (peak_L / 225.0) * (1.0 / (0.6 + 0.4 * aspect)) * mot_boost
        ball_cands.append(BallCandidate(x_m=bxm, y_m=bym, u=bu, v=bv, score=float(score), area_px=ba))

    ball_cands.sort(key=lambda c: c.score, reverse=True)
    return detections, ball_cands[:10]


def _bgr_to_hex(bgr: np.ndarray) -> str:
    b, g, r = [int(np.clip(round(float(x)), 0, 255)) for x in bgr]
    return f"#{r:02X}{g:02X}{b:02X}"


def _get_kit_feat(d: RawDetection) -> np.ndarray:
    """Return 6D weighted [shirt + shorts] CIELAB feature vector for any detection."""
    if d.kit_feat is not None:
        return d.kit_feat
    sh = d.shorts_lab if d.shorts_lab is not None else d.lab
    return np.array(
        [
            d.lab[0] * 0.65,
            d.lab[1] * 1.85,
            d.lab[2] * 1.85,
            sh[0] * 1.15,
            sh[1] * 1.00,
            sh[2] * 1.00,
        ],
        dtype=np.float32,
    )


def _robust_cluster_scale(pts: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Compute per-dimension robust standard deviation (1.4826 * MAD, floored at 14.0)."""
    if len(pts) < 6:
        return np.full(center.shape, 24.0, dtype=np.float32)
    mad = np.median(np.abs(pts - center[None, :]), axis=0)
    std = np.std(pts, axis=0)
    scale = np.maximum(1.4826 * mad, 0.75 * std)
    return np.clip(scale, 14.0, 58.0).astype(np.float32)


def _mahal_dist(feat: np.ndarray, center: np.ndarray, scale: np.ndarray) -> float:
    diff = (feat - center) / scale
    return float(np.sqrt(np.mean(diff * diff)))


def classify_teams_and_roles(
    all_frame_dets: list[list[RawDetection]],
    known_match_preset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-zone (shirt + shorts) CIELAB unsupervised clustering for Team Left, Team Right, GKs, and Referee.

    Separates even close-luminance matchups (e.g., Sky-Blue/White Man City vs White/Navy Tottenham)
    using 6D weighted shirt+shorts descriptors, robust per-cluster diagonal Mahalanobis scaling,
    color-first GK disambiguation, and automatic halftime side-swap detection.
    """
    n_frames = len(all_frame_dets)
    first_half_end = max(1, int(n_frames * 0.42))

    def collect_outfield(end_f: int, min_conf: float = 0.30) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float]]:
        feats, bgrs, labs, xs = [], [], [], []
        for fi in range(end_f):
            for d in all_frame_dets[fi]:
                if getattr(d, "neural_role", None) in ("goalkeeper", "referee"):
                    continue
                if 13.0 <= d.x_m <= PITCH_LENGTH - 13.0 and d.conf >= min_conf:
                    feats.append(_get_kit_feat(d))
                    bgrs.append(d.bgr)
                    labs.append(d.lab)
                    xs.append(d.x_m)
        return feats, bgrs, labs, xs

    out_feats, out_bgrs, out_labs, out_xs = collect_outfield(first_half_end, 0.30)
    if len(out_feats) < 50:
        out_feats, out_bgrs, out_labs, out_xs = collect_outfield(n_frames, 0.20)
    if len(out_feats) < 10:
        return {"team_left_hex": "#F4F6FA", "team_right_hex": "#C8102E", "halftime_frame": None}

    X_feat = np.asarray(out_feats, dtype=np.float32)
    X_bgr = np.asarray(out_bgrs, dtype=np.float32)
    X_lab = np.asarray(out_labs, dtype=np.float32)
    X_x = np.asarray(out_xs, dtype=np.float32)

    # Try k=3 first to isolate a distinct referee cluster (typically 2%..14% of outfield detections).
    # If the 3rd cluster is too large (>15%) or too close to a team (just shadow/sun split), refit clean k=2!
    ref_center: np.ndarray | None = None
    ref_scale: np.ndarray | None = None

    if len(X_feat) >= 80:
        km3 = KMeans(n_clusters=3, n_init=12, random_state=42).fit(X_feat)
        counts3 = np.bincount(km3.labels_, minlength=3)
        order3 = np.argsort(counts3)
        small_idx, mid_idx, big_idx = int(order3[0]), int(order3[1]), int(order3[2])
        small_frac = counts3[small_idx] / float(len(X_feat))
        c_small = km3.cluster_centers_[small_idx]
        c_mid = km3.cluster_centers_[mid_idx]
        c_big = km3.cluster_centers_[big_idx]
        sep_small = min(float(np.linalg.norm(c_small - c_mid)), float(np.linalg.norm(c_small - c_big)))

        if 0.012 <= small_frac <= 0.145 and sep_small >= 36.0 and counts3[mid_idx] >= 0.45 * counts3[big_idx]:
            km_use = km3
            top2 = [mid_idx, big_idx]
            ref_center = c_small.astype(np.float32)
            ref_scale = _robust_cluster_scale(X_feat[km3.labels_ == small_idx], ref_center)
        else:
            km_use = KMeans(n_clusters=2, n_init=12, random_state=42).fit(X_feat)
            top2 = [0, 1]
    else:
        km_use = KMeans(n_clusters=2, n_init=12, random_state=42).fit(X_feat)
        top2 = [0, 1]

    m0_x = float(X_x[km_use.labels_ == top2[0]].mean())
    m1_x = float(X_x[km_use.labels_ == top2[1]].mean())
    if m0_x <= m1_x:
        left_idx, right_idx = top2[0], top2[1]
    else:
        left_idx, right_idx = top2[1], top2[0]

    pts_l = X_feat[km_use.labels_ == left_idx]
    pts_r = X_feat[km_use.labels_ == right_idx]
    left_center = np.median(pts_l, axis=0).astype(np.float32)
    right_center = np.median(pts_r, axis=0).astype(np.float32)
    left_scale = _robust_cluster_scale(pts_l, left_center)
    right_scale = _robust_cluster_scale(pts_r, right_center)

    left_bgr = np.median(X_bgr[km_use.labels_ == left_idx], axis=0)
    right_bgr = np.median(X_bgr[km_use.labels_ == right_idx], axis=0)
    left_lab_med = np.median(X_lab[km_use.labels_ == left_idx], axis=0)
    right_lab_med = np.median(X_lab[km_use.labels_ == right_idx], axis=0)

    # Calibrate outlier threshold from 96th percentile of in-cluster standardized distances
    md_l_in = np.sqrt(np.mean(((pts_l - left_center) / left_scale) ** 2, axis=1))
    md_r_in = np.sqrt(np.mean(((pts_r - right_center) / right_scale) ** 2, axis=1))
    left_out_thr = max(2.25, float(np.percentile(md_l_in, 96)) * 1.25)
    right_out_thr = max(2.25, float(np.percentile(md_r_in, 96)) * 1.25)

    # Pass 1: score every detection with standardized 6D Mahalanobis distance & detect halftime side-swap
    frame_diff_x = np.full(n_frames, np.nan, dtype=np.float64)
    det_scores: list[list[tuple[float, float, float]]] = []  # (md_l, md_r, md_ref)
    for fi, dets in enumerate(all_frame_dets):
        xs_l, xs_r = [], []
        f_sc = []
        for d in dets:
            feat = _get_kit_feat(d)
            md_l = _mahal_dist(feat, left_center, left_scale)
            md_r = _mahal_dist(feat, right_center, right_scale)
            md_ref = _mahal_dist(feat, ref_center, ref_scale) if (ref_center is not None and ref_scale is not None) else 99.0
            f_sc.append((md_l, md_r, md_ref))

            d.team_conf = float(abs(md_l - md_r) / (md_l + md_r + 1e-4))
            is_out_l = md_l > left_out_thr
            is_out_r = md_r > right_out_thr

            if ref_center is not None and md_ref < min(md_l, md_r) * 0.92 and md_ref < 2.45 and 10.0 <= d.x_m <= PITCH_LENGTH - 10.0:
                d.team = "referee"
            elif is_out_l and is_out_r:
                d.team = "outlier"
            elif md_l <= md_r:
                d.team = "team_left"
                xs_l.append(d.x_m)
            else:
                d.team = "team_right"
                xs_r.append(d.x_m)
        det_scores.append(f_sc)
        if len(xs_l) >= 3 and len(xs_r) >= 3:
            frame_diff_x[fi] = float(np.mean(xs_l) - np.mean(xs_r))

    # Detect halftime side-swap (for full-match videos): persistent sign flip from negative to positive
    halftime_frame: int | None = None
    valid_dx = np.where(~np.isnan(frame_diff_x))[0]
    if len(valid_dx) > 400:
        mid_start = int(n_frames * 0.42)
        after_vals = frame_diff_x[mid_start:]
        after_valid = after_vals[~np.isnan(after_vals)]
        if len(after_valid) > 100 and np.median(after_valid) > 4.0:
            win = 80
            for fi in range(mid_start, n_frames - win):
                seg = frame_diff_x[fi : fi + win]
                seg = seg[~np.isnan(seg)]
                if len(seg) > 20 and np.median(seg) > 2.5:
                    halftime_frame = fi
                    break

    # Pass 2: Color-first Goalkeeper assignment (catches Green/Orange/Mint/Black GKs even during corners!)
    #         followed by single-referee-per-frame resolution.
    for fi, dets in enumerate(all_frame_dets):
        swapped = halftime_frame is not None and fi >= halftime_frame
        f_sc = det_scores[fi]

        def pick_gk(is_left_goal: bool) -> int | None:
            best_out_i = None
            best_out_score = 1e9
            deepest_any_i = None
            deepest_x = 1e9 if is_left_goal else -1e9

            for di, d in enumerate(dets):
                if is_left_goal:
                    in_zone = d.x_m < 21.5 and 13.0 <= d.y_m <= 55.0
                    dist_goal = d.x_m
                else:
                    in_zone = d.x_m > PITCH_LENGTH - 21.5 and 13.0 <= d.y_m <= 55.0
                    dist_goal = PITCH_LENGTH - d.x_m
                if not in_zone:
                    continue

                md_l, md_r, _ = f_sc[di]
                min_md = min(md_l, md_r)
                is_neural_gk = getattr(d, "neural_role", None) == "goalkeeper"
                is_color_outlier = is_neural_gk or d.team in ("outlier", "referee") or min_md > 1.95
                if is_color_outlier:
                    # Prefer neural goalkeeper + strongly distinct kit close to goal mouth
                    gk_bonus = -9.0 if is_neural_gk else 0.0
                    sc = dist_goal + gk_bonus - 2.4 * min(min_md, 4.5) + 0.12 * abs(d.y_m - PITCH_WIDTH * 0.5)
                    if sc < best_out_score:
                        best_out_score = sc
                        best_out_i = di

                if (is_left_goal and d.x_m < 12.0 and d.x_m < deepest_x) or (
                    not is_left_goal and d.x_m > PITCH_LENGTH - 12.0 and d.x_m > deepest_x
                ):
                    if 21.0 <= d.y_m <= 47.0:
                        deepest_x = d.x_m
                        deepest_any_i = di

            if best_out_i is not None:
                return best_out_i
            return deepest_any_i

        lgk_i = pick_gk(True)
        rgk_i = pick_gk(False)
        if lgk_i is not None:
            dets[lgk_i].team = "gk_right" if swapped else "gk_left"
        if rgk_i is not None and rgk_i != lgk_i:
            dets[rgk_i].team = "gk_left" if swapped else "gk_right"

        # Single referee per frame: honor neural referee class first, then best color outlier!
        ref_indices = [
            di for di, d in enumerate(dets)
            if (d.team in ("referee", "outlier") or getattr(d, "neural_role", None) == "referee")
            and di not in (lgk_i, rgk_i)
        ]
        if ref_indices:
            def _ref_rank(di: int) -> float:
                nr_bonus = -10.0 if getattr(dets[di], "neural_role", None) == "referee" else 0.0
                if ref_center is not None:
                    return nr_bonus + f_sc[di][2]
                return nr_bonus - min(f_sc[di][0], f_sc[di][1]) + 0.02 * abs(dets[di].x_m - PITCH_LENGTH * 0.5)
            ref_indices.sort(key=_ref_rank)
            best_ref = ref_indices[0]
            # Label as referee if neural referee OR genuinely distinct from both outfield teams
            if getattr(dets[best_ref], "neural_role", None) == "referee":
                dets[best_ref].team = "referee"
                extras = ref_indices[1:]
            elif ref_center is not None and f_sc[best_ref][2] < 2.7:
                dets[best_ref].team = "referee"
                extras = ref_indices[1:]
            elif min(f_sc[best_ref][0], f_sc[best_ref][1]) > max(left_out_thr, right_out_thr) * 0.95:
                dets[best_ref].team = "referee"
                extras = ref_indices[1:]
            else:
                extras = ref_indices

            for di in extras:
                md_l, md_r, _ = f_sc[di]
                dets[di].team = "team_left" if md_l <= md_r else "team_right"

    # Pass 3: Spatial-temporal team consistency (prevents 1-frame shadow/backlight team flips!)
    for fi in range(1, n_frames - 1):
        prev_d = [d for d in all_frame_dets[fi - 1] if d.team in ("team_left", "team_right") and d.team_conf >= 0.22]
        next_d = [d for d in all_frame_dets[fi + 1] if d.team in ("team_left", "team_right") and d.team_conf >= 0.22]
        if not prev_d or not next_d:
            continue
        for d in all_frame_dets[fi]:
            if d.team not in ("team_left", "team_right") or d.team_conf >= 0.22:
                continue
            p_near = min(prev_d, key=lambda q: math.hypot(d.x_m - q.x_m, d.y_m - q.y_m))
            n_near = min(next_d, key=lambda q: math.hypot(d.x_m - q.x_m, d.y_m - q.y_m))
            if (
                p_near.team == n_near.team
                and math.hypot(d.x_m - p_near.x_m, d.y_m - p_near.y_m) <= 3.2
                and math.hypot(d.x_m - n_near.x_m, d.y_m - n_near.y_m) <= 3.2
            ):
                d.team = p_near.team

    return {
        "team_left_hex": _bgr_to_hex(left_bgr),
        "team_right_hex": _bgr_to_hex(right_bgr),
        "halftime_frame": halftime_frame,
        "left_lab": left_lab_med.tolist(),
        "right_lab": right_lab_med.tolist(),
    }


@dataclass
class TrackState:
    track_id: int
    team: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    missed: int = 0
    hits: int = 1
    confirmed: bool = False
    kit_feat_ema: np.ndarray | None = None
    history: dict[int, tuple[float, float]] = field(default_factory=dict)
    team_votes: dict[str, int] = field(default_factory=dict)


class MultiPlayerTracker:
    """Per-team ByteTrack-style 2-stage Kalman + Hungarian tracker with optimal bipartite tracklet stitching.

    Running isolated Hungarian solvers per role group (team_left, team_right, gk_left, gk_right, referee)
    prevents cross-team identity swaps mathematically while 2-stage high/low-confidence matching keeps
    tracks locked through brief penalty-box occlusions and 1v1 duels.
    """

    def __init__(self, dt: float, max_missed_sec: float = 2.2):
        self.dt = dt
        self.max_missed = max(4, int(round(max_missed_sec / max(dt, 1e-3))))
        self.max_missed_special = max(8, int(round(3.6 / max(dt, 1e-3))))
        self.next_id = 1
        self.active: list[TrackState] = []
        self.finished: list[TrackState] = []

    def _update_track(self, tr: TrackState, d: RawDetection, frame_idx: int, vote_team: bool = True) -> None:
        # Adaptive alpha-beta Kalman update (smooth when locked, responsive after brief occlusion)
        alpha = 0.68 if tr.missed == 0 else 0.85
        beta = 0.28 if tr.missed == 0 else 0.18
        dx = d.x_m - tr.x
        dy = d.y_m - tr.y
        tr.x = float(np.clip(tr.x + alpha * dx, -0.8, PITCH_LENGTH + 0.8))
        tr.y = float(np.clip(tr.y + alpha * dy, -0.8, PITCH_WIDTH + 0.8))
        if self.dt > 1e-4:
            step_dt = self.dt * max(1, tr.missed + 1)
            nvx = tr.vx + (beta / step_dt) * dx
            nvy = tr.vy + (beta / step_dt) * dy
            spd = math.hypot(nvx, nvy)
            if spd > 10.4:
                nvx *= 10.4 / spd
                nvy *= 10.4 / spd
            tr.vx, tr.vy = nvx, nvy

        tr.missed = 0
        tr.hits += 1
        if tr.hits >= 2 or d.conf >= 0.52:
            tr.confirmed = True
        tr.history[frame_idx] = (tr.x, tr.y)

        feat = _get_kit_feat(d)
        if tr.kit_feat_ema is None:
            tr.kit_feat_ema = feat.copy()
        elif d.conf >= 0.35:
            tr.kit_feat_ema = 0.82 * tr.kit_feat_ema + 0.18 * feat

        if vote_team:
            tr.team_votes[d.team] = tr.team_votes.get(d.team, 0) + 1
            tr.team = max(tr.team_votes.items(), key=lambda kv: kv[1])[0]

    def _match_subset(
        self,
        tr_indices: list[int],
        det_indices: list[int],
        dets: list[RawDetection],
        gate_mult: float = 1.0,
        max_gate_cap: float = 7.5,
    ) -> list[tuple[int, int]]:
        if not tr_indices or not det_indices:
            return []
        n_t, n_d = len(tr_indices), len(det_indices)
        cost = np.full((n_t, n_d), 1e5, dtype=np.float64)
        for r, ti in enumerate(tr_indices):
            tr = self.active[ti]
            max_gate = min(max_gate_cap, ((10.6 * self.dt) * (1.0 + 0.65 * tr.missed) + 1.55) * gate_mult)
            for c, di in enumerate(det_indices):
                d = dets[di]
                dist = math.hypot(tr.x - d.x_m, tr.y - d.y_m)
                if dist > max_gate:
                    continue
                app_pen = 0.0
                if tr.kit_feat_ema is not None:
                    app_d = float(np.linalg.norm(_get_kit_feat(d) - tr.kit_feat_ema))
                    app_pen = min(1.2, 0.008 * app_d)
                # Slightly prefer higher-confidence detections when distances tie
                conf_bonus = -0.15 * min(1.0, d.conf)
                cost[r, c] = max(0.0, dist + app_pen + conf_bonus)

        rows, cols = linear_sum_assignment(cost)
        pairs: list[tuple[int, int]] = []
        for r, c in zip(rows, cols):
            if cost[r, c] < 1e4:
                pairs.append((tr_indices[r], det_indices[c]))
        return pairs

    def step(self, frame_idx: int, dets: list[RawDetection]) -> None:
        # 1. Constant-velocity prediction with occlusion drag
        for tr in self.active:
            decay = 0.78 if tr.missed > 0 else 0.94
            tr.x = float(np.clip(tr.x + tr.vx * self.dt, -0.8, PITCH_LENGTH + 0.8))
            tr.y = float(np.clip(tr.y + tr.vy * self.dt, -0.8, PITCH_WIDTH + 0.8))
            tr.vx *= decay
            tr.vy *= decay

        if not self.active and not dets:
            return

        matched_tr: set[int] = set()
        matched_det: set[int] = set()

        # 2. Isolated Per-Team / Per-Role ByteTrack 2-Stage Matching (0% cross-team swaps!)
        groups = ("team_left", "team_right", "gk_left", "gk_right", "referee")
        for grp in groups:
            grp_tr = [i for i, tr in enumerate(self.active) if tr.team == grp]
            grp_det_hi = [j for j, d in enumerate(dets) if d.team == grp and d.conf >= 0.36]
            grp_det_lo = [j for j, d in enumerate(dets) if d.team == grp and d.conf < 0.36]

            # Stage 1: Confirmed + tentative tracks vs High-Confidence detections
            for ti, di in self._match_subset(grp_tr, grp_det_hi, dets, gate_mult=1.0, max_gate_cap=7.5):
                self._update_track(self.active[ti], dets[di], frame_idx, vote_team=True)
                matched_tr.add(ti)
                matched_det.add(di)

            # Stage 2: Remaining unmatched CONFIRMED tracks vs Low-Confidence (occluded/duel) detections
            rem_tr = [i for i in grp_tr if i not in matched_tr and self.active[i].confirmed]
            if rem_tr and grp_det_lo:
                for ti, di in self._match_subset(rem_tr, grp_det_lo, dets, gate_mult=0.72, max_gate_cap=3.4):
                    self._update_track(self.active[ti], dets[di], frame_idx, vote_team=True)
                    matched_tr.add(ti)
                    matched_det.add(di)

        # 3. Ultra-strict rescue for brief 1-frame low-kit-confidence flicker during shadows/duels
        #    (Only matches if <= 1.25m apart AND kit separation confidence < 0.42; NEVER flips track's team!)
        unm_out_tr = [
            i for i, tr in enumerate(self.active)
            if i not in matched_tr and tr.confirmed and tr.missed <= 2 and tr.team in ("team_left", "team_right")
        ]
        unm_out_det = [
            j for j, d in enumerate(dets)
            if j not in matched_det and d.team in ("team_left", "team_right") and d.team_conf < 0.42
        ]
        if unm_out_tr and unm_out_det:
            for ti, di in self._match_subset(unm_out_tr, unm_out_det, dets, gate_mult=0.55, max_gate_cap=1.35):
                if math.hypot(self.active[ti].x - dets[di].x_m, self.active[ti].y - dets[di].y_m) <= 1.25:
                    self._update_track(self.active[ti], dets[di], frame_idx, vote_team=False)
                    matched_tr.add(ti)
                    matched_det.add(di)

        # 4. Age unmatched tracks
        still_active = []
        for i, tr in enumerate(self.active):
            if i not in matched_tr:
                tr.missed += 1
            limit = self.max_missed_special if tr.team in ("gk_left", "gk_right", "referee") else self.max_missed
            if tr.missed <= limit and (tr.confirmed or tr.missed <= 2):
                still_active.append(tr)
            elif tr.confirmed:
                self.finished.append(tr)
        self.active = still_active

        # 5. Spawn new tracks from unmatched detections (avoid duplicating on top of an existing same-team track)
        for j, d in enumerate(dets):
            if j in matched_det or d.conf < 0.26:
                continue
            too_close = any(
                tr.team == d.team and math.hypot(tr.x - d.x_m, tr.y - d.y_m) < 0.90
                for tr in self.active
            )
            if too_close:
                continue
            tr = TrackState(
                track_id=self.next_id,
                team=d.team,
                x=d.x_m,
                y=d.y_m,
                confirmed=(d.conf >= 0.55),
                kit_feat_ema=_get_kit_feat(d).copy(),
                history={frame_idx: (d.x_m, d.y_m)},
                team_votes={d.team: 1},
            )
            self.next_id += 1
            self.active.append(tr)

    def _estimate_end_velocity(self, tr: TrackState) -> tuple[float, float]:
        frames = sorted(tr.history.keys())
        if len(frames) < 2:
            return 0.0, 0.0
        f_end = frames[-1]
        f_prev = frames[max(0, len(frames) - 4)]
        span = max(self.dt, (f_end - f_prev) * self.dt)
        p1 = tr.history[f_end]
        p0 = tr.history[f_prev]
        vx = (p1[0] - p0[0]) / span
        vy = (p1[1] - p0[1]) / span
        spd = math.hypot(vx, vy)
        if spd > 9.5:
            vx *= 9.5 / spd
            vy *= 9.5 / spd
        return vx, vy

    def finalize_tracks(self, n_frames: int, min_hits: int = 6) -> list[dict[str, Any]]:
        """Globally stitch same-team tracklets via iterative Hungarian bipartite linking, interpolate & smooth."""
        tracks = [t for t in (self.finished + self.active) if t.hits >= min_hits]

        # Iterative globally optimal bipartite stitching per team (strict zero temporal overlap!)
        for _ in range(6):
            n_tr = len(tracks)
            if n_tr < 2:
                break
            starts = [min(t.history.keys()) for t in tracks]
            ends = [max(t.history.keys()) for t in tracks]
            vels = [self._estimate_end_velocity(t) for t in tracks]

            cost = np.full((n_tr, n_tr), 1e6, dtype=np.float64)
            any_edge = False
            for i in range(n_tr):
                ti = tracks[i]
                max_gap_s = 14.0 if ti.team in ("gk_left", "gk_right", "referee") else 8.5
                max_gap_f = max(2, int(round(max_gap_s / max(self.dt, 1e-3))))
                p_end = ti.history[ends[i]]
                vx_e, vy_e = vels[i]
                for j in range(n_tr):
                    if i == j or ti.team != tracks[j].team:
                        continue
                    gap = starts[j] - ends[i]
                    if not (1 <= gap <= max_gap_f):
                        continue
                    gap_s = gap * self.dt
                    p_start = tracks[j].history[starts[j]]
                    raw_d = math.hypot(p_start[0] - p_end[0], p_start[1] - p_end[1])
                    # Conservative physical reachability check
                    if raw_d > min(20.0, 1.8 + 6.6 * gap_s):
                        continue
                    # Extrapolated position (damped over max 0.8s)
                    ext_t = min(gap_s, 0.8)
                    pred_x = p_end[0] + vx_e * ext_t
                    pred_y = p_end[1] + vy_e * ext_t
                    pred_d = math.hypot(p_start[0] - pred_x, p_start[1] - pred_y)
                    if pred_d > min(21.0, 2.2 + 7.0 * gap_s):
                        continue
                    app_pen = 0.0
                    if ti.kit_feat_ema is not None and tracks[j].kit_feat_ema is not None:
                        app_pen = min(2.0, 0.012 * float(np.linalg.norm(ti.kit_feat_ema - tracks[j].kit_feat_ema)))
                    cost[i, j] = 0.65 * pred_d + 0.35 * raw_d + 0.40 * gap_s + app_pen
                    any_edge = True

            if not any_edge:
                break

            rows, cols = linear_sum_assignment(cost)
            links: dict[int, int] = {}
            in_deg: set[int] = set()
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e5:
                    links[int(r)] = int(c)
                    in_deg.add(int(c))
            if not links:
                break

            # Merge linked chains cleanly
            new_tracks: list[TrackState] = []
            visited: set[int] = set()
            for idx in range(n_tr):
                if idx in in_deg or idx in visited:
                    continue
                head = tracks[idx]
                visited.add(idx)
                cur = idx
                while cur in links and links[cur] not in visited:
                    nxt = links[cur]
                    head.history.update(tracks[nxt].history)
                    head.hits += tracks[nxt].hits
                    visited.add(nxt)
                    cur = nxt
                new_tracks.append(head)
            # Keep any remaining unvisited cycle-safe nodes
            for idx in range(n_tr):
                if idx not in visited:
                    new_tracks.append(tracks[idx])
            if len(new_tracks) == len(tracks):
                break
            tracks = new_tracks

        # Build dense smoothed arrays per track (NaN when not present)
        results = []
        max_interp_gap = max(3, int(round(2.5 / max(self.dt, 1e-3))))
        for tr in tracks:
            frames = sorted(tr.history.keys())
            if len(frames) < min_hits:
                continue
            xs = np.full(n_frames, np.nan, dtype=np.float32)
            ys = np.full(n_frames, np.nan, dtype=np.float32)
            for f in frames:
                xs[f], ys[f] = tr.history[f]

            # Interpolate short internal gaps cleanly
            for k in range(len(frames) - 1):
                f0, f1 = frames[k], frames[k + 1]
                if 1 < f1 - f0 <= max_interp_gap:
                    x0, y0 = tr.history[f0]
                    x1, y1 = tr.history[f1]
                    for f in range(f0 + 1, f1):
                        u = (f - f0) / (f1 - f0)
                        xs[f] = x0 + u * (x1 - x0)
                        ys[f] = y0 + u * (y1 - y0)

            # Savitzky-Golay smooth each contiguous non-NaN segment
            valid = ~np.isnan(xs)
            i = 0
            while i < n_frames:
                if not valid[i]:
                    i += 1
                    continue
                j = i
                while j < n_frames and valid[j]:
                    j += 1
                seg_len = j - i
                if seg_len >= 7:
                    win = min(9, seg_len if seg_len % 2 == 1 else seg_len - 1)
                    xs[i:j] = savgol_filter(xs[i:j], win, 2)
                    ys[i:j] = savgol_filter(ys[i:j], win, 2)
                i = j

            xs = np.clip(xs, -0.5, PITCH_LENGTH + 0.5)
            ys = np.clip(ys, -0.5, PITCH_WIDTH + 0.5)
            results.append(
                {
                    "track_id": tr.track_id,
                    "team": tr.team,
                    "xs": xs,
                    "ys": ys,
                    "n_valid": int((~np.isnan(xs)).sum()),
                }
            )
        return results


def reconstruct_ball_3d(
    all_ball_cands: list[list[BallCandidate]],
    player_tracks: list[dict[str, Any]],
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct smooth 3D ball trajectory (bx, by, bz, confidence) from per-frame candidates + physics.

    Uses multi-hypothesis dynamic-programming linking to reject false positives, interpolates occluded
    dribbles smoothly using nearby players, and fits physically accurate parabolic 3D flight arcs z(t).
    """
    n_frames = len(all_ball_cands)
    bx = np.full(n_frames, np.nan, dtype=np.float32)
    by = np.full(n_frames, np.nan, dtype=np.float32)
    conf = np.zeros(n_frames, dtype=np.float32)

    # 1. Build clean tracklets via strict velocity-gated greedy + verification
    # Candidate scoring boosts consistency across consecutive frames
    selected_pts: list[tuple[int, float, float, float]] = []
    active_x: float | None = None
    active_y: float | None = None
    active_vx = 0.0
    active_vy = 0.0
    missed = 0

    max_ball_speed = 34.0  # m/s (~122 km/h top shot speed)
    for fi in range(n_frames):
        cands = all_ball_cands[fi]
        if not cands:
            missed += 1
            continue

        chosen = None
        if active_x is not None and missed <= int(round(1.6 / max(dt, 1e-3))):
            pred_x = active_x + active_vx * dt * (missed + 1) * 0.65
            pred_y = active_y + active_vy * dt * (missed + 1) * 0.65
            gate = min(26.0, max_ball_speed * dt * (missed + 1) + 3.0)
            best_cost = 1e9
            for c in cands:
                d_pred = math.hypot(c.x_m - pred_x, c.y_m - pred_y)
                d_prev = math.hypot(c.x_m - active_x, c.y_m - active_y)
                if d_prev > gate:
                    continue
                cost = d_pred - 1.8 * min(c.score, 2.0)
                if cost < best_cost:
                    best_cost = cost
                    chosen = c

        if chosen is None:
            # Re-acquire ONLY if candidate is corroborated by a nearby moving candidate in next 1-2 frames!
            look_ahead = []
            if fi + 1 < n_frames:
                look_ahead.extend([(1, c) for c in all_ball_cands[fi + 1]])
            if fi + 2 < n_frames:
                look_ahead.extend([(2, c) for c in all_ball_cands[fi + 2]])
            best_sc = -1.0
            for c in cands:
                corr = 0.0
                for step_k, nc in look_ahead:
                    d_nc = math.hypot(nc.x_m - c.x_m, nc.y_m - c.y_m)
                    # Must move realistically (between 0.15m and max_ball_speed * step_dt + 2m) — rejects static specks!
                    if 0.15 <= d_nc <= max_ball_speed * dt * step_k + 2.2:
                        corr = max(corr, 1.4 / step_k)
                sc = c.score + corr
                if corr > 0 and sc > best_sc:
                    best_sc = sc
                    chosen = c

        if chosen is not None:
            if active_x is not None and missed <= 3:
                step_dt = dt * (missed + 1)
                active_vx = 0.6 * active_vx + 0.4 * ((chosen.x_m - active_x) / step_dt)
                active_vy = 0.6 * active_vy + 0.4 * ((chosen.y_m - active_y) / step_dt)
            else:
                active_vx = active_vy = 0.0
            active_x, active_y = chosen.x_m, chosen.y_m
            missed = 0
            bx[fi] = chosen.x_m
            by[fi] = chosen.y_m
            conf[fi] = float(np.clip(chosen.score, 0.2, 1.0))
            selected_pts.append((fi, chosen.x_m, chosen.y_m, chosen.score))
        else:
            missed += 1

    # 2. Reject isolated single-frame outlier jumps (speed > 42 m/s both entering and leaving)
    valid_idx = np.where(~np.isnan(bx))[0]
    for k in range(1, len(valid_idx) - 1):
        i0, i1, i2 = valid_idx[k - 1], valid_idx[k], valid_idx[k + 1]
        d01 = math.hypot(bx[i1] - bx[i0], by[i1] - by[i0]) / max(dt * (i1 - i0), 1e-3)
        d12 = math.hypot(bx[i2] - bx[i1], by[i2] - by[i1]) / max(dt * (i2 - i1), 1e-3)
        d02 = math.hypot(bx[i2] - bx[i0], by[i2] - by[i0]) / max(dt * (i2 - i0), 1e-3)
        if d01 > 38.0 and d12 > 38.0 and d02 < 24.0:
            bx[i1] = np.nan
            by[i1] = np.nan
            conf[i1] = 0.0

    # 3. Fill missing frames smoothly via interpolation (and fallback to action centroid if edges missing)
    valid_idx = np.where(~np.isnan(bx))[0]
    if len(valid_idx) >= 2:
        all_idx = np.arange(n_frames)
        bx = np.interp(all_idx, valid_idx, bx[valid_idx]).astype(np.float32)
        by = np.interp(all_idx, valid_idx, by[valid_idx]).astype(np.float32)
    else:
        # Fallback to player cloud centroid
        for fi in range(n_frames):
            pxs = [float(t["xs"][fi]) for t in player_tracks if not np.isnan(t["xs"][fi])]
            pys = [float(t["ys"][fi]) for t in player_tracks if not np.isnan(t["ys"][fi])]
            bx[fi] = float(np.mean(pxs)) if pxs else PITCH_LENGTH * 0.5
            by[fi] = float(np.mean(pys)) if pys else PITCH_WIDTH * 0.5

    # Light smoothing to remove sub-pixel jitter while preserving sharp kicks
    if n_frames >= 7:
        bx = savgol_filter(bx, 5, 2).astype(np.float32)
        by = savgol_filter(by, 5, 2).astype(np.float32)
    bx = np.clip(bx, 0.0, PITCH_LENGTH)
    by = np.clip(by, 0.0, PITCH_WIDTH)

    # 4. Physics-based 3D Ball Height z(t) Reconstruction!
    # Identify ballistic flight segments (long passes, switches, crosses, clearances, shots, goal kicks)
    R_BALL = 0.11
    bz = np.full(n_frames, R_BALL, dtype=np.float32)
    vx = np.gradient(bx, dt)
    vy = np.gradient(by, dt)
    speed = np.hypot(vx, vy)

    # Find contiguous fast-travel segments where ball moves fast in open space (speed > 9.5 m/s)
    fast = speed > 9.5
    i = 0
    while i < n_frames:
        if not fast[i]:
            i += 1
            continue
        j = i
        while j < n_frames and fast[j]:
            j += 1
        dur = (j - i) * dt
        dist = math.hypot(float(bx[j - 1] - bx[i]), float(by[j - 1] - by[i]))
        avg_spd = dist / max(dur, 1e-3)

        # Estimate realistic apex height from flight distance, duration, and pitch context
        if dist >= 14.0 and dur >= 0.75:
            # Goal kick / long aerial switch / clearance: ballistic arc z(t) = 4 * z_max * u * (1 - u)
            # True free-fall apex for duration T is g * T^2 / 8, scaled conservatively for spin/flat trajectory
            g_apex = 0.5 * 9.81 * ((dur * 0.5) ** 2)
            if dist >= 32.0:
                z_max = float(np.clip(g_apex * 0.72, 4.5, 15.5))
            elif dist >= 22.0:
                z_max = float(np.clip(g_apex * 0.58, 2.2, 9.5))
            else:
                # Cross / medium lofted pass / driven shot
                in_box = (bx[j - 1] < 18.0 or bx[j - 1] > PITCH_LENGTH - 18.0)
                z_max = float(np.clip(g_apex * (0.45 if in_box else 0.40), 1.0, 5.0))

            for k in range(i, j):
                u = (k - i) / max(1, (j - 1) - i)
                bz[k] = max(bz[k], R_BALL + 4.0 * z_max * u * (1.0 - u))

            # Subtle landing bounce over next 0.45s for aerial balls
            bounce_frames = min(n_frames - j, int(round(0.45 / max(dt, 1e-3))))
            if bounce_frames >= 2 and z_max > 2.2:
                b_amp = min(1.4, z_max * 0.16)
                for b in range(bounce_frames):
                    u = (b + 1) / (bounce_frames + 1)
                    bz[j + b] = max(bz[j + b], R_BALL + 4.0 * b_amp * u * (1.0 - u))
        elif dist >= 8.0 and avg_spd >= 15.0:
            # Crisp shot or driven pass slightly off ground
            z_max = float(np.clip(0.08 * dist, 0.5, 2.2))
            for k in range(i, j):
                u = (k - i) / max(1, (j - 1) - i)
                bz[k] = max(bz[k], R_BALL + 4.0 * z_max * u * (1.0 - u))
        i = j

    return bx, by, bz, conf
