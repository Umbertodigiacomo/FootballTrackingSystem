"""Automatic zero-API camera calibration, panoramic pitch mosaic, and per-frame homography tracking."""

from __future__ import annotations

import math
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.signal import savgol_filter

from .pitch_model import (
    PITCH_LENGTH,
    PITCH_WIDTH,
    render_pitch_line_mask_in_frame,
    render_pitch_line_template,
    resize_frame_to_work,
    sample_pitch_template_points,
)

# Local 100%-offline 32-keypoint FIFA football pitch detector (Roboflow SoccerPitchConfiguration order)
PITCH_KEYPOINT_WEIGHTS = Path(__file__).resolve().parent / "models" / "pitch_keypoints_yolo.pt"

# Exact FIFA 105.0 x 68.0 m coordinates for all 32 keypoints (empirically verified 0..31):
#   0..5  : Left goal line (x=0.0) top->bottom
#   6..7  : Left 6-yard box inner corners (x=5.5)
#   8     : Left penalty spot (11.0, 34.0)
#   9..12 : Left 18-yard box line (x=16.5): top corner, arc top, arc bottom, bottom corner
#  13..16 : Halfway line (x=52.5): top touchline, circle top, circle bottom, bottom touchline
#  17..20 : Right 18-yard box line (x=88.5): top corner, arc top, arc bottom, bottom corner
#  21     : Right penalty spot (94.0, 34.0)
#  22..23 : Right 6-yard box inner corners (x=99.5)
#  24..29 : Right goal line (x=105.0) top->bottom
#  30..31 : Center circle left (43.35, 34.0) and right (61.65, 34.0)
_ARC_DY = math.sqrt(9.15 * 9.15 - 5.5 * 5.5)  # 7.312489... m
_FIFA_32_KPTS_M = np.array(
    [
        [0.0, 0.0],                                      # 0
        [0.0, 34.0 - 20.16],                             # 1  (13.84)
        [0.0, 34.0 - 9.16],                              # 2  (24.84)
        [0.0, 34.0 + 9.16],                              # 3  (43.16)
        [0.0, 34.0 + 20.16],                             # 4  (54.16)
        [0.0, 68.0],                                     # 5
        [5.5, 34.0 - 9.16],                              # 6
        [5.5, 34.0 + 9.16],                              # 7
        [11.0, 34.0],                                    # 8
        [16.5, 34.0 - 20.16],                            # 9
        [16.5, 34.0 - _ARC_DY],                          # 10 (26.69)
        [16.5, 34.0 + _ARC_DY],                          # 11 (41.31)
        [16.5, 34.0 + 20.16],                            # 12
        [52.5, 0.0],                                     # 13
        [52.5, 34.0 - 9.15],                             # 14 (24.85)
        [52.5, 34.0 + 9.15],                             # 15 (43.15)
        [52.5, 68.0],                                    # 16
        [PITCH_LENGTH - 16.5, 34.0 - 20.16],             # 17 (88.5, 13.84)
        [PITCH_LENGTH - 16.5, 34.0 - _ARC_DY],           # 18 (88.5, 26.69)
        [PITCH_LENGTH - 16.5, 34.0 + _ARC_DY],           # 19 (88.5, 41.31)
        [PITCH_LENGTH - 16.5, 34.0 + 20.16],             # 20 (88.5, 54.16)
        [PITCH_LENGTH - 11.0, 34.0],                     # 21 (94.0, 34.0)
        [PITCH_LENGTH - 5.5, 34.0 - 9.16],               # 22 (99.5, 24.84)
        [PITCH_LENGTH - 5.5, 34.0 + 9.16],               # 23 (99.5, 43.16)
        [PITCH_LENGTH, 0.0],                             # 24
        [PITCH_LENGTH, 34.0 - 20.16],                    # 25
        [PITCH_LENGTH, 34.0 - 9.16],                     # 26
        [PITCH_LENGTH, 34.0 + 9.16],                     # 27
        [PITCH_LENGTH, 34.0 + 20.16],                    # 28
        [PITCH_LENGTH, 68.0],                            # 29
        [52.5 - 9.15, 34.0],                             # 30 (43.35, 34.0)
        [52.5 + 9.15, 34.0],                             # 31 (61.65, 34.0)
    ],
    dtype=np.float64,
)

_NEURAL_PITCH_LOCK = threading.Lock()
_NEURAL_PITCH_SINGLETON: "NeuralPitchKeypointLocalizer | None" = None


def orient_homography_positive_on_pitch(H_i2p: np.ndarray, frame_shape: tuple[int, int]) -> np.ndarray:
    """Canonical projective sign normalization: guarantees w = (H @ [u,v,1])_2 > 0 on the visible pitch!

    Never divide blindly by H[2,2]: when the camera horizon passes between (0,0) and the grass,
    H[2,2] has the OPPOSITE sign of the pitch, flipping z<0 for every FIFA pitch point in H^-1!
    Normalizing by w at lower-center pitch (0.5*w, 0.68*h) guarantees w == +1.0 on the pitch.
    """
    h, w = frame_shape[:2]
    H = np.asarray(H_i2p, dtype=np.float64)
    w_ctr = float(H[2, 0] * (w * 0.5) + H[2, 1] * (h * 0.68) + H[2, 2])
    if abs(w_ctr) > 1e-9:
        return H / w_ctr
    if abs(H[2, 2]) > 1e-9:
        return H / abs(H[2, 2])
    return H


class NeuralPitchKeypointLocalizer:
    """100%-offline 32-keypoint FIFA pitch homography estimator (zero drift on camera pans/zooms!)."""

    def __init__(self, weights_path: Path = PITCH_KEYPOINT_WEIGHTS):
        import torch
        from ultralytics import YOLO

        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.use_half = self.device == "cuda"
        self.weights_path = Path(weights_path)
        self.model = YOLO(str(self.weights_path))
        self._lock = threading.Lock()
        # Warmup once on tiny dummy image
        pred_kw = {"half": True} if self.use_half else {}
        self.model.predict(np.zeros((360, 640, 3), dtype=np.uint8), imgsz=640, device=self.device, verbose=False, **pred_kw)

    def predict_homography(
        self,
        bgr: np.ndarray,
        conf_thr: float = 0.42,
    ) -> tuple[np.ndarray | None, int, float]:
        """Predict H_img_to_pitch directly from visible 32 FIFA pitch keypoints on `bgr`.

        Returns:
            (H_img_to_pitch or None, n_inliers, mean_reproj_err_px)
        """
        h, w = bgr.shape[:2]
        pred_kw = {"half": True} if self.use_half else {}
        with self._lock:
            res = self.model.predict(bgr, imgsz=640, conf=0.20, device=self.device, verbose=False, **pred_kw)[0]
        if res.keypoints is None or res.keypoints.xy is None or len(res.keypoints.xy) == 0:
            return None, 0, 999.0

        xy = res.keypoints.xy[0].cpu().numpy().astype(np.float64)
        if xy.shape[0] != 32:
            return None, 0, 999.0
        cf = (
            res.keypoints.conf[0].cpu().numpy().astype(np.float64)
            if res.keypoints.conf is not None
            else np.ones(32, dtype=np.float64)
        )

        # Exclude low-confidence AND border-clamped off-screen keypoints (e.g. y==H!)
        margin = max(4.0, 0.006 * min(w, h))
        in_bounds = (
            np.isfinite(xy[:, 0])
            & np.isfinite(xy[:, 1])
            & (xy[:, 0] >= margin)
            & (xy[:, 0] <= w - margin)
            & (xy[:, 1] >= margin)
            & (xy[:, 1] <= h - margin)
        )
        idxs = np.where((cf >= conf_thr) & in_bounds)[0]
        if len(idxs) < 5:
            # Retry with slightly lower threshold for steep corner-kick / zoomed angles
            idxs = np.where((cf >= max(0.26, conf_thr - 0.14)) & in_bounds)[0]
        if len(idxs) < 4:
            return None, 0, 999.0

        img_pts = xy[idxs]
        pitch_pts = _FIFA_32_KPTS_M[idxs]
        # Require non-collinear 2D spread in BOTH image and FIFA pitch coordinates
        if (
            float(np.std(img_pts[:, 0])) < 0.035 * w
            or float(np.std(img_pts[:, 1])) < 0.025 * h
            or float(np.std(pitch_pts[:, 0])) < 3.5
            or float(np.std(pitch_pts[:, 1])) < 3.5
        ):
            return None, 0, 999.0

        # Compute H_pitch_to_img with pixel-space RANSAC threshold (perspective-invariant!)
        px_thr = max(4.5, 0.009 * w)
        H_p2i, mask = cv2.findHomography(pitch_pts, img_pts, cv2.RANSAC, ransacReprojThreshold=px_thr)
        if H_p2i is None or mask is None:
            return None, 0, 999.0
        inl_mask = mask.ravel().astype(bool)
        n_inl = int(inl_mask.sum())
        if n_inl < 4:
            return None, 0, 999.0

        p_inl = pitch_pts[inl_mask]
        i_inl = img_pts[inl_mask]
        if float(np.std(p_inl[:, 0])) < 3.0 or float(np.std(p_inl[:, 1])) < 3.0:
            return None, 0, 999.0

        # Exact least-squares refit on all RANSAC inliers for maximum smoothness
        if n_inl >= 5:
            H_refit, _ = cv2.findHomography(p_inl, i_inl, method=0)
            if H_refit is not None:
                H_p2i = H_refit

        # Verify mean pixel reprojection error on inliers
        p_h = np.hstack([p_inl, np.ones((n_inl, 1), dtype=np.float64)])
        proj = (H_p2i @ p_h.T).T
        if np.any(np.abs(proj[:, 2]) < 1e-6):
            return None, 0, 999.0
        pred_px = proj[:, :2] / proj[:, 2:3]
        reproj_err = float(np.linalg.norm(pred_px - i_inl, axis=1).mean())
        if reproj_err > max(12.0, 0.018 * w):
            return None, 0, reproj_err

        try:
            H_i2p = np.linalg.inv(H_p2i)
        except np.linalg.LinAlgError:
            return None, 0, reproj_err
        H_i2p = orient_homography_positive_on_pitch(H_i2p, bgr.shape)
        if not np.isfinite(H_i2p).all():
            return None, 0, reproj_err
        return H_i2p, n_inl, reproj_err


def get_neural_pitch_localizer() -> NeuralPitchKeypointLocalizer | None:
    """Return shared 32-keypoint neural pitch localizer when local weights exist."""
    global _NEURAL_PITCH_SINGLETON
    if not PITCH_KEYPOINT_WEIGHTS.exists():
        return None
    if _NEURAL_PITCH_SINGLETON is None:
        with _NEURAL_PITCH_LOCK:
            if _NEURAL_PITCH_SINGLETON is None:
                try:
                    _NEURAL_PITCH_SINGLETON = NeuralPitchKeypointLocalizer(PITCH_KEYPOINT_WEIGHTS)
                except Exception:
                    return None
    return _NEURAL_PITCH_SINGLETON


def _make_hud_exclusion_mask(shape: tuple[int, int]) -> np.ndarray:
    """Return uint8 mask (255=keep, 0=ignore) excluding static TV scoreboards and corner watermarks."""
    h, w = shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    # Top-left broadcast scorebug (e.g. Premier League / UCL scoreboard)
    mask[: int(round(h * 0.21)), : int(round(w * 0.30))] = 0
    # Bottom-right channel watermark (e.g. Premier League lion / broadcaster logo)
    mask[int(round(h * 0.80)) :, int(round(w * 0.81)) :] = 0
    return mask


def segment_grass_mask(bgr: np.ndarray) -> np.ndarray:
    """Segment the main green football pitch area in a BGR frame (returns uint8 0/255)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Broad green turf range covering bright/dark mowed stripes and floodlit stadiums,
    # while excluding ultra-saturated neon-green TV overlay banners (H>70 or S>228 & V>228).
    mask = cv2.inRange(hsv, (24, 28, 35), (70, 228, 228))

    # Clean noise and bridge white lines & player holes inside the pitch
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_large)

    # Keep the largest connected component (the pitch)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return np.zeros(bgr.shape[:2], dtype=np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pitch = (labels == largest).astype(np.uint8) * 255

    # Fill internal holes (players, center logo, shadows) via external contour fill
    contours, _ = cv2.findContours(pitch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pitch
    main_cnt = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(pitch)
    cv2.drawContours(filled, [main_cnt], -1, 255, thickness=-1)
    return filled


def extract_white_line_map(
    bgr: np.ndarray,
    grass_mask: np.ndarray | None = None,
    blur_sigma: float = 1.6,
) -> np.ndarray:
    """Extract crisp white pitch line probability map in [0, 1] invariant to mowed stripes."""
    if grass_mask is None:
        grass_mask = segment_grass_mask(bgr)

    # Erode grass mask slightly away from non-frame borders to exclude bright LED boards & track edges
    padded = cv2.copyMakeBorder(grass_mask, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    eroded = cv2.erode(padded, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))[8:-8, 8:-8]

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0].astype(np.float32)
    S = hsv[:, :, 1].astype(np.float32)

    # Local high-pass on luminance cleanly isolates thin 1-3px white lines while ignoring 40px mowed stripes
    bg_L = cv2.GaussianBlur(L, (11, 11), 3.0)
    excess = np.maximum(0.0, L - bg_L)

    # White pitch lines have distinctly lower saturation than green grass
    low_sat = np.clip((130.0 - S) / 70.0, 0.0, 1.0)
    resp = excess * (0.35 + 0.65 * low_sat)
    valid = eroded > 0
    resp *= valid.astype(np.float32)

    # Robust soft-saturation normalization inside grass: cap p_hi at 28 so bright painted sponsor logos
    # (e.g. EXPO 2020 / TECNO) or sunlit goalposts NEVER squash thin real white pitch lines!
    vals = resp[valid]
    if vals.size > 100:
        p_hi = min(28.0, max(10.0, float(np.percentile(vals, 98.2))))
        p_lo = float(np.percentile(vals, 85.0))
        denom = max(5.0, p_hi - p_lo)
        resp = np.clip((resp - p_lo) / denom, 0.0, 1.0)
    else:
        resp = np.clip(resp / 20.0, 0.0, 1.0)

    if blur_sigma > 0:
        resp = cv2.GaussianBlur(resp, (0, 0), blur_sigma)
        vals2 = resp[valid]
        if vals2.size > 100:
            p99 = float(np.percentile(vals2, 99.0))
            if p99 > 1e-4:
                resp = np.clip(resp / p99, 0.0, 1.0)
    return resp.astype(np.float32)


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corners as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    # Sort by y: top 2 vs bottom 2
    idx_y = np.argsort(pts[:, 1])
    top = pts[idx_y[:2]]
    bot = pts[idx_y[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bot[np.argsort(bot[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float64)


def _intersect_lines(l1: tuple[float, float, float], l2: tuple[float, float, float]) -> np.ndarray:
    """Intersect two lines a*x + b*y + c = 0."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        return np.array([0.0, 0.0], dtype=np.float64)
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float64)


def _fit_robust_line_yx(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """Fit y = m*x + b robustly via cv2.fitLine (L12), returning (m, -1, b)."""
    pts = np.column_stack([xs, ys]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    # Line equation: vy*(x - x0) - vx*(y - y0) = 0
    return (float(vy), float(-vx), float(vx * y0 - vy * x0))


def _initial_pitch_corners_from_mask(grass_mask: np.ndarray, line_map: np.ndarray) -> np.ndarray:
    """Estimate initial 4 outer corners of a full-pitch trapezoid by fitting its 4 boundary edges."""
    h, w = grass_mask.shape[:2]
    ys_g, xs_g = np.where(grass_mask > 0)
    if len(xs_g) < 300:
        return np.array([[w * 0.15, h * 0.25], [w * 0.85, h * 0.25], [w * 0.95, h * 0.85], [w * 0.05, h * 0.85]], dtype=np.float64)

    gx_min, gx_max = int(xs_g.min()), int(xs_g.max())
    gy_min, gy_max = int(ys_g.min()), int(ys_g.max())
    gw = max(1, gx_max - gx_min)
    gh = max(1, gy_max - gy_min)

    # 1. Top edge from grass top envelope in middle 55% of width
    top_xs, top_ys = [], []
    bot_xs, bot_ys = [], []
    for x in range(int(gx_min + 0.22 * gw), int(gx_max - 0.22 * gw), max(1, gw // 80)):
        col = np.where(grass_mask[:, x] > 0)[0]
        if len(col) > 15:
            top_xs.append(x)
            top_ys.append(int(col[0]))
            bot_xs.append(x)
            bot_ys.append(int(col[-1]))

    top_xs_a = np.asarray(top_xs, dtype=np.float64)
    top_ys_a = np.asarray(top_ys, dtype=np.float64)
    # Snap top edge slightly downward onto nearest bright white line peak (touchline sits just inside grass edge)
    for idx in range(len(top_xs_a)):
        xi = int(top_xs_a[idx])
        y0 = int(top_ys_a[idx])
        y1 = min(h - 1, y0 + max(12, int(0.08 * gh)))
        strip = line_map[y0:y1, xi]
        if len(strip) > 0 and strip.max() > 0.20:
            top_ys_a[idx] = y0 + int(np.argmax(strip))
    line_top = _fit_robust_line_yx(top_xs_a, top_ys_a)

    # Bottom edge: ignore grass apron extending below the blue technical-area notch by snapping upward to white touchline
    bot_xs_a = np.asarray(bot_xs, dtype=np.float64)
    bot_ys_a = np.asarray(bot_ys, dtype=np.float64)
    # Use the 30th percentile of bottom-y (just above the technical area notch) as initial guide
    bot_ref_y = float(np.percentile(bot_ys_a, 30))
    snapped_bx, snapped_by = [], []
    for idx in range(len(bot_xs_a)):
        xi = int(bot_xs_a[idx])
        y_hi = max(0, int(bot_ref_y - 0.14 * gh))
        y_lo = min(h - 1, int(bot_ys_a[idx] + 4))
        if y_lo > y_hi + 4:
            strip = line_map[y_hi:y_lo, xi]
            if len(strip) > 0 and strip.max() > 0.22:
                # Pick the lowest strong peak (closest to touchline, below penalty box)
                peaks = np.where(strip > 0.55 * strip.max())[0]
                snapped_bx.append(xi)
                snapped_by.append(y_hi + int(peaks[-1]))
    if len(snapped_bx) >= 12:
        line_bot = _fit_robust_line_yx(np.asarray(snapped_bx), np.asarray(snapped_by))
    else:
        # Fallback: clip bottom y at technical-area level
        line_bot = _fit_robust_line_yx(bot_xs_a, np.minimum(bot_ys_a, bot_ref_y + 4.0))

    # 2. Left & right slanted edges from middle 60% of pitch height
    y_top_mid = -(line_top[0] * (gx_min + 0.5 * gw) + line_top[2]) / (line_top[1] if abs(line_top[1]) > 1e-6 else -1.0)
    y_bot_mid = -(line_bot[0] * (gx_min + 0.5 * gw) + line_bot[2]) / (line_bot[1] if abs(line_bot[1]) > 1e-6 else -1.0)
    y_span = max(20.0, y_bot_mid - y_top_mid)

    lx, ly, rx, ry = [], [], [], []
    for y in range(int(y_top_mid + 0.15 * y_span), int(y_bot_mid - 0.15 * y_span), max(1, int(y_span // 50))):
        if not (0 <= y < h):
            continue
        row = np.where(grass_mask[y, :] > 0)[0]
        if len(row) > 25:
            x0, x1 = int(row[0]), int(row[-1])
            # Snap inward onto white goal line peak
            search_w = max(14, int(0.08 * gw))
            l_strip = line_map[y, x0 : min(w, x0 + search_w)]
            if len(l_strip) > 0 and l_strip.max() > 0.20:
                pks = np.where(l_strip > 0.55 * l_strip.max())[0]
                x0 = x0 + int(pks[0])
            else:
                x0 = x0 + int(0.025 * gw)
            r_start = max(0, x1 - search_w)
            r_strip = line_map[y, r_start : x1 + 1]
            if len(r_strip) > 0 and r_strip.max() > 0.20:
                pks = np.where(r_strip > 0.55 * r_strip.max())[0]
                x1 = r_start + int(pks[-1])
            else:
                x1 = x1 - int(0.025 * gw)
            lx.append(x0)
            ly.append(y)
            rx.append(x1)
            ry.append(y)

    if len(lx) >= 8 and len(rx) >= 8:
        line_left = _fit_robust_line_yx(np.asarray(lx, dtype=np.float64), np.asarray(ly, dtype=np.float64))
        line_right = _fit_robust_line_yx(np.asarray(rx, dtype=np.float64), np.asarray(ry, dtype=np.float64))
        tl = _intersect_lines(line_top, line_left)
        tr = _intersect_lines(line_top, line_right)
        br = _intersect_lines(line_bot, line_right)
        bl = _intersect_lines(line_bot, line_left)
        return _order_quad_corners(np.array([tl, tr, br, bl], dtype=np.float64))

    return np.array(
        [[gx_min + 0.12 * gw, y_top_mid], [gx_max - 0.12 * gw, y_top_mid], [gx_max - 0.04 * gw, y_bot_mid], [gx_min + 0.04 * gw, y_bot_mid]],
        dtype=np.float64,
    )


def refine_homography_to_pitch_lines(
    line_map: np.ndarray,
    init_corners_img: np.ndarray,
    tpl_pts_m: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Optimize 4 pitch-corner image coordinates to maximize alignment of ALL FIFA pitch lines.

    Returns:
        H_img_to_pitch: 3x3 homography mapping image pixels -> pitch meters [0..105, 0..68]
        score: mean normalized white-line response along all FIFA lines (0..1)
        refined_corners_img: refined (4, 2) image coordinates of the 4 pitch corners
    """
    if tpl_pts_m is None:
        tpl_pts_m = sample_pitch_template_points(step_m=0.8)

    h, w = line_map.shape[:2]
    pitch_corners = np.array(
        [[0.0, 0.0], [PITCH_LENGTH, 0.0], [PITCH_LENGTH, PITCH_WIDTH], [0.0, PITCH_WIDTH]],
        dtype=np.float64,
    )
    pts_h = np.hstack([tpl_pts_m.astype(np.float64), np.ones((len(tpl_pts_m), 1), dtype=np.float64)])

    # Three-stage multi-scale blur: wide capture -> medium -> sharp sub-pixel lock
    def _norm_blur(src: np.ndarray, sigma: float) -> np.ndarray:
        b = cv2.GaussianBlur(src, (0, 0), sigma)
        nz = b[b > 1e-4]
        if nz.size > 100:
            p = float(np.percentile(nz, 99.0))
            if p > 1e-4:
                return np.clip(b / p, 0.0, 1.0)
        mx = float(b.max())
        return b / mx if mx > 1e-4 else b

    wide_map = _norm_blur(line_map, 8.0)
    coarse_map = _norm_blur(line_map, 3.8)
    fine_map = _norm_blur(line_map, 1.4)

    def _is_sane_trapezoid(c: np.ndarray) -> bool:
        top_w = float(c[1, 0] - c[0, 0])
        bot_w = float(c[2, 0] - c[3, 0])
        left_h = float(c[3, 1] - c[0, 1])
        right_h = float(c[2, 1] - c[1, 1])
        if top_w < max(60.0, 0.28 * w) or bot_w < max(80.0, 0.35 * w):
            return False
        if bot_w < 0.88 * top_w:
            return False
        if left_h < max(35.0, 0.16 * h) or right_h < max(35.0, 0.16 * h):
            return False
        if min(left_h, right_h) < 0.55 * max(left_h, right_h):
            return False
        if abs(float(c[1, 1] - c[0, 1])) > 0.22 * h or abs(float(c[2, 1] - c[3, 1])) > 0.22 * h:
            return False
        return True

    def eval_corners(delta_flat: np.ndarray, base_c: np.ndarray, rmap: np.ndarray) -> float:
        c = base_c + delta_flat.reshape(4, 2)
        if not _is_sane_trapezoid(c):
            return 10.0
        H = cv2.getPerspectiveTransform(pitch_corners.astype(np.float32), c.astype(np.float32)).astype(np.float64)
        proj = (H @ pts_h.T).T
        z = proj[:, 2]
        if np.any(z <= 1e-4):
            return 10.0
        u = proj[:, 0] / z
        v = proj[:, 1] / z
        valid = (u >= 1) & (u < w - 2) & (v >= 1) & (v < h - 2)
        if valid.sum() < 0.50 * len(pts_h):
            return 5.0
        ui = np.round(u[valid]).astype(np.int32)
        vi = np.round(v[valid]).astype(np.int32)
        vals = rmap[vi, ui]
        coverage = valid.mean()
        return -float(vals.mean() * (0.55 + 0.45 * coverage))

    # Stage 0: Coarse multi-parameter search strongly anchored on INTERIOR FIFA pitch markings
    # (halfway line, center circle, both penalty boxes, 6-yard boxes, penalty arcs) which sit on clean grass
    # free of painted touchline sponsor logos (EXPO/TECNO) or advertising-board edges!
    best_c = init_corners_img.copy()
    is_interior = (
        (tpl_pts_m[:, 0] > 2.5)
        & (tpl_pts_m[:, 0] < PITCH_LENGTH - 2.5)
        & (tpl_pts_m[:, 1] > 2.5)
        & (tpl_pts_m[:, 1] < PITCH_WIDTH - 2.5)
    )
    # Stage 0 heavily weights interior markings (3.5x vs 0.45x outer boundary) to guarantee global basin lock!
    pt_weights_s0 = np.where(is_interior, 3.5, 0.45).astype(np.float64)
    pt_weights_fine = np.where(is_interior, 1.6, 1.0).astype(np.float64)

    def eval_corners_weighted(cand: np.ndarray, rmap: np.ndarray, weights: np.ndarray) -> float:
        if not _is_sane_trapezoid(cand):
            return 10.0
        H = cv2.getPerspectiveTransform(pitch_corners.astype(np.float32), cand.astype(np.float32)).astype(np.float64)
        proj = (H @ pts_h.T).T
        z = proj[:, 2]
        if np.any(z <= 1e-4):
            return 10.0
        u = proj[:, 0] / z
        v = proj[:, 1] / z
        valid = (u >= 1) & (u < w - 2) & (v >= 1) & (v < h - 2)
        if valid.sum() < 0.52 * len(pts_h):
            return 5.0
        ui = np.round(u[valid]).astype(np.int32)
        vi = np.round(v[valid]).astype(np.int32)
        wv = weights[valid]
        score_w = float((rmap[vi, ui] * wv).sum() / max(1e-6, wv.sum()))
        coverage = float(valid.mean())
        return -score_w * (0.55 + 0.45 * coverage)

    def eval_corners_powell(delta_flat: np.ndarray, base_c: np.ndarray, rmap: np.ndarray) -> float:
        return eval_corners_weighted(base_c + delta_flat.reshape(4, 2), rmap, pt_weights_fine)

    # Build three complementary initial corner hypotheses (allowing realistic off-canvas bottom corners on broadcast panoramas!):
    # (1) Fitted 4-edge trapezoid from _initial_pitch_corners_from_mask (unclamped so off-canvas corners stay geometrically true!)
    # (2) Symmetric trapezoid centered on the top touchline midpoint with standard broadcast perspective (bot_hw = 1.38 * top_hw)
    # (3) Symmetric trapezoid centered on the strongest vertical halfway-line peak in line_map
    base_init = init_corners_img.copy()

    top_y_est = float(0.5 * (base_init[0, 1] + base_init[1, 1]))
    bot_y_est = float(0.5 * (base_init[2, 1] + base_init[3, 1]))
    top_mid_est = float(0.5 * (base_init[0, 0] + base_init[1, 0]))
    top_hw = max(120.0, 0.50 * (base_init[1, 0] - base_init[0, 0]))
    bot_hw = max(top_hw * 1.15, min(top_hw * 1.65, 0.50 * (base_init[2, 0] - base_init[3, 0])))
    sym_init = np.array(
        [
            [top_mid_est - top_hw, top_y_est],
            [top_mid_est + top_hw, top_y_est],
            [top_mid_est + top_hw * 1.38, bot_y_est],
            [top_mid_est - top_hw * 1.38, bot_y_est],
        ],
        dtype=np.float64,
    )
    # Also find the strongest vertical white line near middle 40% (the halfway line!) for a rock-solid centered hypothesis
    y_lo_m = max(0, int(top_y_est + 0.10 * (bot_y_est - top_y_est)))
    y_hi_m = min(h, int(bot_y_est - 0.10 * (bot_y_est - top_y_est)))
    x_lo_m, x_hi_m = int(0.30 * w), int(0.70 * w)
    half_x = top_mid_est
    if y_hi_m > y_lo_m + 15 and x_hi_m > x_lo_m + 20:
        col_prof = coarse_map[y_lo_m:y_hi_m, x_lo_m:x_hi_m].mean(axis=0)
        if col_prof.size > 0 and float(col_prof.max()) > 0.15:
            half_x = float(x_lo_m + int(np.argmax(col_prof)))
    half_init = np.array(
        [
            [half_x - top_hw, top_y_est],
            [half_x + top_hw, top_y_est],
            [half_x + bot_hw, bot_y_est],
            [half_x - bot_hw, bot_y_est],
        ],
        dtype=np.float64,
    )

    def _grid_search_basin(seed_c: np.ndarray) -> tuple[float, np.ndarray]:
        b_c = seed_c.copy()
        b_v = eval_corners_weighted(b_c, coarse_map, pt_weights_s0)
        t_mid = 0.5 * (seed_c[0] + seed_c[1])
        b_mid = 0.5 * (seed_c[2] + seed_c[3])
        sy = max(30.0, float(b_mid[1] - t_mid[1]))
        sx_span = max(60.0, float(seed_c[1, 0] - seed_c[0, 0]))

        for d_bot in (-0.18, -0.11, -0.05, 0.0, 0.04):
            for d_top in (-0.03, 0.0, 0.04, 0.08):
                for sx_top in (0.84, 0.91, 0.97, 1.03):
                    for sx_bot in (0.78, 0.86, 0.93, 1.00):
                        for dx_pan in (-0.05, 0.0, 0.05):
                            cand = seed_c.copy()
                            shift = dx_pan * sx_span
                            cand[0, 0] = t_mid[0] + (cand[0, 0] - t_mid[0]) * sx_top + shift
                            cand[1, 0] = t_mid[0] + (cand[1, 0] - t_mid[0]) * sx_top + shift
                            cand[0, 1] += d_top * sy
                            cand[1, 1] += d_top * sy
                            cand[2, 0] = b_mid[0] + (cand[2, 0] - b_mid[0]) * sx_bot + shift
                            cand[3, 0] = b_mid[0] + (cand[3, 0] - b_mid[0]) * sx_bot + shift
                            cand[2, 1] += d_bot * sy
                            cand[3, 1] += d_bot * sy
                            v = eval_corners_weighted(cand, coarse_map, pt_weights_s0)
                            if v < b_v:
                                b_v = v
                                b_c = cand

        # Independent left/right width + horizontal shear sweep (aligns halfway line & both penalty boxes simultaneously!)
        b0 = b_c.copy()
        mid_top_x = 0.5 * (b0[0, 0] + b0[1, 0])
        mid_bot_x = 0.5 * (b0[2, 0] + b0[3, 0])
        for dx_bot_shear in (-0.14, -0.07, 0.0, 0.07, 0.14):
            sh_b = dx_bot_shear * sx_span
            for s_l in (0.85, 0.95, 1.05, 1.18, 1.32, 1.48):
                for s_r in (0.85, 0.95, 1.05, 1.18, 1.32, 1.48):
                    cand = b0.copy()
                    cand[0, 0] = mid_top_x + (b0[0, 0] - mid_top_x) * s_l
                    cand[3, 0] = mid_bot_x + sh_b + (b0[3, 0] - mid_bot_x) * s_l
                    cand[1, 0] = mid_top_x + (b0[1, 0] - mid_top_x) * s_r
                    cand[2, 0] = mid_bot_x + sh_b + (b0[2, 0] - mid_bot_x) * s_r
                    v = eval_corners_weighted(cand, coarse_map, pt_weights_s0)
                    if v < b_v:
                        b_v = v
                        b_c = cand
        return b_v, b_c

    # Evaluate all 3 starting hypotheses and run Stage 1+2 Powell on the best distinct candidate(s)
    hyps = [_grid_search_basin(base_init), _grid_search_basin(sym_init), _grid_search_basin(half_init)]
    hyps.sort(key=lambda x: x[0])
    candidates = [hyps[0][1]]
    for _, cand_h in hyps[1:]:
        if all(float(np.linalg.norm(cand_h - prev_c)) > 16.0 for prev_c in candidates):
            candidates.append(cand_h)
            if len(candidates) >= 2:
                break

    best_final_c = candidates[0]
    best_final_obj = 1e9
    for start_c in candidates:
        res1 = minimize(
            eval_corners_powell,
            np.zeros(8, dtype=np.float64),
            args=(start_c, coarse_map),
            method="Powell",
            options={"maxiter": 220, "xtol": 0.4, "ftol": 1e-4},
        )
        c1 = start_c + res1.x.reshape(4, 2)
        res2 = minimize(
            eval_corners_powell,
            np.zeros(8, dtype=np.float64),
            args=(c1, fine_map),
            method="Powell",
            options={"maxiter": 260, "xtol": 0.1, "ftol": 1e-5},
        )
        c2_cand = c1 + res2.x.reshape(4, 2)
        obj = eval_corners_weighted(c2_cand, fine_map, pt_weights_fine)
        if obj < best_final_obj:
            best_final_obj = obj
            best_final_c = c2_cand

    c2 = best_final_c

    H_pitch_to_img = cv2.getPerspectiveTransform(pitch_corners.astype(np.float32), c2.astype(np.float32)).astype(np.float64)
    H_img_to_pitch = np.linalg.inv(H_pitch_to_img)
    H_img_to_pitch /= H_img_to_pitch[2, 2]
    final_score = -eval_corners(np.zeros(8), c2, fine_map)
    return H_img_to_pitch, final_score, c2


@dataclass
class ReferencePitchModel:
    """Calibrated full-pitch reference image (either a wide shot or a stitched panorama)."""

    ref_bgr: np.ndarray
    ref_gray: np.ndarray
    H_ref_to_pitch: np.ndarray
    H_pitch_to_ref: np.ndarray
    corners_ref: np.ndarray
    alignment_score: float
    is_stitched_panorama: bool
    ref_kp: list
    ref_des: np.ndarray | None
    camera_pos_3d: np.ndarray  # Approximate 3D camera position (x, y, z) in pitch meters
    ref_keyframes: list[tuple[np.ndarray, list, np.ndarray]] = field(default_factory=list)
    is_neural_calibrated: bool = False


def estimate_camera_3d_position(H_pitch_to_img: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    """Estimate approximate 3D camera position (X, Y, Z) in FIFA pitch meters from homography."""
    h, w = img_shape[:2]
    cx, cy = w / 2.0, h / 2.0
    # Estimate focal length from orthogonality of homography columns h1, h2
    H = H_pitch_to_img.copy()
    # Shift principal point to origin
    K_shift = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    Hs = K_shift @ H
    h1, h2 = Hs[:, 0], Hs[:, 1]
    denom = h1[2] * h2[2]
    if abs(denom) > 1e-9:
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / denom
        f = math.sqrt(max(200.0 * 200.0, min(4000.0 * 4000.0, f2))) if f2 > 0 else float(w) * 1.15
    else:
        f = float(w) * 1.15

    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
    KinvH = np.linalg.inv(K) @ H
    lam = 0.5 * (np.linalg.norm(KinvH[:, 0]) + np.linalg.norm(KinvH[:, 1]))
    if lam < 1e-9:
        return np.array([PITCH_LENGTH / 2.0, PITCH_WIDTH + 38.0, 28.0], dtype=np.float64)
    r1 = KinvH[:, 0] / lam
    r2 = KinvH[:, 1] / lam
    r3 = np.cross(r1, r2)
    t = KinvH[:, 2] / lam
    R = np.column_stack([r1, r2, r3])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    C = -R.T @ t
    # Ensure Z > 0 (above ground)
    C[2] = abs(float(C[2]))
    return C


def _detect_full_pitch_frame(
    video_path: str,
    n_samples: int = 50,
    start_sec: float = 0.0,
    clip_duration_sec: float | None = None,
) -> tuple[np.ndarray | None, float]:
    """Scan sampled frames to find a clean wide full-pitch frame if one exists in the video."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if total <= 0:
        cap.release()
        return None, 0.0

    if clip_duration_sec is not None and clip_duration_sec > 0:
        f0 = max(0, int(round(max(0.0, start_sec - 360.0) * fps)))
        f1 = min(max(0, total - 2), int(round((start_sec + clip_duration_sec + 420.0) * fps)))
        if f1 <= f0 + 50:
            f0, f1 = 0, max(0, total - 2)
    else:
        f0, f1 = 0, max(0, total - 2)

    indices = np.linspace(f0, f1, min(n_samples, max(1, f1 - f0 + 1)), dtype=int)
    best_frame = None
    best_score = 0.0

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frame = resize_frame_to_work(frame)
        h, w = frame.shape[:2]
        gmask = segment_grass_mask(frame)
        area_ratio = float((gmask > 0).mean())
        if not (0.20 <= area_ratio <= 0.65):
            continue
        ys, xs = np.where(gmask > 0)
        if len(xs) < 500:
            continue
        x_min, x_max = xs.min() / w, xs.max() / w
        y_min, y_max = ys.min() / h, ys.max() / h
        # True full-pitch wide shot has visible sidelines/ends inside the frame
        if x_min < 0.005 or x_max > 0.995 or y_min < 0.25 or y_max > 0.96:
            continue
        span_x = x_max - x_min
        if span_x < 0.72:
            continue
        # Check crisp white line presence
        lmap = extract_white_line_map(frame, gmask, blur_sigma=1.5)
        line_energy = float((lmap > 0.35).mean())
        # Prefer sharper, wider, cleaner frames (e.g., kickoff / halftime)
        score = span_x * (1.0 - abs(area_ratio - 0.36)) * (0.5 + 10.0 * min(0.05, line_energy))
        if score > best_score:
            best_score = score
            best_frame = frame.copy()

    cap.release()
    return best_frame, best_score


def _stitch_pitch_panorama(
    video_path: str,
    n_samples: int = 45,
    start_sec: float = 0.0,
    clip_duration_sec: float | None = None,
) -> tuple[np.ndarray, list[tuple[np.ndarray, list, np.ndarray, float]]]:
    """Stitch a player-free full-pitch panorama AND preserve crisp unblurred anchor keyframes for SIFT localization."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if clip_duration_sec is not None and clip_duration_sec > 0:
        # Sample ~40% inside target clip (exact lighting!) + ~60% across same half (+-20 min) so BOTH penalty boxes stitch cleanly!
        fc0 = max(0, int(round(max(0.0, start_sec) * fps)))
        fc1 = min(max(0, total - 2), int(round((start_sec + clip_duration_sec) * fps)))
        fs0 = max(0, int(round(max(0.0, start_sec - 900.0) * fps)))
        fs1 = min(max(0, total - 2), int(round((start_sec + clip_duration_sec + 1400.0) * fps)))
        idx_clip = np.linspace(fc0, max(fc0, fc1), max(14, int(n_samples * 0.40)), dtype=int)
        idx_surr = np.linspace(fs0, max(fs0, fs1), max(24, n_samples - len(idx_clip)), dtype=int)
        indices = np.unique(np.concatenate([idx_clip, idx_surr]))
    else:
        indices = np.linspace(0, max(0, total - 2), min(n_samples, max(1, total)), dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frame = resize_frame_to_work(frame)
        gmask = segment_grass_mask(frame)
        if (gmask > 0).mean() > 0.35:
            frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError("No valid football pitch frames found in video.")

    # Use SIFT to build a pairwise overlap graph and chain frames onto a wide canvas
    sift = cv2.SIFT_create(nfeatures=1200)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    hud_mask = _make_hud_exclusion_mask(frames[0].shape)
    feats = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, hud_mask)
        feats.append((kp, des))

    # Pick frame with most matches to all others as center anchor
    # First compute sequential + skip-2 relative homographies to span the full pan range cleanly
    n = len(frames)
    H_to_anchor: list[np.ndarray | None] = [None] * n

    def match_pair(i: int, j: int) -> tuple[np.ndarray | None, int]:
        kp1, des1 = feats[i]
        kp2, des2 = feats[j]
        if des1 is None or des2 is None or len(des1) < 12 or len(des2) < 12:
            return None, 0
        raw = bf.knnMatch(des1, des2, k=2)
        good = [m for pair in raw if len(pair) == 2 for m, n_ in [pair] if m.distance < 0.72 * n_.distance]
        if len(good) < 15:
            return None, 0
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.5)
        if H is None or mask is None:
            return None, 0
        inliers = int(mask.sum())
        if inliers < 14:
            return None, 0
        # Sanity check determinant (prevent degenerate warps)
        det = abs(np.linalg.det(H[:2, :2]))
        if not (0.25 <= det <= 4.0):
            return None, 0
        return H, inliers

    # Find anchor frame near center of pitch (prefer frame with white halfway line near center x)
    anchor_idx = 0
    best_center_score = -1.0
    for i, f in enumerate(frames):
        h, w = f.shape[:2]
        lmap = extract_white_line_map(f, blur_sigma=1.5)
        # Check strong vertical-ish white line in middle third
        mid = lmap[:, w // 3 : 2 * w // 3]
        col_sum = mid.sum(axis=0).max()
        if col_sum > best_center_score:
            best_center_score = float(col_sum)
            anchor_idx = i

    H_to_anchor[anchor_idx] = np.eye(3, dtype=np.float64)
    placed = [anchor_idx]

    # Greedy BFS / maximum-inlier linking onto anchor
    for _ in range(n):
        best_next = None
        best_H = None
        best_inl = 0
        for cand in range(n):
            if H_to_anchor[cand] is not None:
                continue
            for ref_i in placed[-8:]:  # check recently placed & anchor
                H_rel, inl = match_pair(cand, ref_i)
                if H_rel is not None and inl > best_inl:
                    best_inl = inl
                    best_next = cand
                    best_H = H_to_anchor[ref_i] @ H_rel
            # Also try direct to anchor
            if anchor_idx not in placed[-8:]:
                H_rel, inl = match_pair(cand, anchor_idx)
                if H_rel is not None and inl > best_inl:
                    best_inl = inl
                    best_next = cand
                    best_H = H_rel
        if best_next is None or best_inl < 18:
            break
        H_to_anchor[best_next] = best_H / best_H[2, 2]
        placed.append(best_next)

    # Reject outlier/perspective-exploded warps before computing clean panorama bounds!
    h0, w0 = frames[0].shape[:2]
    frame_corners = np.array([[0, 0], [w0, 0], [w0, h0], [0, h0]], dtype=np.float32).reshape(-1, 1, 2)
    all_pts = []
    valid_entries = []
    for i, H in enumerate(H_to_anchor):
        if H is None:
            continue
        det = abs(np.linalg.det(H[:2, :2]))
        if not (0.35 <= det <= 2.8):
            continue
        wc = cv2.perspectiveTransform(frame_corners, H).reshape(-1, 2)
        if np.any(np.abs(wc) > 2600):
            continue
        # Reject extreme projective skew/tilt (aspect ratio blowup)
        w_top = float(np.linalg.norm(wc[1] - wc[0]))
        w_bot = float(np.linalg.norm(wc[2] - wc[3]))
        if min(w_top, w_bot) < 0.30 * w0 or max(w_top, w_bot) > 2.6 * w0:
            continue
        all_pts.append(wc)
        valid_entries.append((i, H))

    all_pts_arr = np.vstack(all_pts)
    x_min = max(-950.0, float(np.percentile(all_pts_arr[:, 0], 1.5)))
    x_max = min(w0 + 950.0, float(np.percentile(all_pts_arr[:, 0], 98.5)))
    y_min = max(-380.0, float(np.percentile(all_pts_arr[:, 1], 1.5)))
    y_max = min(h0 + 380.0, float(np.percentile(all_pts_arr[:, 1], 98.5)))

    # Keep sharp panorama scale so line refinement & SIFT stay crisp
    pano_w_raw = x_max - x_min
    pano_h_raw = y_max - y_min
    scale = min(1.0, 1280.0 / max(1.0, pano_w_raw))
    pano_w = int(round(pano_w_raw * scale))
    pano_h = int(round(pano_h_raw * scale))
    T = np.array(
        [
            [scale, 0.0, -x_min * scale],
            [0.0, scale, -y_min * scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Warp frames & take pixelwise median -> moving players vanish!
    # Also record each crisp unblurred stitched keyframe's transform M (kf -> pano) + SIFT features!
    stack = []
    kf_entries: list[tuple[np.ndarray, list, np.ndarray, float]] = []
    for i, H in valid_entries:
        M = T @ H
        M /= M[2, 2]
        warped = cv2.warpPerspective(frames[i], M, (pano_w, pano_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        stack.append(warped)
        kp_i, des_i = feats[i]
        if des_i is not None and len(des_i) >= 40:
            ctr = M @ np.array([w0 * 0.5, h0 * 0.5, 1.0], dtype=np.float64)
            cx_p = float(ctr[0] / ctr[2]) if abs(ctr[2]) > 1e-6 else pano_w * 0.5
            kf_entries.append((M, kp_i, des_i, cx_p))

    # Masked median (ignore black border pixels)
    arr = np.stack(stack, axis=0)  # (K, H, W, 3)
    valid_px = arr.sum(axis=3) > 12  # (K, H, W)
    pano = np.zeros((pano_h, pano_w, 3), dtype=np.uint8)
    # Process in row strips to keep RAM tiny
    strip = 64
    for y0 in range(0, pano_h, strip):
        y1 = min(pano_h, y0 + strip)
        sub = arr[:, y0:y1].astype(np.float32)
        v = valid_px[:, y0:y1]
        sub[~v] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(sub, axis=0)
        med = np.nan_to_num(med, nan=0.0)
        pano[y0:y1] = np.clip(med, 0, 255).astype(np.uint8)

    return pano, kf_entries


def build_reference_pitch_model(
    video_path: str,
    reference_video_path: str | None = None,
    start_sec: float = 0.0,
    clip_duration_sec: float | None = None,
) -> ReferencePitchModel:
    """Automatically build and calibrate the full-pitch reference model for a match video.

    Fast-path: when our offline 32-keypoint neural pitch model (`pitch_keypoints_yolo.pt`) is installed,
    calibrates cleanly in ~1.5s directly from crisp video frames with ZERO panorama stitching distortion!
    """
    neural_loc = get_neural_pitch_localizer()
    if neural_loc is not None:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if total > 0:
            if clip_duration_sec is not None and clip_duration_sec > 0:
                f0 = max(0, int(round(max(0.0, start_sec) * fps)))
                f1 = min(max(0, total - 2), int(round((start_sec + clip_duration_sec) * fps)))
            else:
                f0, f1 = int(0.03 * total), max(1, int(0.95 * total))
            sample_idxs = np.linspace(f0, max(f0, f1), 14, dtype=int)
            tpl_pts = sample_pitch_template_points(step_m=1.8)
            best_cand = None
            best_rank = -1.0
            for idx in sample_idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, fr = cap.read()
                if not ok or fr is None:
                    continue
                w_img = resize_frame_to_work(fr)
                gm = segment_grass_mask(w_img)
                if float((gm > 0).mean()) < 0.25:
                    continue
                H_nn, n_inl, r_err = neural_loc.predict_homography(w_img)
                if H_nn is None or n_inl < 5:
                    continue
                lm = extract_white_line_map(w_img, gm, blur_sigma=1.5)
                try:
                    H_p2i = np.linalg.inv(H_nn)
                    H_p2i /= H_p2i[2, 2]
                except np.linalg.LinAlgError:
                    continue
                pts_h = np.hstack([tpl_pts.astype(np.float64), np.ones((len(tpl_pts), 1))])
                proj = (H_p2i @ pts_h.T).T
                z = proj[:, 2]
                val = z > 1e-4
                u = np.where(val, proj[:, 0] / np.where(val, z, 1.0), -1)
                v = np.where(val, proj[:, 1] / np.where(val, z, 1.0), -1)
                hh, ww = lm.shape[:2]
                inb = val & (u >= 2) & (u < ww - 2) & (v >= 2) & (v < hh - 2)
                if int(inb.sum()) < 30:
                    continue
                sc = float(lm[np.round(v[inb]).astype(np.int32), np.round(u[inb]).astype(np.int32)].mean())
                rank = sc + 0.015 * min(n_inl, 14) - 0.008 * r_err
                if rank > best_rank:
                    best_rank = rank
                    best_cand = (w_img, H_nn, H_p2i, sc)
            cap.release()
            if best_cand is not None:
                ref_bgr, H_ref_to_pitch, H_pitch_to_ref, score = best_cand
                ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
                sift = cv2.SIFT_create(nfeatures=1500)
                kp, des = sift.detectAndCompute(ref_gray, _make_hud_exclusion_mask(ref_bgr.shape))
                cam_pos = estimate_camera_3d_position(H_pitch_to_ref, ref_bgr.shape)
                c_m = np.array([[0, 0, 1], [PITCH_LENGTH, 0, 1], [PITCH_LENGTH, PITCH_WIDTH, 1], [0, PITCH_WIDTH, 1]], dtype=np.float64)
                cp = (H_pitch_to_ref @ c_m.T).T
                corners_ref = cp[:, :2] / np.where(np.abs(cp[:, 2:3]) > 1e-6, cp[:, 2:3], 1.0)
                return ReferencePitchModel(
                    ref_bgr=ref_bgr,
                    ref_gray=ref_gray,
                    H_ref_to_pitch=H_ref_to_pitch,
                    H_pitch_to_ref=H_pitch_to_ref,
                    corners_ref=corners_ref,
                    alignment_score=score,
                    is_stitched_panorama=False,
                    ref_kp=kp,
                    ref_des=des,
                    camera_pos_3d=cam_pos,
                    ref_keyframes=[],
                    is_neural_calibrated=True,
                )
        else:
            cap.release()

    # Fallback: geometric full-pitch or stitched-panorama calibration (when neural weights aren't installed)
    ref_bgr = None
    is_stitched = False
    kf_raw: list[tuple[np.ndarray, list, np.ndarray, float]] = []

    if reference_video_path:
        ref_bgr, _ = _detect_full_pitch_frame(reference_video_path, n_samples=35)
    if ref_bgr is None:
        ref_bgr, _ = _detect_full_pitch_frame(
            video_path, n_samples=45, start_sec=start_sec, clip_duration_sec=clip_duration_sec
        )

    if ref_bgr is None:
        # No single full-pitch frame -> automatically stitch a player-free pitch panorama + crisp anchor keyframes!
        ref_bgr, kf_raw = _stitch_pitch_panorama(
            video_path, n_samples=44, start_sec=start_sec, clip_duration_sec=clip_duration_sec
        )
        is_stitched = True

    gmask = segment_grass_mask(ref_bgr)
    lmap = extract_white_line_map(ref_bgr, gmask, blur_sigma=1.5)
    init_corners = _initial_pitch_corners_from_mask(gmask, lmap)
    H_ref_to_pitch, score, corners_ref = refine_homography_to_pitch_lines(lmap, init_corners)

    # If a clip-window stitch had lower line alignment (< 0.32), also try full-video panorama & keep the sharper calibration!
    if is_stitched and clip_duration_sec is not None and clip_duration_sec > 0 and score < 0.32:
        ref_full, kf_full = _stitch_pitch_panorama(video_path, n_samples=42, start_sec=0.0, clip_duration_sec=None)
        gm_f = segment_grass_mask(ref_full)
        lm_f = extract_white_line_map(ref_full, gm_f, blur_sigma=1.5)
        ic_f = _initial_pitch_corners_from_mask(gm_f, lm_f)
        H_f, sc_f, c_f = refine_homography_to_pitch_lines(lm_f, ic_f)
        if sc_f > score + 0.03:
            ref_bgr, kf_raw = ref_full, kf_full
            H_ref_to_pitch, score, corners_ref = H_f, sc_f, c_f

    H_pitch_to_ref = np.linalg.inv(H_ref_to_pitch)
    H_pitch_to_ref /= H_pitch_to_ref[2, 2]

    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=2500)
    ref_mask = None if is_stitched else _make_hud_exclusion_mask(ref_bgr.shape)
    kp, des = sift.detectAndCompute(ref_gray, ref_mask)
    cam_pos = estimate_camera_3d_position(H_pitch_to_ref, ref_bgr.shape)

    # Select up to 12 spatially diverse crisp unblurred keyframes spanning left-box -> center -> right-box!
    ref_keyframes: list[tuple[np.ndarray, list, np.ndarray]] = []
    if kf_raw:
        kf_raw.sort(key=lambda x: x[3])
        if len(kf_raw) > 12:
            pick = np.linspace(0, len(kf_raw) - 1, 12, dtype=int)
            kf_sel = [kf_raw[int(k)] for k in pick]
        else:
            kf_sel = kf_raw
        for M_kf, kp_kf, des_kf, _ in kf_sel:
            H_kf_to_pitch = H_ref_to_pitch @ M_kf
            H_kf_to_pitch /= H_kf_to_pitch[2, 2]
            ref_keyframes.append((H_kf_to_pitch, kp_kf, des_kf))

    return ReferencePitchModel(
        ref_bgr=ref_bgr,
        ref_gray=ref_gray,
        H_ref_to_pitch=H_ref_to_pitch,
        H_pitch_to_ref=H_pitch_to_ref,
        corners_ref=corners_ref,
        alignment_score=score,
        is_stitched_panorama=is_stitched,
        ref_kp=kp,
        ref_des=des,
        camera_pos_3d=cam_pos,
        ref_keyframes=ref_keyframes,
    )


class PitchHomographyTracker:
    """Fast, drift-free per-frame homography tracker anchored to canonical FIFA pitch geometry."""

    def __init__(self, ref_model: ReferencePitchModel, ecc_every: int = 10):
        self.ref = ref_model
        self.ecc_every = max(3, int(ecc_every))
        self.sift_every = max(160, self.ecc_every * 18)
        self.neural_localizer = get_neural_pitch_localizer()
        # Run direct 32-keypoint neural lock every frame by default (zero drift on panning cameras!)
        # High-frequency callers (e.g. 10 Hz ball anchors) can set `tracker.neural_every = 3`.
        self.neural_every: int = 1
        self.sift = cv2.SIFT_create(nfeatures=1200)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.tpl_lines, self.M_pitch_to_tpl = render_pitch_line_template(scale=3.0, pad_m=3.0, line_thickness=2, blur_sigma=1.6)
        self.M_tpl_to_pitch = np.linalg.inv(self.M_pitch_to_tpl)
        self.tpl_pts_m = sample_pitch_template_points(step_m=1.6)
        self.prev_gray: np.ndarray | None = None
        self.prev_H_img_to_pitch: np.ndarray | None = None
        self.frames_since_reanchor: int = 999
        self.frame_counter: int = 0
        self.last_was_jump_cut: bool = False
        self.last_flow_inliers: int = 0
        self._pending_jump_ctr: tuple[float, float] | None = None

    def _match_sift_target(
        self,
        kp: list,
        des: np.ndarray,
        target_kp: list,
        target_des: np.ndarray,
        H_target_to_pitch: np.ndarray,
        frame_shape: tuple[int, int],
        ratio: float = 0.76,
        min_inl: int = 12,
        is_same_cam_kf: bool = False,
    ) -> tuple[np.ndarray | None, int]:
        if target_des is None or len(target_des) < 12:
            return None, 0
        raw = self.bf.knnMatch(des, target_des, k=2)
        good = [m for pair in raw if len(pair) == 2 for m, n_ in [pair] if m.distance < ratio * n_.distance]
        if len(good) < min_inl:
            return None, 0
        src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([target_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H_img_to_tgt, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H_img_to_tgt is None or mask is None:
            return None, 0
        inl_mask = mask.ravel().astype(bool)
        inl = int(inl_mask.sum())
        if inl < min_inl:
            return None, 0
        # Reject collinear 1D matches (e.g. repeating LED sponsor strip along top touchline!)
        h_f, w_f = frame_shape[:2]
        inl_pts = src[inl_mask, 0, :]
        if float(np.std(inl_pts[:, 1])) < 0.045 * h_f or float(np.std(inl_pts[:, 0])) < 0.06 * w_f:
            return None, 0
        det = float(np.linalg.det(H_img_to_tgt[:2, :2]))
        if is_same_cam_kf and not (0.25 <= det <= 4.0):
            return None, 0
        if not is_same_cam_kf and not (0.08 <= det <= 8.0):
            return None, 0
        H_img_to_pitch = H_target_to_pitch @ H_img_to_tgt
        if abs(H_img_to_pitch[2, 2]) < 1e-9:
            return None, 0
        H_img_to_pitch /= H_img_to_pitch[2, 2]
        if not self._is_valid_pitch_homography(H_img_to_pitch, frame_shape):
            return None, 0
        return H_img_to_pitch, inl

    def _localize_against_ref_sift(self, gray: np.ndarray, line_map: np.ndarray | None = None) -> tuple[np.ndarray | None, int]:
        """Direct SIFT localization against calibrated reference panorama AND crisp unblurred anchor keyframes."""
        kp, des = self.sift.detectAndCompute(gray, _make_hud_exclusion_mask(gray.shape))
        if des is None or len(des) < 12:
            return None, 0

        cands: list[tuple[np.ndarray, int]] = []

        # 1. Try matching against the full stitched reference panorama
        if self.ref.ref_des is not None:
            H_p, inl_p = self._match_sift_target(
                kp, des, self.ref.ref_kp, self.ref.ref_des, self.ref.H_ref_to_pitch, gray.shape, ratio=0.75, min_inl=14, is_same_cam_kf=False
            )
            if H_p is not None:
                cands.append((H_p, inl_p))

        # 2. Match crisp unblurred anchor keyframes (immune to panorama median-blur, scale drop & lighting shift!)
        if self.ref.ref_keyframes and (not cands or cands[0][1] < 35):
            for H_kf, kf_kp, kf_des in self.ref.ref_keyframes:
                H_k, inl_k = self._match_sift_target(
                    kp, des, kf_kp, kf_des, H_kf, gray.shape, ratio=0.78, min_inl=12, is_same_cam_kf=True
                )
                if H_k is not None:
                    cands.append((H_k, inl_k))
                    if inl_k >= 55:
                        break

        if not cands:
            return None, 0

        # Pick candidate maximizing actual FIFA white-line alignment + SIFT inlier support!
        best_H, best_inl = cands[0]
        if line_map is not None and len(cands) > 1:
            best_comb = -1.0
            for H_c, inl_c in cands:
                sc_c, _ = self._score_line_alignment(line_map, H_c)
                comb = sc_c + 0.004 * min(inl_c, 60)
                if comb > best_comb:
                    best_comb = comb
                    best_H, best_inl = H_c, inl_c
        elif len(cands) > 1:
            best_H, best_inl = max(cands, key=lambda x: x[1])
        return best_H, best_inl

    def _track_optical_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray, gmask: np.ndarray) -> tuple[np.ndarray | None, int]:
        """Compute frame-to-frame homography H_curr_to_prev via sparse LK optical flow."""
        flow_mask = _make_hud_exclusion_mask(prev_gray.shape)
        pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.012, minDistance=14, blockSize=7, mask=flow_mask)
        if pts0 is None or len(pts0) < 16:
            return None, 0
        pts1, st, err = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts0,
            None,
            winSize=(19, 19),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if pts1 is None or st is None:
            return None, 0
        ok = (st.ravel() == 1) & (err.ravel() < 18.0)
        if ok.sum() < 12:
            return None, 0
        p0 = pts0[ok]
        p1 = pts1[ok]
        # H mapping curr -> prev
        H_curr_to_prev, mask = cv2.findHomography(p1, p0, cv2.RANSAC, 2.5)
        if H_curr_to_prev is None or mask is None:
            return None, 0
        inl = int(mask.sum())
        if inl < 12:
            return None, 0
        return H_curr_to_prev, inl

    def _score_line_alignment(self, line_map: np.ndarray, H_img_to_pitch: np.ndarray) -> tuple[float, int]:
        """Measure alignment of projected FIFA pitch lines against frame's white line map."""
        h, w = line_map.shape[:2]
        H_pos = orient_homography_positive_on_pitch(H_img_to_pitch, (h, w))
        try:
            H_p2i = np.linalg.inv(H_pos)
        except np.linalg.LinAlgError:
            return 0.0, 0
        pts_h = np.hstack([self.tpl_pts_m.astype(np.float64), np.ones((len(self.tpl_pts_m), 1))])
        proj = (H_p2i @ pts_h.T).T
        z = proj[:, 2]
        valid = z > 1e-4
        u = np.where(valid, proj[:, 0] / np.where(valid, z, 1.0), -1)
        v = np.where(valid, proj[:, 1] / np.where(valid, z, 1.0), -1)
        inb = valid & (u >= 2) & (u < w - 2) & (v >= 2) & (v < h - 2)
        n_vis = int(inb.sum())
        if n_vis < 30:
            return 0.0, n_vis
        ui = np.round(u[inb]).astype(np.int32)
        vi = np.round(v[inb]).astype(np.int32)
        return float(line_map[vi, ui].mean()), n_vis

    def _refine_with_line_ecc(
        self,
        line_map: np.ndarray,
        H_img_to_pitch: np.ndarray,
        max_iter: int = 18,
    ) -> tuple[np.ndarray, float]:
        """Zero-drift sub-pixel refinement locking frame's white pitch lines onto FIFA template via ECC."""
        score_before, n_vis = self._score_line_alignment(line_map, H_img_to_pitch)
        if n_vis < 60:
            return H_img_to_pitch, score_before

        # Warp frame's line_map into canonical pitch template coordinates
        H_img_to_tpl = self.M_pitch_to_tpl @ H_img_to_pitch
        th, tw = self.tpl_lines.shape[:2]
        warped_lines = cv2.warpPerspective(line_map, H_img_to_tpl, (tw, th), flags=cv2.INTER_LINEAR)
        valid_mask = cv2.warpPerspective(
            np.ones(line_map.shape[:2], dtype=np.uint8) * 255,
            H_img_to_tpl,
            (tw, th),
            flags=cv2.INTER_NEAREST,
        )
        # Only optimize inside the visible field-of-view (eroded slightly to avoid edge artifacts)
        valid_mask = cv2.erode(valid_mask, np.ones((7, 7), dtype=np.uint8))

        # Check visible template energy (need both horizontal and vertical line gradients for well-posed homography)
        vis_tpl = self.tpl_lines * (valid_mask > 0)
        if float((vis_tpl > 0.25).sum()) < 350:
            return H_img_to_pitch, score_before

        # Check gradient structure (horizontal vs vertical lines) to choose Homography vs Euclidean/Affine safely
        gx = cv2.Sobel(vis_tpl, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(vis_tpl, cv2.CV_32F, 0, 1, ksize=3)
        ex, ey = float(np.abs(gx).sum()), float(np.abs(gy).sum())
        if min(ex, ey) < 0.15 * max(ex, ey, 1e-6):
            # Only one line orientation visible -> keep optical flow lock
            return H_img_to_pitch, score_before

        W = np.eye(3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, 5e-4)
        try:
            _, W_out = cv2.findTransformECC(
                self.tpl_lines,
                warped_lines,
                W,
                cv2.MOTION_HOMOGRAPHY,
                criteria,
                inputMask=valid_mask,
                gaussFiltSize=3,
            )
        except cv2.error:
            return H_img_to_pitch, score_before

        # OpenCV ECC returns warp mapping template -> input(warped_lines), so inv(W_out) maps warped_lines -> template
        try:
            W_corr = np.linalg.inv(W_out.astype(np.float64))
        except np.linalg.LinAlgError:
            return H_img_to_pitch, score_before

        # Check magnitude of correction at visible center (reject wild jumps > 2.5m)
        H_cand = self.M_tpl_to_pitch @ W_corr @ H_img_to_tpl
        H_cand /= H_cand[2, 2]

        h, w = line_map.shape[:2]
        test_px = np.array([[w * 0.3, h * 0.5, 1], [w * 0.7, h * 0.5, 1], [w * 0.5, h * 0.35, 1], [w * 0.5, h * 0.7, 1]], dtype=np.float64)
        p_old = (H_img_to_pitch @ test_px.T).T
        p_old = p_old[:, :2] / p_old[:, 2:3]
        p_new = (H_cand @ test_px.T).T
        p_new = p_new[:, :2] / p_new[:, 2:3]
        shift_m = float(np.linalg.norm(p_new - p_old, axis=1).max())
        if shift_m > 3.2:
            return H_img_to_pitch, score_before

        score_after, _ = self._score_line_alignment(line_map, H_cand)
        if score_after >= score_before - 0.005:
            return H_cand, score_after
        return H_img_to_pitch, score_before

    def _is_valid_pitch_homography(self, H_img_to_pitch: np.ndarray, frame_shape: tuple[int, int]) -> bool:
        """Strict geometric sanity check rejecting collinear wedges, flips, and degenerate warps."""
        h, w = frame_shape[:2]
        # Project 5 control points: center + 4 inner quad corners
        pts_px = np.array(
            [
                [w * 0.50, h * 0.55, 1.0],
                [w * 0.15, h * 0.35, 1.0],
                [w * 0.85, h * 0.35, 1.0],
                [w * 0.85, h * 0.78, 1.0],
                [w * 0.15, h * 0.78, 1.0],
            ],
            dtype=np.float64,
        )
        proj = (H_img_to_pitch @ pts_px.T).T
        if np.any(np.abs(proj[:, 2]) < 1e-5):
            return False
        # All 5 points must stay on the same side of the camera plane (no horizon flip!)
        if np.any(proj[:, 2] * proj[0, 2] <= 0):
            return False
        xy = proj[:, :2] / proj[:, 2:3]
        cx, cy = float(xy[0, 0]), float(xy[0, 1])
        if not (-18.0 <= cx <= PITCH_LENGTH + 18.0 and -18.0 <= cy <= PITCH_WIDTH + 18.0):
            return False
        # Top-to-bottom and left-to-right monotonic pitch orientation (prevents twisted wedges!)
        tl, tr, br, bl = xy[1], xy[2], xy[3], xy[4]
        span_top = float(np.hypot(tr[0] - tl[0], tr[1] - tl[1]))
        span_bot = float(np.hypot(br[0] - bl[0], br[1] - bl[1]))
        span_l = float(np.hypot(bl[0] - tl[0], bl[1] - tl[1]))
        span_r = float(np.hypot(br[0] - tr[0], br[1] - tr[1]))
        if min(span_top, span_bot) < 12.0 or max(span_top, span_bot) > 155.0:
            return False
        if min(span_l, span_r) < 10.0 or max(span_l, span_r) > 125.0:
            return False
        # Check positive (non-flipped) quad signed area in pitch coordinates
        e1 = tr - tl
        e2 = bl - tl
        cross = float(e1[0] * e2[1] - e1[1] * e2[0])
        if cross <= 80.0:
            return False
        return True

    def update(self, bgr: np.ndarray, force_reanchor: bool = False) -> tuple[np.ndarray | None, float, np.ndarray, np.ndarray]:
        """Estimate H_img_to_pitch for the current frame.

        Returns:
            H_img_to_pitch (or None if non-pitch cutaway)
            line_alignment_score
            grass_mask
            line_map
        """
        self.last_was_jump_cut = False
        self.last_flow_inliers = 0
        gmask = segment_grass_mask(bgr)
        grass_ratio = float((gmask > 0).mean())
        if grass_ratio < 0.18:
            self.prev_gray = None
            self.prev_H_img_to_pitch = None
            self._pending_jump_ctr = None
            return None, 0.0, gmask, np.zeros(bgr.shape[:2], dtype=np.float32)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.frame_counter += 1
        H_est: np.ndarray | None = None
        score = 0.50

        # 1. Optical-flow propagation from previous frame (fast ~1.5ms bridge & temporal cross-check)
        H_flow: np.ndarray | None = None
        flow_broken = False
        if self.prev_gray is not None and self.prev_H_img_to_pitch is not None and not force_reanchor:
            H_curr_to_prev, inl = self._track_optical_flow(self.prev_gray, gray, gmask)
            self.last_flow_inliers = int(inl)
            if H_curr_to_prev is not None and inl >= 10:
                H_pred = self.prev_H_img_to_pitch @ H_curr_to_prev
                H_pred = orient_homography_positive_on_pitch(H_pred, bgr.shape)
                if self._is_valid_pitch_homography(H_pred, bgr.shape):
                    H_flow = H_pred
            else:
                flow_broken = True

        # 1B. Direct 32-Keypoint Neural FIFA Pitch Lock (ZERO pan drift, ZERO random SIFT anchor corruption!)
        lmap: np.ndarray | None = None
        used_neural = False
        if self.neural_localizer is not None:
            run_neural = (
                force_reanchor
                or flow_broken
                or H_flow is None
                or self._pending_jump_ctr is not None
                or self.neural_every <= 1
                or (self.frame_counter % self.neural_every == 0)
            )
            if run_neural:
                H_nn, n_inl, reproj_err = self.neural_localizer.predict_homography(bgr)
                if H_nn is not None and self._is_valid_pitch_homography(H_nn, bgr.shape):
                    lmap = extract_white_line_map(bgr, gmask, blur_sigma=1.6)
                    sc_nn, _ = self._score_line_alignment(lmap, H_nn)
                    # Sub-pixel snap onto actual crisp white pitch lines when helpful
                    if sc_nn >= 0.09 and sc_nn < 0.58:
                        H_nn_ecc, sc_nn_ecc = self._refine_with_line_ecc(lmap, H_nn, max_iter=6)
                        if sc_nn_ecc > sc_nn and self._is_valid_pitch_homography(H_nn_ecc, bgr.shape):
                            H_nn, sc_nn = H_nn_ecc, sc_nn_ecc

                    # Geometric acceptance: NEVER reject a 7+ keypoint / <=3.8px neural lock just because players occlude white lines!
                    strong_nn = (n_inl >= 7 and reproj_err <= 3.8) or (n_inl >= 5 and reproj_err <= 2.4 and sc_nn >= 0.04)
                    accept_nn = strong_nn or (sc_nn >= 0.11 and reproj_err <= 6.0)

                    if accept_nn and H_flow is not None and not force_reanchor and not flow_broken:
                        hh, ww = bgr.shape[:2]
                        ctr_px = np.array([ww * 0.5, hh * 0.58, 1.0], dtype=np.float64)
                        p_fl = H_flow @ ctr_px
                        p_nn = H_nn @ ctr_px
                        nn_xy = (float(p_nn[0] / p_nn[2]), float(p_nn[1] / p_nn[2])) if abs(p_nn[2]) > 1e-6 else (52.5, 34.0)
                        fl_xy = (float(p_fl[0] / p_fl[2]), float(p_fl[1] / p_fl[2])) if abs(p_fl[2]) > 1e-6 else nn_xy
                        jump_m = math.hypot(nn_xy[0] - fl_xy[0], nn_xy[1] - fl_xy[1])
                        if jump_m > 22.0:
                            # 2-frame neural consensus unlocks genuine camera cuts/replays immediately while rejecting 1-frame glitches!
                            if (
                                self._pending_jump_ctr is not None
                                and math.hypot(nn_xy[0] - self._pending_jump_ctr[0], nn_xy[1] - self._pending_jump_ctr[1]) <= 14.0
                            ):
                                self._pending_jump_ctr = None
                                self.last_was_jump_cut = True
                                accept_nn = True
                            else:
                                self._pending_jump_ctr = nn_xy
                                accept_nn = False
                        else:
                            self._pending_jump_ctr = None
                            if n_inl <= 5 and not strong_nn:
                                sc_fl, _ = self._score_line_alignment(lmap, H_flow)
                                if sc_fl > sc_nn + 0.06:
                                    accept_nn = False
                    elif accept_nn:
                        self._pending_jump_ctr = None
                        if flow_broken and self.prev_H_img_to_pitch is not None:
                            self.last_was_jump_cut = True

                    if accept_nn:
                        # Report confidence floor >= 0.25 for strong 32-keypoint geometric locks
                        H_est = H_nn
                        score = max(float(sc_nn), 0.28 if strong_nn else 0.12)
                        used_neural = True

        if used_neural and H_est is not None:
            self.prev_gray = gray
            self.prev_H_img_to_pitch = H_est
            self.frames_since_reanchor = 0
            return H_est, score, gmask, (lmap if lmap is not None else np.zeros(bgr.shape[:2], dtype=np.float32))

        H_est = H_flow

        # When 32-keypoint neural localizer is installed, NEVER fall back to legacy single-frame SIFT
        # (which could false-match the opposite half of the pitch during zoomed close-ups / replays!).
        if self.neural_localizer is not None:
            if H_est is None:
                self.prev_gray = gray
                self.prev_H_img_to_pitch = None
                return None, 0.0, gmask, (lmap if lmap is not None else np.zeros(bgr.shape[:2], dtype=np.float32))
            if lmap is None:
                lmap = extract_white_line_map(bgr, gmask, blur_sigma=1.6)
            score_pred, _ = self._score_line_alignment(lmap, H_est)
            self.prev_gray = gray
            self.prev_H_img_to_pitch = H_est
            self.frames_since_reanchor += 1
            # Keep flow-bridged frames alive briefly between neural locks
            return H_est, max(float(score_pred), 0.14 if self.frames_since_reanchor <= 6 else float(score_pred)), gmask, lmap

        # Legacy SIFT + ECC path (only used when pitch_keypoints_yolo.pt is NOT present)
        do_check = (
            H_est is None
            or force_reanchor
            or self.frame_counter % self.ecc_every == 0
            or self.frames_since_reanchor >= self.sift_every
        )
        if lmap is None and do_check:
            lmap = extract_white_line_map(bgr, gmask, blur_sigma=1.6)

        # 2. Check alignment of flow prediction; run SIFT only if lost lock, low score, or periodic re-anchor
        score_pred = 0.50
        if H_est is not None and lmap is not None:
            score_pred, _ = self._score_line_alignment(lmap, H_est)

        need_sift = H_est is None or force_reanchor or (lmap is not None and score_pred < 0.28) or self.frames_since_reanchor >= self.sift_every
        if need_sift:
            if lmap is None:
                lmap = extract_white_line_map(bgr, gmask, blur_sigma=1.6)
            H_sift, inl = self._localize_against_ref_sift(gray, line_map=lmap)
            if H_sift is not None and self._is_valid_pitch_homography(H_sift, bgr.shape):
                sc_sift, _ = self._score_line_alignment(lmap, H_sift)
                if H_est is None or sc_sift > score_pred + 0.02:
                    H_est = H_sift
                    score_pred = sc_sift
                    self.frames_since_reanchor = 0

        if H_est is None:
            self.prev_gray = gray
            return None, 0.0, gmask, (lmap if lmap is not None else np.zeros(bgr.shape[:2], dtype=np.float32))

        # 3. Direct canonical FIFA pitch-line ECC refinement every ecc_every frames or when alignment < 0.48
        if lmap is not None and (self.frame_counter % self.ecc_every == 0 or score_pred < 0.48):
            H_est, score = self._refine_with_line_ecc(lmap, H_est, max_iter=9)
        else:
            score = score_pred

        if not self._is_valid_pitch_homography(H_est, bgr.shape):
            self.prev_gray = gray
            return None, 0.0, gmask, (lmap if lmap is not None else np.zeros(bgr.shape[:2], dtype=np.float32))

        self.prev_gray = gray
        self.prev_H_img_to_pitch = H_est
        self.frames_since_reanchor += 1
        return H_est, score, gmask, (lmap if lmap is not None else np.zeros(bgr.shape[:2], dtype=np.float32))


def smooth_homography_sequence(
    H_list: list[np.ndarray | None],
    frame_shape: tuple[int, int],
    window: int = 9,
) -> list[np.ndarray | None]:
    """Smooth valid contiguous homography segments via Savitzky-Golay filtering of projected control points."""
    h, w = frame_shape[:2]
    ctrl_px = np.array(
        [[w * 0.2, h * 0.3], [w * 0.8, h * 0.3], [w * 0.8, h * 0.75], [w * 0.2, h * 0.75]],
        dtype=np.float32,
    )
    ctrl_h = np.hstack([ctrl_px.astype(np.float64), np.ones((4, 1))])

    out = list(H_list)
    n = len(H_list)
    i = 0
    while i < n:
        if H_list[i] is None:
            i += 1
            continue
        j = i
        while j < n and H_list[j] is not None:
            j += 1
        seg_len = j - i
        if seg_len >= 5:
            win = min(window, seg_len if seg_len % 2 == 1 else seg_len - 1)
            if win >= 5:
                pts_m = np.zeros((seg_len, 4, 2), dtype=np.float64)
                for k in range(seg_len):
                    p = (H_list[i + k] @ ctrl_h.T).T
                    pts_m[k] = p[:, :2] / p[:, 2:3]
                for c in range(4):
                    for d in range(2):
                        pts_m[:, c, d] = savgol_filter(pts_m[:, c, d], win, 2)
                for k in range(seg_len):
                    H_s = cv2.getPerspectiveTransform(ctrl_px, pts_m[k].astype(np.float32)).astype(np.float64)
                    H_s = orient_homography_positive_on_pitch(H_s, frame_shape)
                    out[i + k] = H_s
        i = j
    return out


def draw_pitch_overlay(bgr: np.ndarray, H_img_to_pitch: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
    """Draw projected canonical FIFA 105x68m lines onto a frame for visual calibration verification."""
    vis = bgr.copy()
    H_p2i = np.linalg.inv(H_img_to_pitch)
    mask = render_pitch_line_mask_in_frame(H_p2i, bgr.shape, line_thickness=2)
    vis[mask > 0] = color
    return vis
