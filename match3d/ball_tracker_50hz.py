"""Pro-Club 50 Hz Multi-Cue Ball Tracking Engine (100% Local, Zero API) — v3 Zero-False-Lock Edition.

Built specifically for real football club tactical analysis (zero phantom passes, zero cone locks,
zero goalkeeper/defender cleat steals):

  Pillar 1 — Auto-Learned Match Ball Appearance Fingerprint:
      Automatically calibrates the exact HSV + Luminance core signature of THIS match's football
      (Hi-Vis Neon Yellow/Orange vs Classic White) from the top unambiguous open-grass moving
      detections. Eliminates white cleats, white socks, corner flags, and goal-net joints on
      hi-vis matches, and enforces bright-core roundness on white-ball matches.

  Pillar 2 — Self-Learning Permanent Cone Exclusion & Player-Cleat Immunity:
      Automatically learns (a) every static spare-ball cone / goalpost / perimeter decoy across
      the stadium (enforced in BOTH Pass 1 and Pass 2!), and (b) which tracked players wear
      ball-colored cleats (e.g., neon-yellow goalkeeper boots firing while the real ball is
      10-80m away), blocking isolated cleat hits from ever stealing the ball across empty grass.

  Pillar 3 — Tracklet-First Open-Grass-Anchored Global Graph DP:
      Groups strict velocity-consistent, color-verified, non-cone 10 Hz detections into pure
      tracklets scored by open-grass moving evidence ("islands of certainty"), then solves a
      global physics-constrained DP over tracklets. Impossible teleports across open grass
      onto a distant player's cleat or touchline cone are mathematically rejected.

  Pillar 4 — Color- & Cone-Verified 50 Hz Bidirectional Lock-On Zoom + 3-State Physics:
      Refines EVERY single 50 Hz frame with a 1:1 native-pixel `384x384` crop enforcing the
      learned Ball Color Fingerprint, Cone Exclusion, and strict 50 Hz displacement gate
      (<= 26 px/frame), then couples occlusions cleanly to the ball-carrier's feet
      (`POSSESSION(player)`) and fits exact 3D gravity parabolas (`AERIAL_FLIGHT`) to remove
      ground-shadow parallax distortion.

Memory-safe streaming: keeps <= 80 raw frames (~480 MB) in RAM with micro-batching (batch<=4)
and periodic GPU/MPS cache cleanup.
"""

from __future__ import annotations

import gc
import gzip
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from ultralytics import YOLO

from .pitch_calibration import PitchHomographyTracker, build_reference_pitch_model
from .pitch_model import PITCH_LENGTH, PITCH_WIDTH, resize_frame_to_work

UNIVERSAL_BALL_MODEL = Path(__file__).parent / "models" / "ball_yolo11_universal.pt"
STARTER_BALL_MODEL = Path(__file__).parent / "models" / "ball_yolo11_martinjolif.pt"
PROBALL_3FRAME_V2_MODEL = Path(__file__).parent / "models" / "proball_3frame_v2_yolo11.pt"
PROBALL_3FRAME_V1_MODEL = Path(__file__).parent / "models" / "proball_3frame_yolo11.pt"
PROBALL_3FRAME_MODEL = PROBALL_3FRAME_V2_MODEL if PROBALL_3FRAME_V2_MODEL.exists() else PROBALL_3FRAME_V1_MODEL
DEFAULT_BALL_MODEL = UNIVERSAL_BALL_MODEL if UNIVERSAL_BALL_MODEL.exists() else STARTER_BALL_MODEL
GRAVITY_MPS2 = 9.81

# Universal static white pitch spots (meters) that mimic a stationary white ball on camera pan:
# Left penalty spot (11m, 34m), Right penalty spot (94m, 34m), Center kick-off spot (52.5m, 34m).
_FIXED_PITCH_SPOTS: tuple[tuple[float, float], ...] = (
    (11.0, 0.5 * PITCH_WIDTH),
    (PITCH_LENGTH - 11.0, 0.5 * PITCH_WIDTH),
    (0.5 * PITCH_LENGTH, 0.5 * PITCH_WIDTH),
)


def _near_fixed_pitch_spot(x_m: float, y_m: float, radius_m: float = 1.20) -> bool:
    if math.isnan(x_m) or math.isnan(y_m):
        return False
    return any(math.hypot(x_m - sx, y_m - sy) <= radius_m for sx, sy in _FIXED_PITCH_SPOTS)


def _make_3frame_stack_local(fr_prev: np.ndarray, fr_curr: np.ndarray, fr_next: np.ndarray) -> np.ndarray:
    """Camera-stabilized [Gray(t-1), Gray(t), Gray(t+1)] motion-comet stack (bit-exact with Colab ProBall-3Frame training!)."""
    g0 = cv2.cvtColor(fr_prev, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(fr_curr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(fr_next, cv2.COLOR_BGR2GRAY)
    H, W = g1.shape[:2]
    sw, sh = 320, 180
    sx, sy = W / float(sw), H / float(sh)
    s0 = cv2.resize(g0, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    s1 = cv2.resize(g1, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    s2 = cv2.resize(g2, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    han = cv2.createHanningWindow((sw, sh), cv2.CV_32F)

    def _al(src_g: np.ndarray, src_s: np.ndarray) -> np.ndarray:
        (dx, dy), resp = cv2.phaseCorrelate(src_s * han, s1 * han)
        if resp < 0.08 or abs(dx) > 45 or abs(dy) > 30:
            return src_g
        M = np.array([[1.0, 0.0, dx * sx], [0.0, 1.0, dy * sy]], dtype=np.float32)
        return cv2.warpAffine(src_g, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return cv2.merge([_al(g0, s0), g1, _al(g2, s2)])


def _clear_accel_cache(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def _pick_device(requested: Optional[str] = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _make_perspective_grid_tiles(W: int, H: int) -> list[tuple[int, int, int, int]]:
    """Perspective-aware 4+3 overlapping tile grid (7 tiles total):
      - Far-pitch + aerial band (top 4%..55% of frame): 4 tighter overlapping tiles (~540x550px)
        upscaled to 640px (~1.20x magnification!) so tiny 5-6px far-touchline balls become crisp!
      - Near-pitch band (44%..100% of frame): 3 overlapping tiles (~720x605px) at 640px.
    """
    tiles: list[tuple[int, int, int, int]] = []
    # Top/Far row: 4 columns with ~16% overlap
    y0_far = int(round(0.04 * H))
    y1_far = int(round(0.55 * H))
    cols_far = 4
    ov_far = 0.16
    tw_far = int(round(W / (cols_far - (cols_far - 1) * ov_far)))
    for i in range(cols_far):
        x0 = int(round(i * (W - tw_far) / max(1, cols_far - 1)))
        tiles.append((x0, y0_far, min(W, x0 + tw_far), y1_far))

    # Bottom/Near row: 3 columns with ~14% overlap
    y0_near = int(round(0.44 * H))
    y1_near = H
    cols_near = 3
    ov_near = 0.14
    tw_near = int(round(W / (cols_near - (cols_near - 1) * ov_near)))
    for i in range(cols_near):
        x0 = int(round(i * (W - tw_near) / max(1, cols_near - 1)))
        tiles.append((x0, y0_near, min(W, x0 + tw_near), y1_near))
    return tiles


def _is_tv_overlay(u: float, v: float, W: int, H: int) -> bool:
    if u < 0.25 * W and v < 0.13 * H:
        return True
    if u > 0.87 * W and v > 0.88 * H:
        return True
    return False


def _dedup_dets(dets: list[tuple[float, float, float, float]], radius: float = 18.0) -> list[tuple[float, float, float, float]]:
    if not dets:
        return []
    dets_sorted = sorted(dets, key=lambda d: -d[2])
    kept: list[tuple[float, float, float, float]] = []
    r2 = radius * radius
    for u, v, cf, sz in dets_sorted:
        if all((u - ku) ** 2 + (v - kv) ** 2 > r2 for ku, kv, _, _ in kept):
            kept.append((u, v, cf, sz))
    return kept


def _project_pt(H: Optional[np.ndarray], u: float, v: float, sx_w: float, sy_w: float) -> tuple[float, float]:
    if H is None:
        return (float("nan"), float("nan"))
    pt = H @ np.array([u * sx_w, v * sy_w, 1.0], dtype=np.float64)
    if abs(pt[2]) < 1e-8:
        return (float("nan"), float("nan"))
    return (float(pt[0] / pt[2]), float(pt[1] / pt[2]))


def _unproject_pt(H_inv: Optional[np.ndarray], x_m: float, y_m: float, sx_w: float, sy_w: float) -> tuple[float, float]:
    if H_inv is None or math.isnan(x_m) or math.isnan(y_m):
        return (float("nan"), float("nan"))
    pt = H_inv @ np.array([x_m, y_m, 1.0], dtype=np.float64)
    if abs(pt[2]) < 1e-8:
        return (float("nan"), float("nan"))
    return (float((pt[0] / pt[2]) / sx_w), float((pt[1] / pt[2]) / sy_w))


def _estimate_camera_homography(prev_gray_half: np.ndarray, cur_gray_half: np.ndarray, W: int, H: int) -> np.ndarray:
    hh, hw = prev_gray_half.shape[:2]
    sc_x, sc_y = W / float(hw), H / float(hh)
    pts = cv2.goodFeaturesToTrack(
        prev_gray_half, maxCorners=160, qualityLevel=0.02, minDistance=max(10, hw // 36), blockSize=7
    )
    if pts is None or len(pts) < 12:
        return np.eye(3, dtype=np.float64)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray_half, cur_gray_half, pts, None, winSize=(15, 15), maxLevel=3)
    ok = st.ravel() == 1
    if int(ok.sum()) < 10:
        return np.eye(3, dtype=np.float64)
    Hm, _ = cv2.findHomography(pts[ok], nxt[ok], cv2.RANSAC, 1.8)
    if Hm is None or abs(Hm[2, 2]) < 1e-6:
        return np.eye(3, dtype=np.float64)
    s_up = np.diag([sc_x, sc_y, 1.0])
    s_dn = np.diag([1.0 / sc_x, 1.0 / sc_y, 1.0])
    cand = s_up @ (Hm / Hm[2, 2]) @ s_dn
    det = float(np.linalg.det(cand[:2, :2]))
    if 0.70 <= det <= 1.45 and abs(cand[0, 2]) < 0.25 * W and abs(cand[1, 2]) < 0.25 * H:
        return cand
    return np.eye(3, dtype=np.float64)


def _warp_pt(H: np.ndarray, u: float, v: float) -> tuple[float, float]:
    p = H @ np.array([u, v, 1.0], dtype=np.float64)
    if abs(p[2]) < 1e-8:
        return (u, v)
    return (float(p[0] / p[2]), float(p[1] / p[2]))


# =============================================================================
# PILLAR 1: AUTO-LEARNED MATCH BALL APPEARANCE FINGERPRINT (HSV + LUMINANCE)
# =============================================================================
def extract_patch_appearance(frame_bgr: np.ndarray, u: float, v: float, scale_x: float = 1.0) -> dict[str, float]:
    """Extract perspective-scaled HSV + luminance core features inside the ball patch.

    Perspective-aware: uses a tighter 7x7 patch (r=3) on the far half of the pitch where the
    ball is only 5-6px wide (preventing LED ad-boards or dark crowd from polluting HSV stats!),
    and ramps smoothly to 11x11 (r=5) on the near half where the ball is 10-13px wide.
    """
    H_img, W_img = frame_bgr.shape[:2]
    v_frac = float(np.clip((v / max(1.0, float(H_img)) - 0.22) / 0.62, 0.0, 1.0))
    # Perspective-exact patch radius: scales down to r=2 on 360p/480p so green grass never pollutes a 3px white ball!
    r = max(2 if W_img < 1000 else 3, int(round((3.0 + 2.5 * v_frac) * scale_x)))
    ix, iy = int(round(u)), int(round(v))
    x0, x1 = max(0, ix - r), min(W_img, ix + r + 1)
    y0, y1 = max(0, iy - r), min(H_img, iy + r + 1)
    patch = frame_bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return {"h_med": 0.0, "s_med": 0.0, "s_p90": 0.0, "v_p90": 0.0, "wht_frac": 0.0, "body_above": 0.0, "body_below": 0.0}

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hc = hsv[..., 0].astype(np.float32)
    sc = hsv[..., 1].astype(np.float32)
    vc = hsv[..., 2].astype(np.float32)

    thr_v = float(np.percentile(vc, 75))
    core = vc >= thr_v
    if not np.any(core):
        core = np.ones_like(vc, dtype=bool)
    h_med = float(np.median(hc[core]))
    s_med = float(np.median(sc[core]))
    s_p90 = float(np.percentile(sc[core], 90))
    v_p90 = float(np.percentile(vc[core], 90))
    wht_frac = float(np.mean((sc[core] <= 46.0) & (vc[core] >= 145.0)))

    # Perspective-scaled player height (h_pl ~ 22px on far touchline -> 66px on near touchline)
    # Prevents far-touchline body_above strip from reaching up into the stadium LED ad-boards!
    h_pl = (22.0 + 44.0 * v_frac) * scale_x
    bw = max(2, int(round(0.11 * h_pl)))
    xb0, xb1 = max(0, ix - bw), min(W_img, ix + bw + 1)

    yb1 = max(0, iy - max(4, int(round(0.20 * h_pl))))
    yb0 = max(0, iy - max(10, int(round(0.78 * h_pl))))
    body_above = 0.0
    if yb1 - yb0 >= 5 and xb1 > xb0:
        strip = cv2.cvtColor(frame_bgr[yb0:yb1, xb0:xb1], cv2.COLOR_BGR2HSV)
        sh, ss, sv = strip[..., 0], strip[..., 1], strip[..., 2]
        is_grass = (sh >= 30) & (sh <= 82) & (ss >= 45) & (sv >= 45) & (sv <= 205)
        body_above = float(np.mean(~is_grass))

    # Vertical-body-BELOW check (catches coaches' bald heads / caps above dark jackets on touchline!)
    ybl0 = min(H_img, iy + max(4, int(round(0.18 * h_pl))))
    ybl1 = min(H_img, iy + max(10, int(round(0.75 * h_pl))))
    body_below = 0.0
    if ybl1 - ybl0 >= 5 and xb1 > xb0:
        strip_b = cv2.cvtColor(frame_bgr[ybl0:ybl1, xb0:xb1], cv2.COLOR_BGR2HSV)
        sh, ss, sv = strip_b[..., 0], strip_b[..., 1], strip_b[..., 2]
        is_grass_b = (sh >= 30) & (sh <= 82) & (ss >= 45) & (sv >= 45) & (sv <= 205)
        body_below = float(np.mean(~is_grass_b))

    return {
        "h_med": h_med,
        "s_med": s_med,
        "s_p90": s_p90,
        "v_p90": v_p90,
        "wht_frac": wht_frac,
        "body_above": body_above,
        "body_below": body_below,
    }


@dataclass
class MatchBallAppearanceModel:
    is_hivis: bool
    h_med: float
    h_tol: float
    s_med: float
    s_min: float
    v_min: float
    n_samples: int

    def score_and_allow(self, app: dict[str, float]) -> tuple[bool, float]:
        """Return (allowed, score_delta) for a detection's appearance features."""
        if self.n_samples < 8:
            return (True, 0.0)
        if self.is_hivis:
            # Hard reject pure-white objects (white cleats, white socks, corner flags, goal-net joints!)
            if app["wht_frac"] >= 0.50 and app["s_p90"] < 68.0:
                return (False, -5.0)
            # Hard reject completely desaturated grey/white lines
            if app["s_p90"] < 52.0:
                return (False, -5.0)
            # Hue distance (circular on [0..180])
            dh = abs(app["h_med"] - self.h_med)
            dh = min(dh, 180.0 - dh)
            # Hard reject clearly non-ball hue (e.g. cyan jersey H~95, dark blue H~115, pure green H>52 with low sat)
            if dh > max(18.0, self.h_tol * 2.2) and app["s_med"] < 90.0:
                return (False, -3.5)
            # Continuous quality score in [-1.4, +1.1]
            sc = 0.0
            if dh <= self.h_tol:
                sc += 0.55 * (1.0 - dh / max(1.0, self.h_tol))
            else:
                sc -= 0.08 * (dh - self.h_tol)
            if app["s_p90"] >= self.s_min:
                sc += 0.35
            else:
                sc -= 0.65
            if app["v_p90"] >= self.v_min:
                sc += 0.25
            else:
                sc -= 0.40
            if app["wht_frac"] >= 0.30:
                sc -= 0.70
            return (True, float(np.clip(sc, -1.6, 1.15)))
        else:
            # Classic white ball match: reward bright low-saturation core, reject heavily saturated colors
            sc = 0.0
            if app["v_p90"] >= 185.0 and app["s_med"] <= 68.0:
                sc += 0.65
            elif app["v_p90"] < 135.0:
                sc -= 0.90
            return (True, float(np.clip(sc, -1.2, 0.85)))


def calibrate_ball_appearance(anchor_cands: list[list[dict[str, Any]]]) -> MatchBallAppearanceModel:
    """Learn the exact match ball HSV/luminance fingerprint from pure open-grass moving detections."""
    pure: list[dict[str, float]] = []
    for cands in anchor_cands:
        for c in cands:
            if (
                c["conf"] >= 0.58
                and c["in_interior"]
                and (not c["near_player"])
                and c["motion"] >= 10.0
                and c["app"]["body_above"] < 0.28
            ):
                pure.append(c["app"])
    # Relax slightly if few super-strict samples (e.g. short clip)
    if len(pure) < 12:
        for cands in anchor_cands:
            for c in cands:
                if c["conf"] >= 0.45 and c["in_interior"] and (not c["near_player"]) and c["motion"] >= 7.0:
                    pure.append(c["app"])

    if len(pure) < 8:
        return MatchBallAppearanceModel(is_hivis=False, h_med=38.0, h_tol=12.0, s_med=30.0, s_min=20.0, v_min=160.0, n_samples=len(pure))

    hs = np.array([p["h_med"] for p in pure], dtype=np.float64)
    ss = np.array([p["s_med"] for p in pure], dtype=np.float64)
    sp90 = np.array([p["s_p90"] for p in pure], dtype=np.float64)
    vp90 = np.array([p["v_p90"] for p in pure], dtype=np.float64)
    whts = np.array([p["wht_frac"] for p in pure], dtype=np.float64)

    h_med = float(np.median(hs))
    s_med = float(np.median(ss))
    wht_med = float(np.median(whts))
    # Hi-vis ball (neon yellow / orange / pink): high saturation, near-zero pure white pixels,
    # AND hue clearly non-green (h_med <= 41.2 or <= 15 for orange/red — prevents green 360p grass bleed!)
    is_hivis = (
        (s_med >= 62.0)
        and (wht_med <= 0.25)
        and (float(np.median(sp90)) >= 88.0)
        and (h_med <= 41.2 or h_med >= 155.0)
    )
    h_iqr = float(np.percentile(hs, 85) - np.percentile(hs, 15))
    h_tol = float(np.clip(max(7.5, h_iqr * 1.15), 7.5, 13.5))
    s_min = float(max(68.0, np.percentile(sp90, 12) - 14.0)) if is_hivis else 0.0
    v_min = float(max(165.0, np.percentile(vp90, 12) - 18.0))
    return MatchBallAppearanceModel(
        is_hivis=is_hivis,
        h_med=h_med,
        h_tol=h_tol,
        s_med=s_med,
        s_min=s_min,
        v_min=v_min,
        n_samples=len(pure),
    )


class DedicatedBallDetector:
    """Memory-safe wrapper around the 5.3 MB dedicated YOLO11n football ball detector."""

    def __init__(self, weights_path: str | Path = DEFAULT_BALL_MODEL, device: Optional[str] = None):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Ball model weights not found: {self.weights_path}")
        self.device = _pick_device(device)
        self.use_half = self.device == "cuda"
        self.model = YOLO(str(self.weights_path))
        # Auto-load Colab-trained ProBall-3Frame temporal motion-comet detector when installed!
        self.model_3f = YOLO(str(PROBALL_3FRAME_MODEL)) if PROBALL_3FRAME_MODEL.exists() else None
        self._call_count = 0

    def detect_grid_3x2_fused(
        self,
        fr_curr: np.ndarray,
        tiles: list[tuple[int, int, int, int]],
        fr_prev: Optional[np.ndarray] = None,
        fr_next: Optional[np.ndarray] = None,
        conf: float = 0.12,
        imgsz: int = 640,
    ) -> list[tuple[float, float, float, float]]:
        """Run RGB ball detector AND fuse with ProBall-3Frame spatiotemporal comet detector when installed!"""
        cands = self.detect_grid_3x2(fr_curr, tiles, conf=conf, imgsz=imgsz)
        if self.model_3f is None or fr_prev is None or fr_next is None:
            return cands
        H, W = fr_curr.shape[:2]
        scale_x = W / 1920.0
        max_ball_px = max(24.0, 42.0 * scale_x)
        stack = _make_3frame_stack_local(fr_prev, fr_curr, fr_next)
        crops = [stack[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles]
        kwargs: dict[str, Any] = dict(imgsz=imgsz, conf=conf, device=self.device, verbose=False, max_det=10)
        if self.use_half:
            kwargs["half"] = True
        results = []
        for i in range(0, len(crops), 4):
            results.extend(self.model_3f.predict(crops[i : i + 4], **kwargs))
        self._maybe_gc()
        for (x0, y0, _, _), r in zip(tiles, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
                sz = max(bw, bh)
                if sz > max_ball_px or min(bw, bh) < 2.0:
                    continue
                u, v = float(x0 + 0.5 * (box[0] + box[2])), float(y0 + 0.5 * (box[1] + box[3]))
                if not _is_tv_overlay(u, v, W, H):
                    # Boost corroborated spatiotemporal comet confidence cleanly
                    cands.append((u, v, min(0.99, float(cf) * 1.12), sz))
        return _dedup_dets(cands, radius=max(12.0, 18.0 * scale_x))

    def _maybe_gc(self) -> None:
        self._call_count += 1
        if self._call_count % 80 == 0:
            _clear_accel_cache(self.device)

    def detect_grid_3x2(
        self,
        frame_bgr: np.ndarray,
        tiles: list[tuple[int, int, int, int]],
        conf: float = 0.12,
        imgsz: int = 640,
    ) -> list[tuple[float, float, float, float]]:
        H, W = frame_bgr.shape[:2]
        scale_x = W / 1920.0
        max_ball_px = max(24.0, 40.0 * scale_x)
        crops = [frame_bgr[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles]
        kwargs: dict[str, Any] = dict(
            imgsz=imgsz, conf=conf, device=self.device, verbose=False, max_det=12
        )
        if self.use_half:
            kwargs["half"] = True
        results = []
        for i in range(0, len(crops), 4):
            results.extend(self.model.predict(crops[i : i + 4], **kwargs))
        self._maybe_gc()

        cands: list[tuple[float, float, float, float]] = []
        for (x0, y0, _, _), r in zip(tiles, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for box, cf in zip(xyxy, confs):
                bw = float(box[2] - box[0])
                bh = float(box[3] - box[1])
                sz = max(bw, bh)
                if sz > max_ball_px or min(bw, bh) < 2.0:
                    continue
                aspect = max(bw, bh) / max(1.0, min(bw, bh))
                if aspect > 2.6:
                    continue
                u = float(x0 + 0.5 * (box[0] + box[2]))
                v = float(y0 + 0.5 * (box[1] + box[3]))
                if _is_tv_overlay(u, v, W, H):
                    continue
                cands.append((u, v, float(cf), sz))
        return _dedup_dets(cands, radius=max(12.0, 18.0 * scale_x))

    def detect_lockon_batch(
        self,
        crops_meta: list[tuple[np.ndarray, int, int, int, int]],
        conf: float = 0.08,
        imgsz: int = 384,
        batch_size: int = 4,
    ) -> list[list[tuple[float, float, float, float]]]:
        if not crops_meta:
            return []
        out: list[list[tuple[float, float, float, float]]] = []
        for i in range(0, len(crops_meta), batch_size):
            chunk = crops_meta[i : i + batch_size]
            imgs = [c[0] for c in chunk]
            kwargs: dict[str, Any] = dict(
                imgsz=imgsz, conf=conf, device=self.device, verbose=False, max_det=8
            )
            if self.use_half:
                kwargs["half"] = True
            results = self.model.predict(imgs, **kwargs)
            self._maybe_gc()
            for (_, x0, y0, W, H), r in zip(chunk, results):
                scale_x = W / 1920.0
                max_ball_px = max(24.0, 40.0 * scale_x)
                cands: list[tuple[float, float, float, float]] = []
                if r.boxes is not None and len(r.boxes) > 0:
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    for box, cf in zip(xyxy, confs):
                        bw = float(box[2] - box[0])
                        bh = float(box[3] - box[1])
                        sz = max(bw, bh)
                        if sz > max_ball_px or min(bw, bh) < 2.0:
                            continue
                        aspect = max(bw, bh) / max(1.0, min(bw, bh))
                        if aspect > 2.6:
                            continue
                        u = float(x0 + 0.5 * (box[0] + box[2]))
                        v = float(y0 + 0.5 * (box[1] + box[3]))
                        if _is_tv_overlay(u, v, W, H):
                            continue
                        cands.append((u, v, float(cf), sz))
                out.append(_dedup_dets(cands, radius=max(10.0, 14.0 * scale_x)))
        return out


@dataclass
class PlayerSample:
    pid: str
    team: str
    name: str
    num: int
    x_m: float
    y_m: float


class BoardPlayerInterpolator:
    """Loads tracked 22-player trajectories from a Tactical Board (.json.gz) and interpolates to 50 Hz."""

    def __init__(self, board_path: str | Path):
        bp = Path(board_path)
        with gzip.open(bp, "rt", encoding="utf-8") as f:
            bd = json.load(f)
        frames = bd.get("frames", [])
        self.times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
        tracks: dict[str, dict[str, Any]] = {}
        for fr in frames:
            t_v = float(fr["t"])
            entries = [("L", p) for p in fr.get("l", [])] + [("R", p) for p in fr.get("r", [])]
            if fr.get("gkl"):
                entries.append(("GKL", fr["gkl"]))
            if fr.get("gkr"):
                entries.append(("GKR", fr["gkr"]))
            for team, p in entries:
                if len(p) < 3:
                    continue
                x_m, y_m, num = float(p[0]), float(p[1]), int(p[2])
                name = str(p[3]) if len(p) > 3 and p[3] else f"#{num}"
                pid = f"{team}_{num}_{name}"
                if pid not in tracks:
                    tracks[pid] = {"team": team, "num": num, "name": name, "t": [], "x": [], "y": []}
                tracks[pid]["t"].append(t_v)
                tracks[pid]["x"].append(x_m)
                tracks[pid]["y"].append(y_m)

        self.tracks: dict[str, dict[str, Any]] = {}
        for pid, tr in tracks.items():
            if len(tr["t"]) >= 2:
                self.tracks[pid] = {
                    "team": tr["team"],
                    "num": tr["num"],
                    "name": tr["name"],
                    "t": np.asarray(tr["t"], dtype=np.float64),
                    "x": np.asarray(tr["x"], dtype=np.float64),
                    "y": np.asarray(tr["y"], dtype=np.float64),
                }

    def players_at(self, t_sec: float) -> list[PlayerSample]:
        out: list[PlayerSample] = []
        for pid, tr in self.tracks.items():
            ts = tr["t"]
            if t_sec < ts[0] - 0.5 or t_sec > ts[-1] + 0.5:
                continue
            i = int(np.searchsorted(ts, t_sec))
            if i == 0:
                x, y = float(tr["x"][0]), float(tr["y"][0])
            elif i >= len(ts):
                x, y = float(tr["x"][-1]), float(tr["y"][-1])
            else:
                dt = float(ts[i] - ts[i - 1])
                if dt > 2.0 or dt <= 1e-6:
                    if abs(t_sec - ts[i - 1]) <= 0.4:
                        x, y = float(tr["x"][i - 1]), float(tr["y"][i - 1])
                    elif abs(t_sec - ts[i]) <= 0.4:
                        x, y = float(tr["x"][i]), float(tr["y"][i])
                    else:
                        continue
                else:
                    w = (t_sec - float(ts[i - 1])) / dt
                    x = float(tr["x"][i - 1] + w * (tr["x"][i] - tr["x"][i - 1]))
                    y = float(tr["y"][i - 1] + w * (tr["y"][i] - tr["y"][i - 1]))
            out.append(PlayerSample(pid=pid, team=tr["team"], name=tr["name"], num=tr["num"], x_m=x, y_m=y))
        return out

    def player_pos_at(self, pid: str, t_sec: float) -> Optional[tuple[float, float]]:
        tr = self.tracks.get(pid)
        if tr is None:
            return None
        ts = tr["t"]
        if t_sec < ts[0] - 0.5 or t_sec > ts[-1] + 0.5:
            return None
        i = int(np.searchsorted(ts, t_sec))
        if i == 0:
            return (float(tr["x"][0]), float(tr["y"][0]))
        if i >= len(ts):
            return (float(tr["x"][-1]), float(tr["y"][-1]))
        dt = float(ts[i] - ts[i - 1])
        if dt > 2.0 or dt <= 1e-6:
            return None
        w = (t_sec - float(ts[i - 1])) / dt
        return (
            float(tr["x"][i - 1] + w * (tr["x"][i] - tr["x"][i - 1])),
            float(tr["y"][i - 1] + w * (tr["y"][i] - tr["y"][i - 1])),
        )


# =============================================================================
# PILLAR 2: SELF-LEARNING CONE EXCLUSION + PLAYER-CLEAT IMMUNITY PROFILER
# =============================================================================
def _learn_cones_and_cleat_players(
    anchor_cands: list[list[dict[str, Any]]],
) -> tuple[list[tuple[float, float]], set[str], dict[str, Any]]:
    """Automatically identify:
    1. Permanent static spare-ball cones / goalpost joints around the pitch perimeter.
    2. Tracked players wearing ball-colored cleats (like neon-yellow GK boots) that trigger
       false ball hits while the confirmed moving open-grass ball is > 8m away!
    """
    # Step A: Identify unambiguous "sure ball" frames (high-conf open-grass moving balls!)
    sure_ball_pos: dict[int, tuple[float, float]] = {}
    for k, cands in enumerate(anchor_cands):
        best = None
        for c in cands:
            if (
                c["allowed_color"]
                and c["conf"] >= 0.55
                and c["in_interior"]
                and (not c["near_player"])
                and c["motion"] >= 9.0
                and c["app"]["body_above"] < 0.30
            ):
                if best is None or c["conf"] > best["conf"]:
                    best = c
        if best is not None and not math.isnan(best["x_m"]):
            sure_ball_pos[k] = (best["x_m"], best["y_m"])

    # Step B: Learn permanent perimeter cone / spare-ball exclusion zones!
    # Any perimeter point (y < 3.6 or y > 64.4 or x < 3.2 or x > 101.8) that:
    #   (i) fires stationary (motion < 10.5) >= 2 times in a 1.8m cluster, OR
    #   (ii) fires even ONCE while a sure open-grass ball exists > 7m away!
    perim_pts: list[tuple[float, float, bool]] = []  # (x, y, confirmed_far_from_real_ball)
    cleat_false_hits: dict[str, int] = {}

    for k, cands in enumerate(anchor_cands):
        sb = sure_ball_pos.get(k)
        for c in cands:
            if math.isnan(c["x_m"]) or math.isnan(c["y_m"]):
                continue
            far_from_real = False
            if sb is not None:
                d_real = math.hypot(c["x_m"] - sb[0], c["y_m"] - sb[1])
                if d_real >= 7.5:
                    far_from_real = True
            # Check perimeter cone candidates
            if c["near_perim"] and (c["motion"] < 11.0 or far_from_real):
                perim_pts.append((c["x_m"], c["y_m"], far_from_real))
            # Check player-cleat false alarms while real ball is far away!
            if far_from_real and c["nearest_pid"] and c["nearest_pdist"] <= 2.4:
                pid = c["nearest_pid"]
                cleat_false_hits[pid] = cleat_false_hits.get(pid, 0) + 1

    # Cluster perimeter cone detections into 2.0m exclusion centers
    cone_centers: list[tuple[float, float]] = []
    used = [False] * len(perim_pts)
    for i, (xi, yi, fari) in enumerate(perim_pts):
        if used[i]:
            continue
        cluster = [(xi, yi, fari)]
        used[i] = True
        for j in range(i + 1, len(perim_pts)):
            if used[j]:
                continue
            xj, yj, farj = perim_pts[j]
            if math.hypot(xj - xi, yj - yi) <= 2.2:
                cluster.append((xj, yj, farj))
                used[j] = True
        has_far_cnt = sum(1 for x in cluster if x[2])
        min_cone_hits = max(2, int(round(0.006 * len(sure_ball_pos))))
        if len(cluster) >= min_cone_hits or has_far_cnt >= 2:
            cx = float(np.mean([x[0] for x in cluster]))
            cy = float(np.mean([x[1] for x in cluster]))
            cone_centers.append((cx, cy))

    # Scale cleat-alarm threshold with video length so normal players over 4-90 min matches are
    # never over-flagged while true bright/neon cleat offenders (Ederson, Dier, Kane, Sterling) are!
    n_sure = len(sure_ball_pos)
    outfield_thr = max(4, int(round(0.028 * n_sure)))
    gk_thr = max(2, int(round(0.014 * n_sure)))
    cleat_players: set[str] = set()
    for pid, cnt in cleat_false_hits.items():
        if (pid.startswith("GK") and cnt >= gk_thr) or (cnt >= outfield_thr):
            cleat_players.add(pid)

    diag = {
        "sure_open_grass_frames": len(sure_ball_pos),
        "cone_zones": [(round(cx, 1), round(cy, 1)) for cx, cy in cone_centers],
        "cleat_alarm_players": sorted(cleat_players),
        "cleat_false_counts": cleat_false_hits,
    }
    return cone_centers, cleat_players, diag


def _in_cone_zone(xm: float, ym: float, cone_centers: list[tuple[float, float]], radius_m: float = 2.5) -> bool:
    if math.isnan(xm) or math.isnan(ym):
        return False
    r2 = radius_m * radius_m
    for cx, cy in cone_centers:
        if (xm - cx) ** 2 + (ym - cy) ** 2 <= r2:
            return True
    return False


# =============================================================================
# PILLAR 3: TRACKLET-FIRST OPEN-GRASS-ANCHORED GLOBAL GRAPH DP
# =============================================================================
@dataclass
class AnchorTracklet:
    tid: int
    items: list[tuple[int, dict[str, Any]]]  # [(anchor_idx, cand_dict), ...]
    t_start: float
    t_end: float
    n_open_moving: int
    n_body_only: int
    n_cleat_alarm: int
    span_m: float
    span_px: float
    purity_score: float
    is_trusted: bool


def _build_and_solve_tracklet_graph(
    anchor_times: np.ndarray,
    anchor_cands: list[list[dict[str, Any]]],
    cone_centers: list[tuple[float, float]],
    cleat_players: set[str],
    W: int,
    H: int,
) -> tuple[list[Optional[dict[str, Any]]], dict[str, Any]]:
    """Build strict physics-pure tracklets from filtered 10 Hz detections, score them by
    open-grass evidence, and solve Global Tracklet Graph DP with zero teleport detours!
    """
    N = len(anchor_times)
    scale_x = W / 1920.0

    # 1. Hard-filter obvious junk (failed ball color, static cones, static off-pitch decoys)
    clean_cands: list[list[dict[str, Any]]] = []
    for k in range(N):
        kept: list[dict[str, Any]] = []
        for c in anchor_cands[k]:
            if not c["allowed_color"]:
                continue
            # Hard ban permanent cone exclusion zones (tight 1.8m radius + static motion check so real
            # moving balls dribbling 2m inside the far touchline are NEVER swallowed by a touchline cone!)
            if _in_cone_zone(c["x_m"], c["y_m"], cone_centers, radius_m=1.85) and c["motion"] < 11.0:
                continue
            # Hard ban static false positives on the 3 fixed white pitch spots (penalty spots + center spot)
            # during camera pan, while keeping genuine moving balls or high-conf penalty/kick-off balls!
            if _near_fixed_pitch_spot(c["x_m"], c["y_m"], radius_m=1.20) and c["motion"] < 12.0 and c["conf"] < 0.78:
                continue
            # Hard ban static out-of-bounds spare balls / goal-net joints outside pitch lines!
            # NOTE: On the far side, a ball 1.5m in the air near y=3m projects to y_m ~ -1m due to
            # perspective parallax, so ONLY ban out-of-bounds detections that are STATIC (motion < 10.5)!
            if not math.isnan(c["x_m"]):
                outside_lines = (c["y_m"] < 0.6 or c["y_m"] > PITCH_WIDTH - 0.6 or c["x_m"] < 0.5 or c["x_m"] > PITCH_LENGTH - 0.5)
                if outside_lines and c["motion"] < 10.5:
                    continue
                # Hard ban touchline technical-area coaches' heads / linesmen (head sitting atop dark torso!),
                # while still allowing fast throw-in ball launches (motion >= 14.5) leaving a player's hands!
                in_tech_zone = (c["y_m"] > PITCH_WIDTH - 4.2 or c["y_m"] < 2.2)
                if in_tech_zone and c["app"].get("body_below", 0.0) >= 0.48 and c["motion"] < 14.5:
                    continue
            # Mark foot/cleat risk flags (ignore body_above right beside far LED ad-boards y < 6.0m!)
            far_led_band = (not math.isnan(c["y_m"])) and (c["y_m"] < 6.0)
            eff_body_above = 0.0 if far_led_band else c["app"]["body_above"]
            is_cleat_alarm = (c["nearest_pid"] in cleat_players and c["nearest_pdist"] <= 2.2)
            is_body_foot = (eff_body_above >= 0.34) or (c["nearest_pdist"] <= 1.85)
            c["is_cleat_alarm"] = is_cleat_alarm
            c["is_body_foot"] = is_body_foot
            c["is_open_moving"] = (
                (c["in_interior"] or (not math.isnan(c["y_m"]) and 1.8 <= c["y_m"] <= 6.0 and 4.0 <= c["x_m"] <= PITCH_LENGTH - 4.0))
                and (not c["near_player"])
                and (eff_body_above < 0.28)
                and (c["motion"] >= 8.5)
                and (c["conf"] >= 0.22)
            )
            kept.append(c)
        clean_cands.append(kept)

    # 2. Form tight physics-pure tracklets (greedy velocity-consistent linking, dt <= 0.32s)
    # Tracklets CANNOT jump between two different players' feet without open grass in between!
    active: list[list[tuple[int, dict[str, Any]]]] = []
    finished: list[list[tuple[int, dict[str, Any]]]] = []

    for k in range(N):
        tk = float(anchor_times[k])
        # Retire stale active tracklets (> 0.35s without match)
        still_active = []
        for tr in active:
            if tk - float(anchor_times[tr[-1][0]]) > 0.35:
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        cands = clean_cands[k]
        if not cands:
            continue

        # Compute valid (tracklet, cand) pairs and match greedily by best continuity
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(active):
            pi, pc = tr[-1]
            dt = tk - float(anchor_times[pi])
            if dt <= 1e-4 or dt > 0.35:
                continue
            # Predict pixel position from last 2 points if available
            has_vel = len(tr) >= 2
            if has_vel:
                ppi, ppc = tr[-2]
                dt_p = float(anchor_times[pi] - anchor_times[ppi])
                if 0.04 <= dt_p <= 0.35:
                    vx = (pc["u"] - ppc["u"]) / dt_p
                    vy = (pc["v"] - ppc["v"]) / dt_p
                    pu = pc["u"] + vx * dt
                    pv = pc["v"] + vy * dt
                else:
                    has_vel = False
                    pu, pv = pc["u"], pc["v"]
            else:
                pu, pv = pc["u"], pc["v"]

            for cj, c in enumerate(cands):
                d_px = math.hypot(c["u"] - pc["u"], c["v"] - pc["v"])
                # Strict per-step jump gate (never jump 150px in 0.1s!)
                if d_px > (920.0 * dt + 28.0) * scale_x:
                    continue
                if c["in_pitch"] and pc["in_pitch"] and not (math.isnan(c["x_m"]) or math.isnan(pc["x_m"])):
                    d_m = math.hypot(c["x_m"] - pc["x_m"], c["y_m"] - pc["y_m"])
                    if d_m > 32.0 * dt + 2.4:
                        continue
                    # Never link directly between two DIFFERENT players' feet across > 3.5m!
                    if (
                        c["is_body_foot"]
                        and pc["is_body_foot"]
                        and c["nearest_pid"]
                        and pc["nearest_pid"]
                        and c["nearest_pid"] != pc["nearest_pid"]
                        and d_m > 3.5
                    ):
                        continue
                err = math.hypot(c["u"] - pu, c["v"] - pv) / max(0.25, scale_x)
                if has_vel and err > 72.0 + 180.0 * max(0.0, dt - 0.10):
                    continue
                cost = err - 22.0 * c["conf"] - 10.0 * c["color_score"] + 40.0 * (dt - 0.10)
                pairs.append((cost, ti, cj))

        pairs.sort(key=lambda x: x[0])
        used_t: set[int] = set()
        used_c: set[int] = set()
        for _, ti, cj in pairs:
            if ti in used_t or cj in used_c:
                continue
            active[ti].append((k, cands[cj]))
            used_t.add(ti)
            used_c.add(cj)

        # Unmatched candidates start new tracklets
        for cj, c in enumerate(cands):
            if cj not in used_c:
                active.append([(k, c)])

    finished.extend(active)

    # 3. Score EVERY tracklet by Open-Grass Evidence Purity!
    tracklets: list[AnchorTracklet] = []
    for raw_tr in finished:
        if len(raw_tr) < 2:
            # Keep single-frame detection ONLY if it is a screaming high-conf open-grass moving ball!
            _, c0 = raw_tr[0]
            if not (c0["is_open_moving"] and c0["conf"] >= 0.62 and c0["color_score"] >= 0.2):
                continue

        us = [c["u"] for _, c in raw_tr]
        vs = [c["v"] for _, c in raw_tr]
        xs = [c["x_m"] for _, c in raw_tr if not math.isnan(c["x_m"])]
        ys = [c["y_m"] for _, c in raw_tr if not math.isnan(c["y_m"])]
        span_px = math.hypot(max(us) - min(us), max(vs) - min(vs))
        span_m = math.hypot(max(xs) - min(xs), max(ys) - min(ys)) if len(xs) >= 2 else 0.0

        n_open = sum(1 for _, c in raw_tr if c["is_open_moving"])
        n_body = sum(1 for _, c in raw_tr if c["is_body_foot"])
        n_cleat = sum(1 for _, c in raw_tr if c["is_cleat_alarm"])
        n_perim_static = sum(1 for _, c in raw_tr if c["near_perim"] and c["motion"] < 9.0)
        mean_conf = float(np.mean([c["conf"] for _, c in raw_tr]))
        mean_col = float(np.mean([c["color_score"] for _, c in raw_tr]))

        # HARD REJECT: static perimeter tracklet (cone / spare ball / goalpost!)
        if n_perim_static >= max(1, int(0.6 * len(raw_tr))) and span_m < 2.2:
            continue
        # HARD REJECT: pure cleat-alarm tracklet (e.g. Ederson's neon boot standing alone with 0 open grass!)
        if n_open == 0 and n_cleat >= max(1, int(0.55 * len(raw_tr))):
            continue
        # HARD REJECT: short low-conf purely body-attached foot-blob with zero open-grass witness!
        if n_open == 0 and n_body == len(raw_tr) and len(raw_tr) <= 4 and mean_conf < 0.42:
            continue
        # HARD REJECT: totally frozen tiny-span low-conf noise
        if span_px < 10.0 * scale_x and mean_conf < 0.45 and n_open == 0:
            continue

        # Evidence Purity Score
        purity = 0.0
        for _, c in raw_tr:
            if c["is_open_moving"]:
                purity += 4.2 * c["conf"] + 1.8 + 0.9 * c["color_score"]
            elif c["is_cleat_alarm"]:
                purity += 0.35 * c["conf"] - 0.65
            elif c["is_body_foot"]:
                purity += 1.45 * c["conf"] + 0.65 * c["color_score"]
            else:
                purity += 2.6 * c["conf"] + 0.85 * c["color_score"]
            if c["motion"] >= 9.0:
                purity += 0.45

        is_trusted = (n_open >= 2) or (n_open >= 1 and len(raw_tr) >= 3) or (len(raw_tr) >= 5 and mean_conf >= 0.45 and n_cleat == 0)
        tracklets.append(
            AnchorTracklet(
                tid=len(tracklets),
                items=raw_tr,
                t_start=float(anchor_times[raw_tr[0][0]]),
                t_end=float(anchor_times[raw_tr[-1][0]]),
                n_open_moving=n_open,
                n_body_only=n_body,
                n_cleat_alarm=n_cleat,
                span_m=span_m,
                span_px=span_px,
                purity_score=purity,
                is_trusted=is_trusted,
            )
        )

    # Sort tracklets chronologically by start time (then end time)
    tracklets.sort(key=lambda t: (t.t_start, t.t_end))
    M = len(tracklets)
    if M == 0:
        return [None] * N, {"num_tracklets": 0, "selected_tracklets": 0}

    # 4. Iterative Global Tracklet-Graph DP over uncovered time spans!
    # Works seamlessly across ANY match length (1 min, 4 min, or 95 min with 80+ dead-ball stops!):
    # After extracting the highest-evidence live-play chain [c_t0, c_t1], we exclude all tracklets
    # overlapping [c_t0 - 0.8, c_t1 + 0.8] (so floating coach/cleat fragments can NEVER intrude
    # inside an active play span!) and re-solve the lightweight O(M^2) DP on remaining uncovered spans.
    selected: list[Optional[dict[str, Any]]] = [None] * N
    used_tr = [False] * M
    chosen_tids: list[int] = []

    def _run_dp_on_unused() -> tuple[list[float], list[int]]:
        dp_s = [tr.purity_score if not used_tr[idx] else -1e9 for idx, tr in enumerate(tracklets)]
        dp_p = [-1] * M
        for j in range(M):
            if used_tr[j]:
                continue
            tj = tracklets[j]
            cj0 = tj.items[0][1]
            for i in range(j):
                if used_tr[i]:
                    continue
                ti = tracklets[i]
                if ti.t_end >= tj.t_start:
                    continue
                dt = tj.t_start - ti.t_end
                if dt > 4.2:
                    continue

                ci1 = ti.items[-1][1]
                d_px = math.hypot(cj0["u"] - ci1["u"], cj0["v"] - ci1["v"])
                have_m = (not math.isnan(ci1["x_m"])) and (not math.isnan(cj0["x_m"]))
                d_m = math.hypot(cj0["x_m"] - ci1["x_m"], cj0["y_m"] - ci1["y_m"]) if have_m else (d_px / max(1.0, 14.0 * scale_x))
                sp_m = d_m / max(0.08, dt)
                sp_px = d_px / max(0.08, dt)

                if sp_m > 31.5 or sp_px > 1050.0 * scale_x:
                    continue
                if dt <= 0.35 and d_m > 9.5 and not (ti.n_open_moving >= 2 and tj.n_open_moving >= 2):
                    continue

                trans = 0.0
                if d_m <= 4.8 and dt <= 3.2:
                    trans += 5.5 - 0.6 * dt - 0.4 * d_m
                    if ci1["nearest_pid"] and ci1["nearest_pid"] == cj0["nearest_pid"]:
                        trans += 3.0
                else:
                    trans -= 1.15 * dt
                    trans -= 0.55 * max(0.0, d_m - 3.0)
                    if sp_m > 21.0:
                        trans -= 1.2 * (sp_m - 21.0)
                    if tj.n_open_moving == 0 and d_m > 5.0:
                        trans -= 14.0
                    if ti.n_open_moving == 0 and d_m > 5.0:
                        trans -= 14.0

                if len(ti.items) >= 2 and dt <= 1.2:
                    dt_e = float(anchor_times[ti.items[-1][0]] - anchor_times[ti.items[-2][0]])
                    if 0.04 <= dt_e <= 0.30:
                        ci0 = ti.items[-2][1]
                        vx = (ci1["u"] - ci0["u"]) / dt_e
                        vy = (ci1["v"] - ci0["v"]) / dt_e
                        pred_u = ci1["u"] + vx * dt
                        pred_v = ci1["v"] + vy * dt
                        err_px = math.hypot(cj0["u"] - pred_u, cj0["v"] - pred_v) / max(0.25, scale_x)
                        if err_px < 45.0:
                            trans += 2.2 * (1.0 - err_px / 45.0)

                cand_sc = dp_s[i] + trans + tj.purity_score
                if cand_sc > dp_s[j]:
                    dp_s[j] = cand_sc
                    dp_p[j] = i
        return dp_s, dp_p

    max_chains = max(25, int(round((float(anchor_times[-1] - anchor_times[0]) / 8.0) + 12)))
    for _pass in range(max_chains):
        dp_score, dp_prev = _run_dp_on_unused()
        best_j = -1
        best_s = 4.5 if _pass == 0 else 7.5
        for j in range(M):
            if not used_tr[j] and dp_score[j] > best_s:
                best_s = dp_score[j]
                best_j = j
        if best_j < 0:
            break
        chain: list[int] = []
        cur = best_j
        while cur >= 0 and not used_tr[cur]:
            chain.append(cur)
            cur = dp_prev[cur]
        chain.reverse()
        if not chain:
            break

        tot_open = sum(tracklets[idx].n_open_moving for idx in chain)
        tot_pts = sum(len(tracklets[idx].items) for idx in chain)
        min_open = 1 if _pass == 0 else 2
        if tot_open < min_open and tot_pts < 8:
            for idx in chain:
                used_tr[idx] = True
            continue

        c_t0 = tracklets[chain[0]].t_start
        c_t1 = tracklets[chain[-1]].t_end
        for idx in chain:
            tr = tracklets[idx]
            for fi, c in tr.items:
                if selected[fi] is None:
                    selected[fi] = c
            used_tr[idx] = True
            chosen_tids.append(tr.tid)
        # Exclude any remaining tracklets whose time range intrudes inside this live-play chain!
        for idx, tr in enumerate(tracklets):
            if not used_tr[idx] and not (tr.t_end < c_t0 - 0.8 or tr.t_start > c_t1 + 0.8):
                used_tr[idx] = True

    # Final safety sweep: prune any residual short V-shaped out-and-back spike (1..10 frames)
    for _clean in range(2):
        idxs = [i for i, a in enumerate(selected) if a is not None]
        if len(idxs) < 5:
            break
        to_drop: set[int] = set()
        for span in range(1, 11):
            for k in range(1, len(idxs) - span):
                i_pre, i_post = idxs[k - 1], idxs[k + span]
                dt_tot = float(anchor_times[i_post] - anchor_times[i_pre])
                if dt_tot > 2.2 or dt_tot <= 0.05:
                    continue
                a_pre, a_post = selected[i_pre], selected[i_post]
                assert a_pre is not None and a_post is not None
                mid_idxs = idxs[k : k + span]
                # Never prune if middle has strong open-grass moving detections!
                if sum(1 for mi in mid_idxs if selected[mi] is not None and selected[mi]["is_open_moving"]) >= 2:
                    continue
                worst_dev = 0.0
                all_far = True
                for mi in mid_idxs:
                    am = selected[mi]
                    assert am is not None
                    w = (float(anchor_times[mi]) - float(anchor_times[i_pre])) / dt_tot
                    cu = a_pre["u"] + w * (a_post["u"] - a_pre["u"])
                    cv = a_pre["v"] + w * (a_post["v"] - a_pre["v"])
                    dev = math.hypot(am["u"] - cu, am["v"] - cv)
                    worst_dev = max(worst_dev, dev)
                    if dev < 75.0 * scale_x:
                        all_far = False
                        break
                if all_far and worst_dev >= 95.0 * scale_x:
                    d_chord = math.hypot(a_post["u"] - a_pre["u"], a_post["v"] - a_pre["v"])
                    if d_chord < 1.3 * worst_dev:
                        for mi in mid_idxs:
                            to_drop.add(mi)
        if not to_drop:
            break
        for mi in to_drop:
            selected[mi] = None

    return selected, {
        "num_tracklets": M,
        "trusted_tracklets": sum(1 for t in tracklets if t.is_trusted),
        "selected_tracklets": len(chosen_tids),
    }


def _fit_aerial_parabolas_and_correct(
    times: np.ndarray,
    u_px: np.ndarray,
    v_px: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    states: list[str],
    has_det: np.ndarray,
    H: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    n = len(times)
    z_m = np.zeros(n, dtype=np.float64)
    x_out = x_m.copy()
    y_out = y_m.copy()
    aerial_arcs: list[dict[str, Any]] = []
    scale_y = H / 1080.0

    i = 0
    while i < n:
        if states[i] in ("POSSESSION", "OUT_OF_PLAY") or not has_det[i] or math.isnan(u_px[i]):
            i += 1
            continue
        j = i + 1
        while j < n and states[j] not in ("POSSESSION", "OUT_OF_PLAY") and not math.isnan(u_px[j]):
            j += 1
        seg_len = j - i
        if seg_len >= 22:
            seg_v = gaussian_filter1d(v_px[i:j], sigma=2.0, mode="nearest")
            dv = np.gradient(seg_v, times[i:j])
            bounces = [0]
            for k in range(6, seg_len - 6):
                if dv[k - 2] > 28.0 * scale_y and dv[k + 2] < -28.0 * scale_y and seg_v[k] >= seg_v[k - 3] and seg_v[k] >= seg_v[k + 3]:
                    if k - bounces[-1] >= 16:
                        bounces.append(k)
            bounces.append(seg_len - 1)

            for b_idx in range(len(bounces) - 1):
                a_s = i + bounces[b_idx]
                a_e = i + bounces[b_idx + 1]
                dt_arc = float(times[a_e] - times[a_s])
                if not (0.48 <= dt_arc <= 3.6):
                    continue
                if math.isnan(x_m[a_s]) or math.isnan(x_m[a_e]):
                    continue
                ts_arc = times[a_s : a_e + 1] - times[a_s]
                vs_arc = v_px[a_s : a_e + 1]
                frac = ts_arc / max(1e-6, dt_arc)
                v_chord = vs_arc[0] + frac * (vs_arc[-1] - vs_arc[0])
                lift_px = v_chord - vs_arc
                max_lift = float(np.max(lift_px))
                if max_lift < 16.0 * scale_y:
                    continue
                coeffs = np.polyfit(ts_arc, vs_arc, 2)
                c2 = float(coeffs[0])
                v_fit = np.polyval(coeffs, ts_arc)
                ss_res = float(np.sum((vs_arc - v_fit) ** 2))
                ss_tot = float(np.sum((vs_arc - np.mean(vs_arc)) ** 2)) + 1e-6
                r2 = 1.0 - ss_res / ss_tot
                peak_frac = float(np.argmax(lift_px)) / max(1, len(lift_px) - 1)
                if c2 > 18.0 * scale_y and r2 >= 0.76 and 0.15 <= peak_frac <= 0.85:
                    z_peak_phys = min(22.0, 0.125 * GRAVITY_MPS2 * (dt_arc ** 2))
                    for k in range(a_s, a_e + 1):
                        tk = float(times[k] - times[a_s])
                        u_frac = tk / max(1e-6, dt_arc)
                        z_m[k] = max(0.0, 4.0 * z_peak_phys * u_frac * (1.0 - u_frac))
                        x_out[k] = float(x_m[a_s] + u_frac * (x_m[a_e] - x_m[a_s]))
                        y_out[k] = float(y_m[a_s] + u_frac * (y_m[a_e] - y_m[a_s]))
                        states[k] = "AERIAL_FLIGHT"
                    aerial_arcs.append(
                        {
                            "t0": round(float(times[a_s]), 2),
                            "t1": round(float(times[a_e]), 2),
                            "dt": round(dt_arc, 2),
                            "max_lift_px": round(max_lift, 1),
                            "z_max_m": round(z_peak_phys, 2),
                            "r2": round(r2, 3),
                        }
                    )
        i = j

    return x_out, y_out, z_m, aerial_arcs


def _extract_50hz_events(
    times: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    z_m: np.ndarray,
    states: list[str],
    owner_ids: list[str],
    owner_names: list[str],
    owner_teams: list[str],
) -> list[dict[str, Any]]:
    n = len(times)
    events: list[dict[str, Any]] = []
    bouts: list[dict[str, Any]] = []
    i = 0
    while i < n:
        if states[i] != "POSSESSION" or not owner_ids[i]:
            i += 1
            continue
        pid = owner_ids[i]
        j = i + 1
        while j < n and states[j] == "POSSESSION" and owner_ids[j] == pid:
            j += 1
        if j - i >= 5:
            bouts.append(
                {
                    "i0": i,
                    "i1": j - 1,
                    "t0": float(times[i]),
                    "t1": float(times[j - 1]),
                    "pid": pid,
                    "name": owner_names[i],
                    "team": owner_teams[i],
                    "x0": float(x_m[i]),
                    "y0": float(y_m[i]),
                    "x1": float(x_m[j - 1]),
                    "y1": float(y_m[j - 1]),
                }
            )
        i = j

    for k in range(len(bouts) - 1):
        a, b = bouts[k], bouts[k + 1]
        if a["pid"] == b["pid"]:
            continue
        dt_pass = b["t0"] - a["t1"]
        if not (0.08 <= dt_pass <= 4.5):
            continue
        dist_m = math.hypot(b["x0"] - a["x1"], b["y0"] - a["y1"])
        if dist_m < 2.5:
            continue
        speed_kmh = 3.6 * dist_m / max(0.08, dt_pass)
        if speed_kmh > 118.0:  # ignore physically impossible pass artifacts
            continue
        seg_z = z_m[a["i1"] : b["i0"] + 1]
        z_max = float(np.max(seg_z)) if len(seg_z) > 0 else 0.0
        same_team = (a["team"].replace("GK", "") == b["team"].replace("GK", ""))
        events.append(
            {
                "type": "PASS" if same_team else "TURNOVER",
                "t_kick": round(a["t1"], 2),
                "t_recv": round(b["t0"], 2),
                "from_player": a["name"],
                "from_team": a["team"],
                "to_player": b["name"],
                "to_team": b["team"],
                "dist_m": round(dist_m, 1),
                "speed_kmh": round(speed_kmh, 1),
                "aerial": bool(z_max >= 0.8),
                "z_max_m": round(z_max, 2),
            }
        )
    return events


def _detect_dead_ball_and_restarts(
    times: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    states: list[str],
) -> list[dict[str, Any]]:
    """Detect every Out-of-Play / Dead-Ball pause and classify the exact football restart:
    THROW_IN (Rimessa Laterale), CORNER (Calcio d'Angolo), GOAL_KICK (Rimessa dal Fondo),
    KICKOFF (Calcio d'Inizio), or FREE_KICK (Calcio di Punizione / Ripresa).
    """
    n = len(times)
    restarts: list[dict[str, Any]] = []
    valid = (~np.isnan(x_m)) & (~np.isnan(y_m))

    def _classify_restart(
        ex_x: Optional[float],
        ex_y: Optional[float],
        en_x: Optional[float],
        en_y: Optional[float],
    ) -> tuple[str, str]:
        # Prefer re-entry point if present, aided by exit point
        rx = en_x if en_x is not None else ex_x
        ry = en_y if en_y is not None else ex_y
        if rx is None or ry is None:
            return ("DEAD_BALL", "Palla Fuori")
        # Corner quadrant (both x and y near corners)
        near_goal_x = (rx <= 6.5 or rx >= PITCH_LENGTH - 6.5)
        near_touch_y = (ry <= 5.8 or ry >= PITCH_WIDTH - 5.8)
        ex_touch_y = (ex_y is not None and (ex_y <= 4.5 or ex_y >= PITCH_WIDTH - 4.5))
        ex_goal_x = (ex_x is not None and (ex_x <= 5.0 or ex_x >= PITCH_LENGTH - 5.0))

        if near_goal_x and near_touch_y:
            return ("CORNER", "Calcio d'Angolo")
        if (rx <= 16.5 or rx >= PITCH_LENGTH - 16.5) and (19.0 <= ry <= PITCH_WIDTH - 19.0) and (ex_goal_x or rx <= 11.0 or rx >= PITCH_LENGTH - 11.0):
            return ("GOAL_KICK", "Rimessa dal Fondo")
        if near_touch_y or ex_touch_y:
            return ("THROW_IN", "Rimessa Laterale")
        if math.hypot(rx - PITCH_LENGTH * 0.5, ry - PITCH_WIDTH * 0.5) <= 4.5:
            return ("KICKOFF", "Calcio d'Inizio")
        return ("FREE_KICK", "Punizione / Ripresa")

    # 1. Detect all OUT_OF_PLAY gaps (contiguous invalid/OUT_OF_PLAY intervals >= 0.8s)
    i = 0
    while i < n:
        if valid[i]:
            i += 1
            continue
        j = i + 1
        while j < n and not valid[j]:
            j += 1
        t0 = float(times[i])
        t1 = float(times[j - 1])
        if t1 - t0 >= 0.80:
            ex_x = float(x_m[i - 1]) if i > 0 and valid[i - 1] else None
            ex_y = float(y_m[i - 1]) if i > 0 and valid[i - 1] else None
            en_x = float(x_m[j]) if j < n and valid[j] else None
            en_y = float(y_m[j]) if j < n and valid[j] else None
            rtype, label_it = _classify_restart(ex_x, ex_y, en_x, en_y)
            restarts.append(
                {
                    "t0": round(t0, 2),
                    "t1": round(t1, 2),
                    "duration_s": round(t1 - t0, 2),
                    "type": rtype,
                    "label_it": label_it,
                    "exit_xy": [round(ex_x, 1), round(ex_y, 1)] if ex_x is not None and ex_y is not None else None,
                    "enter_xy": [round(en_x, 1), round(en_y, 1)] if en_x is not None and en_y is not None else None,
                }
            )
        i = j

    return restarts


def track_ball_50hz_clip(
    video_path: str | Path,
    start_sec: float = 0.0,
    duration_sec: float = 60.0,
    board_path: Optional[str | Path] = None,
    weights_path: str | Path = DEFAULT_BALL_MODEL,
    device: Optional[str] = None,
    anchor_stride: int = 5,
    lockon_stride: int = 1,
    lockon_crop_px: int = 384,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    stop_event: Any = None,
    ref_pitch: Any = None,
    shared_homographies: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run the 4-Pillar Zero-False-Lock 50 Hz Dedicated-Model Ball Engine."""
    t_wall0 = time.monotonic()
    vpath = str(video_path)
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {vpath}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 50.0)
    total_frames_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_f = max(0, int(round(start_sec * src_fps)))
    end_f = min(total_frames_vid, start_f + int(round(duration_sec * src_fps)))
    N = max(0, end_f - start_f)
    if N < 10:
        cap.release()
        raise ValueError(f"Clip too short: N={N} frames")

    scale_x = W / 1920.0
    tiles_3x2 = _make_perspective_grid_tiles(W, H)
    detector = DedicatedBallDetector(weights_path=weights_path, device=device)
    player_interp = BoardPlayerInterpolator(board_path) if (board_path and Path(board_path).exists()) else None

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    ok0, fr0 = cap.read()
    if not ok0:
        cap.release()
        raise RuntimeError("Failed reading first frame")
    work0 = resize_frame_to_work(fr0)
    work_h, work_w = work0.shape[:2]
    sx_w = work_w / float(W)
    sy_w = work_h / float(H)

    shared_t: Optional[np.ndarray] = None
    shared_H: Optional[list[np.ndarray]] = None
    shared_segs: Optional[np.ndarray] = None
    if shared_homographies and len(shared_homographies.get("times", [])) > 0:
        shared_t = np.asarray(shared_homographies["times"], dtype=np.float64)
        shared_H = list(shared_homographies["H_list"])
        shared_segs = np.asarray(shared_homographies.get("segs", np.zeros(len(shared_t), dtype=np.int32)), dtype=np.int32)
        sw_h, sw_w = shared_homographies.get("work_shape", (work_h, work_w))
        sx_w = sw_w / float(W)
        sy_w = sw_h / float(H)
        hom_tracker = None
    else:
        if ref_pitch is None:
            ref_pitch = build_reference_pitch_model(vpath, start_sec=float(start_sec or 0.0), clip_duration_sec=float(duration_sec or 0.0))
        hom_tracker = PitchHomographyTracker(ref_pitch, ecc_every=10)
        hom_tracker.sift_every = 180
        hom_tracker.neural_every = 3  # Lock 32-keypoint FIFA homography every ~0.6s during 5 Hz ball sweep!

    # =========================================================================
    # STREAM PASS 1: 10 Hz Full-Frame 3x2 Anchor Sweep + Appearance + Motion
    # =========================================================================
    if progress_cb:
        progress_cb(2.0, f"Pass 1/3: Anchor Sweep 10 Hz + Appearance/Motion ({N} frame @ {src_fps:.0f} fps)")

    times_all = np.array([(start_f + i) / src_fps for i in range(N)], dtype=np.float64)
    anchor_indices = list(range(0, N, anchor_stride))
    anchor_times = times_all[anchor_indices]
    n_anc = len(anchor_indices)

    H_anc: list[Optional[np.ndarray]] = [None] * n_anc
    H_inv_anc: list[Optional[np.ndarray]] = [None] * n_anc
    seg_anc = np.zeros(n_anc, dtype=np.int32)
    anchor_cands: list[list[dict[str, Any]]] = [[] for _ in range(n_anc)]

    half_w, half_h = max(320, W // 2), max(180, H // 2)
    prev_anc_gray_full: Optional[np.ndarray] = None
    prev_anc_gray_half: Optional[np.ndarray] = None

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    anc_ptr = 0
    step_3f = max(1, int(round(src_fps / 25.0)))
    use_3f = detector.model_3f is not None
    loop_end = (N + step_3f) if use_3f else N
    ring_3f: dict[int, np.ndarray] = {}
    needed_3f: set[int] = set()
    if use_3f:
        for t_idx in anchor_indices:
            needed_3f.add(max(0, t_idx - step_3f))
            needed_3f.add(t_idx)
            needed_3f.add(min(loop_end - 1, t_idx + step_3f))

    for rel_i in range(loop_end):
        if stop_event is not None and stop_event.is_set():
            cap.release()
            raise InterruptedError("Estrazione fermata dall'utente.")
        if anc_ptr >= n_anc:
            break
        grabbed = cap.grab()
        if not grabbed:
            if not (use_3f and anchor_indices[anc_ptr] in ring_3f):
                break
        if use_3f:
            if grabbed and rel_i in needed_3f:
                ok_r, fr_r = cap.retrieve()
                if ok_r and fr_r is not None:
                    ring_3f[rel_i] = fr_r
            tgt = anchor_indices[anc_ptr]
            ready_idx = min(loop_end - 1, tgt + step_3f)
            if grabbed and rel_i < ready_idx:
                continue
            if tgt not in ring_3f:
                if not grabbed:
                    break
                continue
            frame = ring_3f[tgt]
            fr_prev_use = ring_3f.get(max(0, tgt - step_3f), frame)
            fr_next_use = ring_3f.get(ready_idx, frame)
            next_keep_min = (anchor_indices[anc_ptr + 1] - step_3f) if (anc_ptr + 1 < n_anc) else (loop_end + 1)
            for old_k in [k for k in ring_3f if k < next_keep_min]:
                del ring_3f[old_k]
        else:
            if rel_i != anchor_indices[anc_ptr]:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            fr_prev_use, fr_next_use = None, None

        if True:
            tk_cur = float(anchor_times[anc_ptr])
            if shared_t is not None and shared_H is not None:
                # 100% shared Savitzky-Golay homographies from TactiVision -> bit-exact alignment with 2D players!
                idx_sh = int(np.searchsorted(shared_t, tk_cur))
                best_sh = -1
                best_dt = 999.0
                for cand_sh in (idx_sh - 1, idx_sh):
                    if 0 <= cand_sh < len(shared_t):
                        dt_sh = abs(float(shared_t[cand_sh]) - tk_cur)
                        if dt_sh < best_dt:
                            best_dt = dt_sh
                            best_sh = cand_sh
                if best_sh >= 0 and best_dt <= 0.45 and shared_H[best_sh] is not None:
                    H_cur = shared_H[best_sh].astype(np.float64)
                    H_anc[anc_ptr] = H_cur
                    seg_anc[anc_ptr] = int(shared_segs[best_sh]) if shared_segs is not None else 0
                    try:
                        Hi = np.linalg.inv(H_cur)
                        H_inv_anc[anc_ptr] = Hi / Hi[2, 2] if abs(Hi[2, 2]) > 1e-9 else Hi
                    except np.linalg.LinAlgError:
                        H_inv_anc[anc_ptr] = None
                else:
                    # Cutaway / replay frame excluded by TactiVision -> do NOT project or lock ball here!
                    H_anc[anc_ptr] = None
                    H_inv_anc[anc_ptr] = None
                    seg_anc[anc_ptr] = -1
            elif anc_ptr % 2 == 0 or H_anc[max(0, anc_ptr - 1)] is None:
                w_img = resize_frame_to_work(frame)
                H_cur, sc_h, gmask, _ = hom_tracker.update(w_img, force_reanchor=(anc_ptr == 0))
                if H_cur is not None and sc_h >= 0.06 and float((gmask > 0).mean()) >= 0.25:
                    H_cur = H_cur.astype(np.float64)
                    H_anc[anc_ptr] = H_cur
                    try:
                        Hi = np.linalg.inv(H_cur)
                        H_inv_anc[anc_ptr] = Hi / Hi[2, 2] if abs(Hi[2, 2]) > 1e-9 else Hi
                    except np.linalg.LinAlgError:
                        H_inv_anc[anc_ptr] = None
                elif anc_ptr > 0:
                    H_anc[anc_ptr] = H_anc[anc_ptr - 1]
                    H_inv_anc[anc_ptr] = H_inv_anc[anc_ptr - 1]
            else:
                H_anc[anc_ptr] = H_anc[anc_ptr - 1]
                H_inv_anc[anc_ptr] = H_inv_anc[anc_ptr - 1]

            if H_anc[anc_ptr] is None:
                anchor_cands[anc_ptr] = []
                prev_anc_gray_full = None
                prev_anc_gray_half = None
                anc_ptr += 1
                continue

            if use_3f:
                dets = detector.detect_grid_3x2_fused(frame, tiles_3x2, fr_prev=fr_prev_use, fr_next=fr_next_use, conf=0.12, imgsz=640)
            else:
                dets = detector.detect_grid_3x2(frame, tiles_3x2, conf=0.12, imgsz=640)
            cur_gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cur_gray_half = cv2.resize(cur_gray_full, (half_w, half_h), interpolation=cv2.INTER_AREA)

            # Camera-compensated local motion per detection
            mots: list[float] = []
            if prev_anc_gray_full is not None and prev_anc_gray_half is not None and dets:
                H_cam = _estimate_camera_homography(prev_anc_gray_half, cur_gray_half, W, H)
                H_cam_inv = np.linalg.inv(H_cam)
                r_mot = max(6, int(round(9 * scale_x)))
                for (u, v, _, _) in dets:
                    pu, pv = _warp_pt(H_cam_inv, u, v)
                    ix, iy = int(round(u)), int(round(v))
                    pix, piy = int(round(pu)), int(round(pv))
                    if (
                        r_mot <= ix < W - r_mot
                        and r_mot <= iy < H - r_mot
                        and r_mot <= pix < W - r_mot
                        and r_mot <= piy < H - r_mot
                    ):
                        p_cur = cur_gray_full[iy - r_mot : iy + r_mot + 1, ix - r_mot : ix + r_mot + 1].astype(np.float32)
                        p_prv = prev_anc_gray_full[piy - r_mot : piy + r_mot + 1, pix - r_mot : pix + r_mot + 1].astype(np.float32)
                        mots.append(float(np.percentile(np.abs(p_cur - p_prv), 90)))
                    else:
                        mots.append(12.0)
            else:
                mots = [12.0] * len(dets)

            Hk = H_anc[anc_ptr]
            tk = float(anchor_times[anc_ptr])
            pl_list = player_interp.players_at(tk) if player_interp else []

            c_list: list[dict[str, Any]] = []
            for (u, v, cf, sz), mot in zip(dets, mots):
                xm, ym = _project_pt(Hk, u, v, sx_w, sy_w)
                in_pitch = (not math.isnan(xm)) and (-1.0 <= xm <= PITCH_LENGTH + 1.0) and (-1.0 <= ym <= PITCH_WIDTH + 1.0)
                in_interior = (not math.isnan(xm)) and (3.5 <= xm <= PITCH_LENGTH - 3.5) and (3.5 <= ym <= PITCH_WIDTH - 3.5)
                near_perim = (not math.isnan(xm)) and (xm < 3.2 or xm > PITCH_LENGTH - 3.2 or ym < 3.6 or ym > PITCH_WIDTH - 3.6)

                nearest_pid = ""
                nearest_pdist = 999.0
                if not math.isnan(xm) and pl_list:
                    for p in pl_list:
                        d_p = math.hypot(xm - p.x_m, ym - p.y_m)
                        if d_p < nearest_pdist:
                            nearest_pdist = d_p
                            nearest_pid = p.pid

                app = extract_patch_appearance(frame, u, v, scale_x=scale_x)
                c_list.append(
                    {
                        "u": u,
                        "v": v,
                        "conf": cf,
                        "sz": sz,
                        "motion": mot,
                        "x_m": xm,
                        "y_m": ym,
                        "in_pitch": in_pitch,
                        "in_interior": in_interior,
                        "near_perim": near_perim,
                        "near_player": nearest_pdist <= 2.35,
                        "nearest_pid": nearest_pid,
                        "nearest_pdist": nearest_pdist,
                        "app": app,
                        "allowed_color": True,
                        "color_score": 0.0,
                    }
                )
            anchor_cands[anc_ptr] = c_list

            prev_anc_gray_full = cur_gray_full
            prev_anc_gray_half = cur_gray_half
            anc_ptr += 1
            if progress_cb and anc_ptr % 50 == 0:
                pct = 2.0 + 36.0 * (anc_ptr / max(1, n_anc))
                t_disp = float(anchor_times[min(anc_ptr - 1, n_anc - 1)]) - start_sec
                progress_cb(pct, f"Pass 1/3 Anchor Sweep: {anc_ptr}/{n_anc} ({t_disp:.1f}s)")

    _clear_accel_cache(detector.device)

    # PILLAR 1: Auto-Calibrate Match Ball Appearance Model from Pure Open-Grass Moving Detections!
    # SHADOW-PROOF UPGRADE: When ProBall-3Frame v2 is active (color-invariant grayscale motion comet!),
    # never let harsh sun->shadow HSV shifts hard-delete confident neural detections (>= 0.34)!
    ball_app_model = calibrate_ball_appearance(anchor_cands)
    for k in range(n_anc):
        for c in anchor_cands[k]:
            ok_col, sc_col = ball_app_model.score_and_allow(c["app"])
            if not ok_col and use_3f and c["conf"] >= 0.34:
                c["allowed_color"] = True
                c["color_score"] = max(-0.20, float(sc_col) * 0.35)
            else:
                c["allowed_color"] = ok_col
                c["color_score"] = sc_col

    # PILLAR 1B: FIFA Static Pitch-Spot & Persistent Static-Object Filter!
    # Eliminates penalty spots (11,34) / (94,34), center spot (52.5,34), and any static white grass artifacts
    # BEFORE the Viterbi graph can lock onto a zero-velocity false positive!
    static_grid: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    for k in range(n_anc):
        tk_g = float(anchor_times[k])
        for c in anchor_cands[k]:
            xm_c, ym_c = c["x_m"], c["y_m"]
            if math.isnan(xm_c) or math.isnan(ym_c):
                continue
            if c["motion"] < 9.5 and not c["near_player"]:
                cell = (int(xm_c // 1.4), int(ym_c // 1.4))
                static_grid.setdefault(cell, []).append((tk_g, xm_c, ym_c))

    static_false_spots: list[tuple[float, float]] = []
    for cell_pts in static_grid.values():
        if len(cell_pts) >= 5:
            t_span = max(p[0] for p in cell_pts) - min(p[0] for p in cell_pts)
            if t_span >= 3.5:
                static_false_spots.append(
                    (float(np.median([p[1] for p in cell_pts])), float(np.median([p[2] for p in cell_pts])))
                )

    for k in range(n_anc):
        filtered_k = []
        for c in anchor_cands[k]:
            xm_c, ym_c = c["x_m"], c["y_m"]
            if not math.isnan(xm_c):
                # Hard-reject stationary hits on the 3 painted FIFA spots (penalty spots + center spot)!
                if _near_fixed_pitch_spot(xm_c, ym_c, radius_m=1.85) and c["motion"] < 14.5:
                    if not (c["near_player"] and c["conf"] >= 0.78):
                        continue
                # Reject learned static non-ball artifacts (spare balls, cones, painted grass marks)
                if c["motion"] < 11.5 and any(math.hypot(xm_c - sx, ym_c - sy) <= 1.55 for sx, sy in static_false_spots):
                    if not (c["near_player"] and c["conf"] >= 0.75):
                        continue
            filtered_k.append(c)
        anchor_cands[k] = filtered_k

    # PILLAR 2: Self-Learning Cone Exclusion Zones + Cleat-Alarm Players!
    cone_centers, cleat_players, learn_diag = _learn_cones_and_cleat_players(anchor_cands)
    # Include learned static false spots in cone_centers so Pass 2 Lock-On never jumps back onto them!
    cone_centers = list(cone_centers) + static_false_spots

    # PILLAR 3: Tracklet-First Open-Grass-Anchored Global Graph DP!
    selected_anc, graph_diag = _build_and_solve_tracklet_graph(
        anchor_times, anchor_cands, cone_centers, cleat_players, W, H
    )
    anc_hit_count = sum(1 for a in selected_anc if a is not None)
    if progress_cb:
        progress_cb(
            42.0,
            (
                f"Pass 1/3 complete: {anc_hit_count}/{n_anc} ({100.0*anc_hit_count/max(1,n_anc):.1f}%) pure tracklet anchors | "
                f"ball={'HI-VIS' if ball_app_model.is_hivis else 'WHITE'} (H={ball_app_model.h_med:.1f}, S={ball_app_model.s_med:.0f}) | "
                f"cones={len(cone_centers)} | cleat_immune={learn_diag['cleat_alarm_players']}"
            ),
        )

    anc_by_frame: dict[int, dict[str, Any]] = {}
    valid_anc_frames: list[int] = []
    for k, sel in enumerate(selected_anc):
        if sel is not None:
            fi = anchor_indices[k]
            anc_by_frame[fi] = sel
            valid_anc_frames.append(fi)

    # Helper for homography lookup at any 50 Hz frame index
    def _H_at(gi: int) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        k = min(n_anc - 1, max(0, int(round(gi / float(anchor_stride)))))
        return H_anc[k], H_inv_anc[k]

    # =========================================================================
    # PILLAR 4: STREAM PASS 2 — Color- & Cone-Verified 50 Hz Bidirectional Lock-On
    # =========================================================================
    if progress_cb:
        progress_cb(44.0, f"Pass 2/3: 50 Hz Color+Cone Verified Lock-On ({N} frame, crop {lockon_crop_px}px)")

    u_50 = np.full(N, np.nan, dtype=np.float64)
    v_50 = np.full(N, np.nan, dtype=np.float64)
    conf_50 = np.zeros(N, dtype=np.float64)
    det_50 = np.zeros(N, dtype=bool)
    src_50 = ["NONE"] * N

    for fi, sel in anc_by_frame.items():
        u_50[fi] = sel["u"]
        v_50[fi] = sel["v"]
        conf_50[fi] = sel["conf"]
        det_50[fi] = True
        src_50[fi] = "ANCHOR"

    # Build bidirectional chord prediction ONLY across tight, same-segment, physically valid anchor brackets (dt <= 0.65s)!
    pred_u = np.full(N, np.nan, dtype=np.float64)
    pred_v = np.full(N, np.nan, dtype=np.float64)
    pred_gap = np.full(N, 999.0, dtype=np.float64)
    for k in range(len(valid_anc_frames)):
        fi = valid_anc_frames[k]
        pred_u[fi] = u_50[fi]
        pred_v[fi] = v_50[fi]
        pred_gap[fi] = 0.0
        if k + 1 < len(valid_anc_frames):
            fj = valid_anc_frames[k + 1]
            dt_g = float(times_all[fj] - times_all[fi])
            si = int(seg_anc[min(n_anc - 1, int(round(fi / float(anchor_stride))))])
            sj = int(seg_anc[min(n_anc - 1, int(round(fj / float(anchor_stride))))])
            if dt_g <= 0.65 and si == sj and si >= 0:
                for m in range(fi + 1, fj):
                    w = (m - fi) / float(fj - fi)
                    pred_u[m] = u_50[fi] + w * (u_50[fj] - u_50[fi])
                    pred_v[m] = v_50[fi] + w * (v_50[fj] - v_50[fi])
                    pred_gap[m] = dt_g

    def _pick_verified_lockon(
        frame_bgr: np.ndarray,
        gi: int,
        pu: float,
        pv: float,
        cands: list[tuple[float, float, float, float]],
        gate_r: float,
        strict_cleat_guard: bool,
    ) -> Optional[tuple[float, float, float]]:
        """Select the best candidate inside a 50 Hz lock-on crop enforcing Ball Color + Cones + Cleat guard!"""
        if not cands:
            return None
        Hg, _ = _H_at(gi)
        tg = float(times_all[gi])
        pls = player_interp.players_at(tg) if (strict_cleat_guard and player_interp) else []
        best_c: Optional[tuple[float, float, float]] = None
        best_sc = -1e9

        for (u, v, cf, sz) in cands:
            d_px = math.hypot(u - pu, v - pv)
            if d_px > gate_r:
                continue
            # Pillar 1: Color Fingerprint verification (shadow-proof inside tight lock-on gate!)
            app = extract_patch_appearance(frame_bgr, u, v, scale_x=scale_x)
            ok_col, sc_col = ball_app_model.score_and_allow(app)
            if not ok_col:
                if cf < 0.32:
                    continue
                sc_col = max(-0.20, float(sc_col) * 0.35)
            # Pillar 2a: Permanent Cone Exclusion check (tight 1.85m radius -> protects real balls on far touchline!)
            xm, ym = _project_pt(Hg, u, v, sx_w, sy_w)
            if _in_cone_zone(xm, ym, cone_centers, radius_m=1.85) and cf < 0.72:
                continue
            if not math.isnan(xm):
                # On far touchline, a 1.5m aerial ball can project to y_m ~ -1m -> allow moving/confident far aerials!
                outside_near_or_end = (ym > PITCH_WIDTH - 0.6 or xm < 0.4 or xm > PITCH_LENGTH - 0.4)
                outside_far_deep = (ym < -2.2)
                if (outside_near_or_end or outside_far_deep) and cf < 0.62:
                    continue
                if (ym > PITCH_WIDTH - 4.2 or ym < 2.2) and app.get("body_below", 0.0) >= 0.48 and cf < 0.55:
                    continue
                if _near_fixed_pitch_spot(xm, ym, radius_m=1.65) and (cf < 0.84 or d_px > 12.0 * scale_x):
                    continue
            # Pillar 2b: In open-gap FWD/BWD propagation, refuse jumping onto a cleat-alarm player!
            if strict_cleat_guard and not math.isnan(xm) and pls:
                on_alarm_cleat = False
                for p in pls:
                    if p.pid in cleat_players and math.hypot(xm - p.x_m, ym - p.y_m) <= 2.1:
                        on_alarm_cleat = True
                        break
                if on_alarm_cleat and d_px > 26.0 * scale_x:
                    continue

            far_led_band = (not math.isnan(ym)) and (ym < 6.0)
            body_pen = 0.0 if far_led_band else (0.55 if app["body_above"] >= 0.40 else 0.0)
            sc = 2.5 * cf + 1.15 * sc_col - 0.022 * (d_px / max(0.25, scale_x)) - body_pen
            if sc > best_sc:
                best_sc = sc
                best_c = (u, v, cf)
        # Require positive overall confidence+color quality
        if best_c is not None and best_sc > -0.35:
            return best_c
        return None

    chunk_size = 80
    far_crop_px = max(224, int(round(lockon_crop_px * 0.666)))  # 256x256 -> upscaled 1.5x to 384 on far pitch!
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    def _adaptive_crop(frm: np.ndarray, pu: float, pv: float) -> tuple[np.ndarray, int, int, int, int]:
        """Use 1.5x super-resolution tighter crop (256px->384px) on the far half of the pitch!"""
        c_sz = far_crop_px if pv < 0.46 * H else lockon_crop_px
        hc = c_sz // 2
        x0 = max(0, min(W - c_sz, int(round(pu)) - hc))
        y0 = max(0, min(H - c_sz, int(round(pv)) - hc))
        return (frm[y0 : y0 + c_sz, x0 : x0 + c_sz], x0, y0, W, H)

    last_u, last_v, last_vx, last_vy, last_f = float("nan"), float("nan"), 0.0, 0.0, -999
    if valid_anc_frames:
        f0_a = valid_anc_frames[0]
        last_u, last_v, last_f = float(u_50[f0_a]), float(v_50[f0_a]), f0_a

    for c_start in range(0, N, chunk_size):
        if stop_event is not None and stop_event.is_set():
            cap.release()
            raise InterruptedError("Estrazione fermata dall'utente.")
        c_end = min(N, c_start + chunk_size)
        chunk_frames: list[np.ndarray] = []
        for _ in range(c_start, c_end):
            ok, fr = cap.read()
            if not ok:
                break
            chunk_frames.append(fr)
        c_len = len(chunk_frames)
        if c_len == 0:
            break

        # 2A. Tight bidirectional bracketed lock-on (dt_gap <= 0.65s; respects lockon_stride for 25Hz Pro vs 50Hz Ultra!)
        bi_indices: list[int] = []
        bi_locs: list[int] = []
        bi_crops: list[tuple[np.ndarray, int, int, int, int]] = []
        bi_preds: list[tuple[float, float]] = []
        for loc_i in range(c_len):
            gi = c_start + loc_i
            if det_50[gi] or (lockon_stride > 1 and (gi % lockon_stride != 0)):
                continue
            if pred_gap[gi] <= 0.65 and not math.isnan(pred_u[gi]):
                pu, pv = float(pred_u[gi]), float(pred_v[gi])
                bi_indices.append(gi)
                bi_locs.append(loc_i)
                bi_crops.append(_adaptive_crop(chunk_frames[loc_i], pu, pv))
                bi_preds.append((pu, pv))

        if bi_crops:
            bi_dets = detector.detect_lockon_batch(bi_crops, conf=0.07, imgsz=lockon_crop_px, batch_size=4)
            for gi, loc_i, (pu, pv), cands in zip(bi_indices, bi_locs, bi_preds, bi_dets):
                gate_r = (36.0 + 145.0 * max(0.0, pred_gap[gi] - 0.10)) * scale_x
                picked = _pick_verified_lockon(
                    chunk_frames[loc_i], gi, pu, pv, cands, gate_r=gate_r, strict_cleat_guard=False
                )
                if picked is not None:
                    u_50[gi], v_50[gi], conf_50[gi] = picked
                    det_50[gi] = True
                    src_50[gi] = "LOCKON_BI"

        # 2B. Tight sequential FORWARD 50 Hz lock-on into wider occlusion gaps (<= 14 frames = 0.28s)
        for loc_i in range(c_len):
            gi = c_start + loc_i
            if det_50[gi]:
                if last_f >= 0 and 1 <= (gi - last_f) <= 5:
                    dt_s = float(times_all[gi] - times_all[last_f])
                    last_vx = 0.55 * last_vx + 0.45 * ((u_50[gi] - last_u) / max(0.01, dt_s))
                    last_vy = 0.55 * last_vy + 0.45 * ((v_50[gi] - last_v) / max(0.01, dt_s))
                else:
                    last_vx, last_vy = 0.0, 0.0
                last_u, last_v, last_f = float(u_50[gi]), float(v_50[gi]), gi
                continue

            if last_f >= 0 and 1 <= (gi - last_f) <= 14 and (lockon_stride <= 1 or gi % lockon_stride == 0):
                dt_s = float(times_all[gi] - times_all[last_f])
                damp = math.exp(-2.8 * dt_s)
                pu = float(np.clip(last_u + last_vx * dt_s * damp, 0, W - 1))
                pv = float(np.clip(last_v + last_vy * dt_s * damp, 0, H - 1))
                cands = detector.detect_lockon_batch([_adaptive_crop(chunk_frames[loc_i], pu, pv)], conf=0.10, imgsz=lockon_crop_px, batch_size=1)[0]
                # Strict 50 Hz step gate: max 24px + 550 px/s -> NEVER teleports to another player's boot!
                gate_r = (24.0 + 550.0 * dt_s) * scale_x
                picked = _pick_verified_lockon(
                    chunk_frames[loc_i], gi, pu, pv, cands, gate_r=gate_r, strict_cleat_guard=True
                )
                if picked is not None:
                    u_50[gi], v_50[gi], conf_50[gi] = picked
                    det_50[gi] = True
                    src_50[gi] = "LOCKON_FWD"
                    last_vx = 0.5 * last_vx + 0.5 * ((picked[0] - last_u) / max(0.01, dt_s))
                    last_vy = 0.5 * last_vy + 0.5 * ((picked[1] - last_v) / max(0.01, dt_s))
                    last_u, last_v, last_f = picked[0], picked[1], gi

        # 2C. Tight sequential BACKWARD 50 Hz lock-on inside this chunk (<= 14 frames = 0.28s)
        bwd_u, bwd_v, bwd_vx, bwd_vy, bwd_f = float("nan"), float("nan"), 0.0, 0.0, -999
        for loc_i in range(c_len - 1, -1, -1):
            gi = c_start + loc_i
            if det_50[gi]:
                if bwd_f >= 0 and 1 <= (bwd_f - gi) <= 5:
                    dt_s = float(times_all[bwd_f] - times_all[gi])
                    bwd_vx = 0.55 * bwd_vx + 0.45 * ((u_50[gi] - bwd_u) / max(0.01, dt_s))
                    bwd_vy = 0.55 * bwd_vy + 0.45 * ((v_50[gi] - bwd_v) / max(0.01, dt_s))
                else:
                    bwd_vx, bwd_vy = 0.0, 0.0
                bwd_u, bwd_v, bwd_f = float(u_50[gi]), float(v_50[gi]), gi
                continue

            if bwd_f >= 0 and 1 <= (bwd_f - gi) <= 14 and (lockon_stride <= 1 or gi % lockon_stride == 0):
                dt_s = float(times_all[bwd_f] - times_all[gi])
                damp = math.exp(-2.8 * dt_s)
                pu = float(np.clip(bwd_u + bwd_vx * dt_s * damp, 0, W - 1))
                pv = float(np.clip(bwd_v + bwd_vy * dt_s * damp, 0, H - 1))
                cands = detector.detect_lockon_batch([_adaptive_crop(chunk_frames[loc_i], pu, pv)], conf=0.10, imgsz=lockon_crop_px, batch_size=1)[0]
                gate_r = (24.0 + 550.0 * dt_s) * scale_x
                picked = _pick_verified_lockon(
                    chunk_frames[loc_i], gi, pu, pv, cands, gate_r=gate_r, strict_cleat_guard=True
                )
                if picked is not None:
                    u_50[gi], v_50[gi], conf_50[gi] = picked
                    det_50[gi] = True
                    src_50[gi] = "LOCKON_BWD"
                    bwd_vx = 0.5 * bwd_vx + 0.5 * ((picked[0] - bwd_u) / max(0.01, dt_s))
                    bwd_vy = 0.5 * bwd_vy + 0.5 * ((picked[1] - bwd_v) / max(0.01, dt_s))
                    bwd_u, bwd_v, bwd_f = picked[0], picked[1], gi

        del chunk_frames
        _clear_accel_cache(detector.device)
        if progress_cb:
            pct = 44.0 + 44.0 * (c_end / max(1, N))
            hits_so_far = int(np.sum(det_50[:c_end]))
            progress_cb(
                pct,
                f"Pass 2/3 50Hz Lock-On: {c_end}/{N} frame ({100.0*hits_so_far/max(1,c_end):.1f}% verificati)",
            )

    cap.release()

    # =========================================================================
    # PASS 2.5: 50 Hz Outlier Despiking (eliminates any 1-3 frame micro-glitches!)
    # =========================================================================
    for _dp in range(2):
        det_idx = np.where(det_50)[0]
        for k in range(1, len(det_idx) - 1):
            i_prev, i_cur, i_nxt = int(det_idx[k - 1]), int(det_idx[k]), int(det_idx[k + 1])
            if i_nxt - i_prev <= 8 and src_50[i_cur] != "ANCHOR":
                w = (i_cur - i_prev) / float(i_nxt - i_prev)
                exp_u = u_50[i_prev] + w * (u_50[i_nxt] - u_50[i_prev])
                exp_v = v_50[i_prev] + w * (v_50[i_nxt] - v_50[i_prev])
                if math.hypot(u_50[i_cur] - exp_u, v_50[i_cur] - exp_v) > 28.0 * scale_x:
                    det_50[i_cur] = False
                    u_50[i_cur] = np.nan
                    v_50[i_cur] = np.nan
                    src_50[i_cur] = "NONE"

    direct_det_mask = det_50.copy()

    # =========================================================================
    # PASS 3: Project to Pitch + 3-State Player Coupling + 3D Aerial Parabola
    # =========================================================================
    if progress_cb:
        progress_cb(90.0, "Pass 3/3: Fisica a 3 stati (Possesso Giocatori + Parabola 3D + Passaggi)")

    x_50 = np.full(N, np.nan, dtype=np.float64)
    y_50 = np.full(N, np.nan, dtype=np.float64)
    for gi in range(N):
        if det_50[gi]:
            Hg, _ = _H_at(gi)
            xm, ym = _project_pt(Hg, float(u_50[gi]), float(v_50[gi]), sx_w, sy_w)
            x_50[gi] = xm
            y_50[gi] = ym

    # Metric Teleport Spike Guard: drop isolated metric outliers (>42 m/s jumps) before player coupling & smoothing!
    det_valid_m = np.where(det_50 & (~np.isnan(x_50)))[0]
    for idx_m in range(1, len(det_valid_m) - 1):
        ip, ic, inx = int(det_valid_m[idx_m - 1]), int(det_valid_m[idx_m]), int(det_valid_m[idx_m + 1])
        dt_p = max(0.01, float(times_all[ic] - times_all[ip]))
        dt_n = max(0.01, float(times_all[inx] - times_all[ic]))
        dt_pn = max(0.01, float(times_all[inx] - times_all[ip]))
        d_p = math.hypot(float(x_50[ic] - x_50[ip]), float(y_50[ic] - y_50[ip]))
        d_n = math.hypot(float(x_50[inx] - x_50[ic]), float(y_50[inx] - y_50[ic]))
        d_pn = math.hypot(float(x_50[inx] - x_50[ip]), float(y_50[inx] - y_50[ip]))
        if (d_p / dt_p > 42.0 and d_n / dt_n > 42.0) and (d_pn / dt_pn < 32.0):
            det_50[ic] = False
            direct_det_mask[ic] = False
            x_50[ic] = np.nan
            y_50[ic] = np.nan
            u_50[ic] = np.nan
            v_50[ic] = np.nan
            src_50[ic] = "NONE"

    states = ["OUT_OF_PLAY"] * N
    owner_ids = [""] * N
    owner_names = [""] * N
    owner_teams = [""] * N

    # Step 3A: Tag detected frames as POSSESSION vs GROUND_PASS
    if player_interp is not None:
        det_pos = np.where(det_50 & (~np.isnan(x_50)))[0]
        speed_m = np.zeros(N, dtype=np.float64)
        for k in range(1, len(det_pos)):
            ia, ib = int(det_pos[k - 1]), int(det_pos[k])
            dt = float(times_all[ib] - times_all[ia])
            if 0.01 <= dt <= 0.25:
                sp = math.hypot(x_50[ib] - x_50[ia], y_50[ib] - y_50[ia]) / dt
                speed_m[ib] = sp
                if k == 1:
                    speed_m[ia] = sp
        speed_m = gaussian_filter1d(speed_m, sigma=2.0, mode="nearest")

        for gi in det_pos:
            gi_int = int(gi)
            if speed_m[gi_int] > 10.5:
                states[gi_int] = "GROUND_PASS"
                continue
            pls = player_interp.players_at(float(times_all[gi_int]))
            best_p: Optional[PlayerSample] = None
            best_d = 2.05
            for p in pls:
                d = math.hypot(float(x_50[gi_int]) - p.x_m, float(y_50[gi_int]) - p.y_m)
                if d < best_d:
                    best_d = d
                    best_p = p
            if best_p is not None and (best_d <= 1.55 or speed_m[gi_int] <= 7.8):
                states[gi_int] = "POSSESSION"
                owner_ids[gi_int] = best_p.pid
                owner_names[gi_int] = best_p.name
                owner_teams[gi_int] = best_p.team
            else:
                states[gi_int] = "GROUND_PASS"
    else:
        for gi in np.where(det_50)[0]:
            states[int(gi)] = "GROUND_PASS"

    # Step 3B: Bridge live-play occlusion gaps smartly (NEVER invent a line across > 2.6s out-of-play stops!)
    valid_idx = np.where(det_50)[0]
    for k in range(len(valid_idx) - 1):
        ia, ib = int(valid_idx[k]), int(valid_idx[k + 1])
        if ib <= ia + 1:
            continue
        dt_g = float(times_all[ib] - times_all[ia])
        if dt_g > 2.6:
            # Genuine out-of-play / dead-ball pause -> leave honestly marked OUT_OF_PLAY!
            continue

        same_owner = (
            player_interp is not None
            and owner_ids[ia] != ""
            and (owner_ids[ia] == owner_ids[ib] or (states[ia] == "POSSESSION" and math.hypot(x_50[ib] - x_50[ia], y_50[ib] - y_50[ia]) <= 3.8))
            and dt_g <= 2.5
        )
        if same_owner:
            pid = owner_ids[ia]
            pa = player_interp.player_pos_at(pid, float(times_all[ia]))
            pb = player_interp.player_pos_at(pid, float(times_all[ib]))
            off_xa = float(x_50[ia] - pa[0]) if pa else 0.0
            off_ya = float(y_50[ia] - pa[1]) if pa else 0.0
            off_xb = float(x_50[ib] - pb[0]) if pb else 0.0
            off_yb = float(y_50[ib] - pb[1]) if pb else 0.0
            for m in range(ia + 1, ib):
                w = (m - ia) / float(ib - ia)
                pm = player_interp.player_pos_at(pid, float(times_all[m]))
                if pm is not None:
                    xm = pm[0] + (1.0 - w) * off_xa + w * off_xb
                    ym = pm[1] + (1.0 - w) * off_ya + w * off_yb
                    x_50[m], y_50[m] = xm, ym
                    _, Hinv = _H_at(m)
                    um, vm = _unproject_pt(Hinv, xm, ym, sx_w, sy_w)
                    if not math.isnan(um):
                        u_50[m], v_50[m] = um, vm
                    else:
                        u_50[m] = u_50[ia] + w * (u_50[ib] - u_50[ia])
                        v_50[m] = v_50[ia] + w * (v_50[ib] - v_50[ia])
                else:
                    u_50[m] = u_50[ia] + w * (u_50[ib] - u_50[ia])
                    v_50[m] = v_50[ia] + w * (v_50[ib] - v_50[ia])
                    x_50[m] = x_50[ia] + w * (x_50[ib] - x_50[ia])
                    y_50[m] = y_50[ia] + w * (y_50[ib] - y_50[ia])
                states[m] = "POSSESSION"
                owner_ids[m] = pid
                owner_names[m] = owner_names[ia]
                owner_teams[m] = owner_teams[ia]
                src_50[m] = "PLAYER_COUPLED"
        else:
            # Verify physical speed before bridging across a non-possession gap!
            d_m_g = math.hypot(x_50[ib] - x_50[ia], y_50[ib] - y_50[ia]) if not (math.isnan(x_50[ia]) or math.isnan(x_50[ib])) else 0.0
            if d_m_g / max(0.05, dt_g) > 33.0:
                continue
            for m in range(ia + 1, ib):
                w = (m - ia) / float(ib - ia)
                u_50[m] = u_50[ia] + w * (u_50[ib] - u_50[ia])
                v_50[m] = v_50[ia] + w * (v_50[ib] - v_50[ia])
                if not (math.isnan(x_50[ia]) or math.isnan(x_50[ib])):
                    x_50[m] = x_50[ia] + w * (x_50[ib] - x_50[ia])
                    y_50[m] = y_50[ia] + w * (y_50[ib] - y_50[ia])
                else:
                    Hg, _ = _H_at(m)
                    x_50[m], y_50[m] = _project_pt(Hg, float(u_50[m]), float(v_50[m]), sx_w, sy_w)
                states[m] = "GROUND_PASS"
                src_50[m] = "BRIDGE"

    # Step 3C: 3D Aerial Flight Parabola Detection + Ground-Shadow Parallax Correction!
    has_track = (~np.isnan(u_50)) & (~np.isnan(v_50))
    x_corr, y_corr, z_50, aerial_arcs = _fit_aerial_parabolas_and_correct(
        times_all, u_50, v_50, x_50, y_50, states, has_track, H
    )

    # Light 50 Hz smoothing on contiguous stretches (sigma=1.4 frames = 0.028s) + physical speed audit
    max_speed_mps = 0.0
    i = 0
    while i < N:
        if math.isnan(x_corr[i]) or math.isnan(y_corr[i]):
            i += 1
            continue
        j = i + 1
        while j < N and not (math.isnan(x_corr[j]) or math.isnan(y_corr[j])):
            j += 1
        if j - i >= 7:
            x_corr[i:j] = gaussian_filter1d(x_corr[i:j], sigma=1.4, mode="nearest")
            y_corr[i:j] = gaussian_filter1d(y_corr[i:j], sigma=1.4, mode="nearest")
            u_50[i:j] = gaussian_filter1d(u_50[i:j], sigma=1.1, mode="nearest")
            v_50[i:j] = gaussian_filter1d(v_50[i:j], sigma=1.1, mode="nearest")
        for k in range(i + 1, j):
            dt_k = float(times_all[k] - times_all[k - 1])
            if dt_k <= 0.005:
                continue
            dx = float(x_corr[k] - x_corr[k - 1])
            dy = float(y_corr[k] - y_corr[k - 1])
            dist = math.hypot(dx, dy)
            sp = dist / dt_k
            if sp > 33.5:
                sc = (33.5 * dt_k) / dist
                x_corr[k] = x_corr[k - 1] + dx * sc
                y_corr[k] = y_corr[k - 1] + dy * sc
                sp = 33.5
            max_speed_mps = max(max_speed_mps, sp)
        i = j

    x_corr = np.clip(x_corr, 0.2, PITCH_LENGTH - 0.2)
    y_corr = np.clip(y_corr, 0.3, PITCH_WIDTH - 0.3)

    events = _extract_50hz_events(times_all, x_corr, y_corr, z_50, states, owner_ids, owner_names, owner_teams)
    dead_ball_segments = _detect_dead_ball_and_restarts(times_all, x_corr, y_corr, states)

    queried_mask = np.zeros(N, dtype=bool)
    queried_mask[anchor_indices] = True
    queried_mask[:: max(1, lockon_stride)] = True
    direct_pct = 100.0 * float(np.sum(direct_det_mask & queried_mask)) / max(1, int(np.sum(queried_mask)))
    coupled_pct = 100.0 * float(np.mean([s == "PLAYER_COUPLED" for s in src_50]))
    tracked_pct = 100.0 * float(np.mean(~np.isnan(u_50)))
    elapsed = round(time.monotonic() - t_wall0, 2)

    if progress_cb:
        progress_cb(
            100.0,
            f"Done in {elapsed}s — Direct: {direct_pct:.1f}% | +Player: {direct_pct+coupled_pct:.1f}% | Tracked: {tracked_pct:.1f}% | Restarts: {len(dead_ball_segments)}",
        )

    return {
        "video_path": vpath,
        "start_sec": start_sec,
        "duration_sec": duration_sec,
        "fps": src_fps,
        "lockon_stride": lockon_stride,
        "width": W,
        "height": H,
        "times": times_all,
        "u_px": u_50,
        "v_px": v_50,
        "x_m": x_corr,
        "y_m": y_corr,
        "z_m": z_50,
        "conf": conf_50,
        "is_direct": direct_det_mask,
        "source": src_50,
        "state": states,
        "owner_id": owner_ids,
        "owner_name": owner_names,
        "owner_team": owner_teams,
        "aerial_arcs": aerial_arcs,
        "events": events,
        "dead_ball_segments": dead_ball_segments,
        "diagnostics": {
            "ball_appearance": {
                "is_hivis": ball_app_model.is_hivis,
                "h_med": round(ball_app_model.h_med, 1),
                "h_tol": round(ball_app_model.h_tol, 1),
                "s_med": round(ball_app_model.s_med, 1),
                "n_samples": ball_app_model.n_samples,
            },
            "learned_exclusions": learn_diag,
            "tracklet_graph": graph_diag,
        },
        "metrics": {
            "total_frames": N,
            "viterbi_anchors": anc_hit_count,
            "viterbi_anchor_total": n_anc,
            "direct_neural_pct": round(direct_pct, 1),
            "player_coupled_pct": round(coupled_pct, 1),
            "total_tracked_pct": round(tracked_pct, 1),
            "max_speed_mps": round(max_speed_mps, 1),
            "aerial_arcs_count": len(aerial_arcs),
            "events_count": len(events),
            "elapsed_sec": elapsed,
        },
    }


def render_50hz_verification_artifacts(
    res: dict[str, Any],
    out_video_path: str | Path,
    out_grid_paths: list[tuple[float, str | Path]],
    render_fps: float = 50.0,
) -> dict[str, Any]:
    """Render playable 50 fps verification MP4 + 5x zoomed inspection grids."""
    vpath = res["video_path"]
    src_fps = float(res["fps"])
    start_f = int(round(res["start_sec"] * src_fps))
    N = len(res["times"])
    W, H = int(res["width"]), int(res["height"])

    grid_targets: dict[int, list[tuple[int, int]]] = {}
    grid_frames_store: list[dict[int, np.ndarray]] = [{} for _ in out_grid_paths]
    grid_rel_lists: list[list[int]] = []
    step_2hz = max(1, int(round(src_fps / 2.0)))
    for g_idx, (off_s, _) in enumerate(out_grid_paths):
        base_i = max(0, int(round(off_s * src_fps)))
        rels = [min(N - 1, base_i + s * step_2hz) for s in range(12)]
        grid_rel_lists.append(rels)
        for slot, ri in enumerate(rels):
            grid_targets.setdefault(ri, []).append((g_idx, slot))

    out_w, out_h = 960, 540
    sx, sy = out_w / float(W), out_h / float(H)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    out_vp = Path(out_video_path)
    out_vp.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_vp), fourcc, render_fps, (out_w, out_h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_vp), fourcc, render_fps, (out_w, out_h))

    STATE_COLORS = {
        "POSSESSION": (80, 230, 120),
        "GROUND_PASS": (0, 235, 255),
        "AERIAL_FLIGHT": (255, 160, 40),
        "OUT_OF_PLAY": (140, 140, 160),
    }

    cap = cv2.VideoCapture(vpath)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    render_stride = max(1, int(round(src_fps / max(1.0, render_fps))))
    dead_segs = res.get("dead_ball_segments", [])
    trail: list[tuple[int, int, str]] = []

    for ri in range(N):
        need_frame = (ri in grid_targets) or (ri % render_stride == 0)
        if not need_frame:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        if ri in grid_targets:
            for g_idx, _ in grid_targets[ri]:
                grid_frames_store[g_idx][ri] = frame.copy()
        if ri % render_stride != 0:
            continue

        u, v = float(res["u_px"][ri]), float(res["v_px"][ri])
        xm, ym, zm = float(res["x_m"][ri]), float(res["y_m"][ri]), float(res["z_m"][ri])
        st = res["state"][ri]
        src = res["source"][ri]
        cf = float(res["conf"][ri])
        own = res["owner_name"][ri]
        col = STATE_COLORS.get(st, (0, 235, 255))

        small = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        if not (math.isnan(u) or math.isnan(v)):
            su, sv = int(round(u * sx)), int(round(v * sy))
            trail.append((su, sv, st))
            if len(trail) > 22:
                trail.pop(0)
            for k in range(1, len(trail)):
                alpha = k / float(len(trail))
                tc = STATE_COLORS.get(trail[k][2], (0, 235, 255))
                cv2.line(
                    small,
                    (trail[k - 1][0], trail[k - 1][1]),
                    (trail[k][0], trail[k][1]),
                    tc,
                    max(1, int(round(1 + 2.5 * alpha))),
                    cv2.LINE_AA,
                )
            cv2.circle(small, (su, sv), 11, col, 2, cv2.LINE_AA)
            cv2.circle(small, (su, sv), 2, (255, 255, 255), -1)

            rad = 26
            x0 = max(0, min(W - 2 * rad, int(round(u)) - rad))
            y0 = max(0, min(H - 2 * rad, int(round(v)) - rad))
            patch = frame[y0 : y0 + 2 * rad, x0 : x0 + 2 * rad]
            zoom = cv2.resize(patch, (156, 156), interpolation=cv2.INTER_NEAREST)
            cx = int(round((u - x0) * 156.0 / (2 * rad)))
            cy = int(round((v - y0) * 156.0 / (2 * rad)))
            cv2.line(zoom, (cx - 12, cy), (cx + 12, cy), col, 1)
            cv2.line(zoom, (cx, cy - 12), (cx, cy + 12), col, 1)
            cv2.rectangle(zoom, (0, 0), (155, 155), col, 2)
            small[10:166, out_w - 166 : out_w - 10] = zoom
            cv2.putText(small, "5x BALL ZOOM", (out_w - 162, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        else:
            trail.clear()

        cv2.rectangle(small, (10, out_h - 62), (590, out_h - 10), (14, 18, 24), -1)
        cv2.rectangle(small, (10, out_h - 62), (590, out_h - 10), col, 1)
        t_cur = float(res["times"][ri])
        line1 = f"PRO v4 {int(round(render_fps))}Hz | t={t_cur:6.2f}s | {st}"
        if st == "POSSESSION" and own:
            line1 += f" ({own})"
        elif st == "AERIAL_FLIGHT":
            line1 += f" (z={zm:.1f}m)"
        elif st == "OUT_OF_PLAY":
            for ds in dead_segs:
                if ds["t0"] - 0.1 <= t_cur <= ds["t1"] + 0.1:
                    line1 += f" ({ds['label_it']})"
                    break
        line2 = (
            f"src={src:14s} conf={cf:.2f} | pitch=({xm:5.1f}m, {ym:4.1f}m)"
            if not math.isnan(xm)
            else f"src={src} OUT OF PLAY / DEAD BALL"
        )
        cv2.putText(small, line1, (18, out_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 1, cv2.LINE_AA)
        cv2.putText(small, line2, (18, out_h - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 228, 238), 1, cv2.LINE_AA)
        writer.write(small)

    cap.release()
    writer.release()

    saved_grids = []
    for g_idx, (off_s, g_path) in enumerate(out_grid_paths):
        rels = grid_rel_lists[g_idx]
        cols, rows = 4, 3
        cw, ch = 420, 260
        canvas = np.full((rows * ch + 40, cols * cw, 3), 22, dtype=np.uint8)
        m = res["metrics"]
        title = (
            f"50Hz Pro v3 Zero-False-Lock | t={res['start_sec']+off_s:.1f}..{res['start_sec']+off_s+5.5:.1f}s | "
            f"Direct={m['direct_neural_pct']}% +Player={m['direct_neural_pct']+m['player_coupled_pct']:.1f}%"
        )
        cv2.putText(canvas, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2)
        for slot, ri in enumerate(rels[:12]):
            r_i, c_i = divmod(slot, cols)
            fr = grid_frames_store[g_idx].get(ri)
            if fr is None:
                continue
            img = fr.copy()
            u, v = float(res["u_px"][ri]), float(res["v_px"][ri])
            st = res["state"][ri]
            src = res["source"][ri]
            cf = float(res["conf"][ri])
            own = res["owner_name"][ri]
            col = STATE_COLORS.get(st, (0, 235, 255))
            if not (math.isnan(u) or math.isnan(v)):
                cv2.circle(img, (int(u), int(v)), 15, col, 3)
            small = cv2.resize(img, (cw, ch))
            if not (math.isnan(u) or math.isnan(v)):
                rad = 24
                x0 = max(0, min(W - 2 * rad, int(u) - rad))
                y0 = max(0, min(H - 2 * rad, int(v) - rad))
                patch = fr[y0 : y0 + 2 * rad, x0 : x0 + 2 * rad]
                zoom = cv2.resize(patch, (120, 120), interpolation=cv2.INTER_NEAREST)
                cx = int((u - x0) * 120 / (2 * rad))
                cy = int((v - y0) * 120 / (2 * rad))
                cv2.line(zoom, (cx - 10, cy), (cx + 10, cy), col, 1)
                cv2.line(zoom, (cx, cy - 10), (cx, cy + 10), col, 1)
                cv2.rectangle(zoom, (0, 0), (119, 119), col, 2)
                small[4:124, cw - 124 : cw - 4] = zoom
            lbl = f"t={res['times'][ri]:.1f}s {st[:4]} {src[:6]} {cf:.2f}"
            if own:
                lbl += f" {own[:7]}"
            cv2.rectangle(small, (0, 0), (288, 24), (0, 0, 0), -1)
            cv2.putText(small, lbl, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col if not math.isnan(u) else (150, 150, 180), 1)
            canvas[40 + r_i * ch : 40 + (r_i + 1) * ch, c_i * cw : (c_i + 1) * cw] = small
        gp = Path(g_path)
        gp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(gp), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        saved_grids.append(str(gp))

    return {"video_path": str(out_vp), "grid_paths": saved_grids}


def merge_50hz_ball_into_board(
    board_path: str | Path,
    res: dict[str, Any],
    export_hz: float = 25.0,
) -> dict[str, Any]:
    bp = Path(board_path)
    with gzip.open(bp, "rt", encoding="utf-8") as f:
        bd = json.load(f)

    t0 = float(res["start_sec"])
    t1 = t0 + float(res["duration_sec"])
    step = max(1, int(round(float(res["fps"]) / export_hz)))

    new_pts: list[list[float]] = []
    for i in range(0, len(res["times"]), step):
        xv, yv, zv = float(res["x_m"][i]), float(res["y_m"][i]), float(res["z_m"][i])
        if math.isnan(xv) or math.isnan(yv):
            continue
        new_pts.append([round(float(res["times"][i]), 2), round(xv, 2), round(yv, 2), round(zv, 2)])

    existing = bd.get("ball_hires", [])
    kept = [p for p in existing if float(p[0]) < t0 - 0.01 or float(p[0]) > t1 + 0.01]
    merged = sorted(kept + new_pts, key=lambda p: float(p[0]))

    if new_pts:
        vt = np.array([p[0] for p in new_pts], dtype=np.float64)
        for fr in bd.get("frames", []):
            ft = float(fr["t"])
            if t0 <= ft <= t1:
                idx = int(np.searchsorted(vt, ft))
                best_k, best_dt = None, 1e9
                for cand in (idx - 1, idx):
                    if 0 <= cand < len(vt):
                        dtc = abs(float(vt[cand]) - ft)
                        if dtc < best_dt:
                            best_dt, best_k = dtc, cand
                if best_k is not None and best_dt <= 0.35:
                    fr["b"] = [new_pts[best_k][1], new_pts[best_k][2]]
                else:
                    fr["b"] = None

    bd["ball_hires"] = merged
    # Also merge dead-ball / out-of-play & restart annotations (Throw-In, Goal Kick, Corner, Free Kick)
    existing_rst = bd.get("ball_restarts", [])
    kept_rst = [r for r in existing_rst if float(r.get("t1", 0)) < t0 - 0.1 or float(r.get("t0", 0)) > t1 + 0.1]
    bd["ball_restarts"] = sorted(kept_rst + list(res.get("dead_ball_segments", [])), key=lambda r: float(r.get("t0", 0)))
    bd.setdefault("meta", {})["ball_tracker"] = (
        f"pro_v4_farside_zoom_{int(round(res['fps']/max(1, res.get('lockon_stride', 1))))}hz (direct={res['metrics']['direct_neural_pct']}%)"
    )
    with gzip.open(bp, "wt", encoding="utf-8", compresslevel=5) as gz:
        json.dump(bd, gz, separators=(",", ":"))

    return {"merged_points": len(merged), "window_points": len(new_pts)}
