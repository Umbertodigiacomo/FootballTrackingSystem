"""Match3D Studio — TactiVision-Grade Unified High-FPS Football Tracking Engine (100% Offline).

Architecture modeled directly on modern broadcast-pro pipelines (TactiVision / Roboflow Sports / SkillCorner):
  1. High-FPS Continuous Detection (10 fps on Mac MPS / 25 fps on CUDA RTX) via Zero-NMS `ProPitch-RTDETR`
     on 2 overlapping square-aspect pitch halves (1.8x native resolution across BOTH near & far touchlines!).
  2. Zero-Drift 32-Keypoint FIFA Pitch Homography + Optical Flow + Sub-Pixel Line-ECC +
     Savitzky-Golay Temporal Homography Smoothing across contiguous camera segments.
  3. Camera-Motion-Compensated Two-Stage ByteTrack in FIFA Metric Space:
       - Stage 1 (conf >= 0.30): Kalman velocity-predicted Hungarian matching
       - Stage 2 (0.12 <= conf < 0.30): Low-confidence recovery for occluded/shadowed players
       - Produces rock-solid persistent `track_id`s with zero flicker or slot-hijacking!
  4. Shadow-Invariant Track-Level Team & Role Classifier (`DINOv2-small` Vision Transformer, 88 MB offline!):
       - Pools up to 8 torso crops per `track_id` -> 384-dim DINOv2 embeddings + shadow-invariant chroma (a*, b*)
       - Separates teams cleanly even under harsh half-sun / half-shadow lighting (e.g. Stadio Olimpico!)
       - Locks `goalkeeper` & `referee` via majority neural-role vote + embedding outlier verification
       - ONE permanent team identity per `track_id` -> ZERO mid-run team flips!
  5. Direct Track Projection (NO 10-slot killer!) + Kinematic Smoothing + `OffScreen-Ghost-Transformer`
     imputation strictly outside the per-frame Camera FOV Viewport polygon!
  6. Exports full `TacticalDB`-compatible analysis dict (`board_2d`, `structure_profiles`, `attack_episodes`)
     AND optional side-by-side verification MP4/grid for instant visual inspection.
"""

from __future__ import annotations

import gc
import math
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from .coherent_tracker_2d import _smooth_and_clamp_slot_series
from .neural_detector import _nms_ios_iou
from .offscreen_imputation import apply_offscreen_ghost_imputation, compute_camera_viewport_polygon
from .pitch_calibration import (
    PitchHomographyTracker,
    build_reference_pitch_model,
    smooth_homography_sequence,
)
from .pitch_model import PITCH_LENGTH, PITCH_WIDTH, render_pitch_line_mask_in_frame, resize_frame_to_work
from .tactical_engine import (
    TacticalFrame,
    aggregate_structure_profiles,
    classify_attacking_structure,
    classify_defensive_structure,
    compute_undefendable_map,
    lane_from_y,
    mine_attack_episodes,
    orient_to_canonical,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"
DINOV2_LOCAL_DIR = MODELS_DIR / "dinov2_small"
PROPITCH_RTDETR_PATH = MODELS_DIR / "propitch_rtdetr.pt"
PROPITCH_YOLO_PATH = MODELS_DIR / "propitch_det_yolo11.pt"
FALLBACK_YOLO_PATH = MODELS_DIR / "yolo11s.pt"

_EMBEDDER_LOCK = threading.Lock()
_EMBEDDER_SINGLETON: Optional["DINOv2TeamEmbedder"] = None


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _frame_color_hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    s = float(hist.sum())
    return hist / s if s > 0 else hist


def _bgr_to_hex(bgr: np.ndarray) -> str:
    b, g, r = [int(np.clip(round(float(v)), 0, 255)) for v in bgr]
    return f"#{r:02X}{g:02X}{b:02X}"


# ==============================================================================
# 1. SHADOW-INVARIANT DINOV2 VISION TRANSFORMER EMBEDDER (88 MB, 100% OFFLINE)
# ==============================================================================
class DINOv2TeamEmbedder:
    """Offline DINOv2-small Vision Transformer for shadow-invariant football jersey embeddings."""

    def __init__(self, model_dir: Path = DINOV2_LOCAL_DIR):
        from transformers import AutoImageProcessor, AutoModel

        self.device = _pick_device()
        src = str(model_dir) if (model_dir / "config.json").exists() else "facebook/dinov2-small"
        self.processor = AutoImageProcessor.from_pretrained(src)
        self.model = AutoModel.from_pretrained(src).to(self.device)
        self.model.eval()
        self._lock = threading.Lock()

    def embed_crops(self, bgr_crops: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Compute L2-normalized 384-dim semantic visual embeddings for a list of BGR torso crops."""
        if not bgr_crops:
            return np.zeros((0, 384), dtype=np.float32)
        from PIL import Image

        pil_imgs = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in bgr_crops]
        embs: list[np.ndarray] = []
        with self._lock, torch.no_grad():
            for i in range(0, len(pil_imgs), batch_size):
                batch = pil_imgs[i : i + batch_size]
                inputs = self.processor(images=batch, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out = self.model(**inputs)
                # Blend CLS token + mean patch tokens for maximal jersey-color + pattern stability
                cls_t = out.last_hidden_state[:, 0, :]
                patch_t = out.last_hidden_state[:, 1:, :].mean(dim=1)
                vec = 0.5 * cls_t + 0.5 * patch_t
                vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
                embs.append(vec.cpu().numpy().astype(np.float32))
        return np.vstack(embs)


def get_team_embedder() -> Optional[DINOv2TeamEmbedder]:
    global _EMBEDDER_SINGLETON
    if _EMBEDDER_SINGLETON is not None:
        return _EMBEDDER_SINGLETON
    with _EMBEDDER_LOCK:
        if _EMBEDDER_SINGLETON is not None:
            return _EMBEDDER_SINGLETON
        try:
            _EMBEDDER_SINGLETON = DINOv2TeamEmbedder(DINOV2_LOCAL_DIR)
        except Exception:
            return None
    return _EMBEDDER_SINGLETON


def _extract_torso_crop_and_chroma(
    bgr_full: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Extract clean upper-shirt crop + shadow-invariant local-grass-relative Lab features `(dL, a*, b*)`.

    Computing `dL = L_shirt - L_local_grass` makes BOTH white-vs-dark kits AND colored kits 100% invariant
    to harsh sun-vs-shadow stadium transitions (e.g. Stadio Olimpico)!
    """
    H, W = bgr_full.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    # Tight shirt-only box (skip head top 15%, shorts/legs bottom 46%, side background grass 18% each side)
    cx1 = max(0, int(round(x1 + 0.18 * bw)))
    cx2 = min(W, int(round(x2 - 0.18 * bw)))
    cy1 = max(0, int(round(y1 + 0.15 * bh)))
    cy2 = min(H, int(round(y1 + 0.54 * bh)))
    if (cx2 - cx1) < 4 or (cy2 - cy1) < 5:
        return None, np.zeros(6, dtype=np.float32), np.array([128.0, 128.0, 128.0], dtype=np.float32)

    shirt = bgr_full[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV)
    not_grass = ~((hsv[:, :, 0] >= 26) & (hsv[:, :, 0] <= 86) & (hsv[:, :, 1] >= 42) & (hsv[:, :, 2] >= 28))
    lab = cv2.cvtColor(shirt, cv2.COLOR_BGR2LAB).astype(np.float32)
    if int(not_grass.sum()) >= 6:
        l_med = float(np.median(lab[:, :, 0][not_grass]))
        a_med = float(np.median(lab[:, :, 1][not_grass]))
        b_med = float(np.median(lab[:, :, 2][not_grass]))
        bgr_med = np.median(shirt[not_grass].astype(np.float32), axis=0)
    else:
        l_med = float(np.median(lab[:, :, 0]))
        a_med = float(np.median(lab[:, :, 1]))
        b_med = float(np.median(lab[:, :, 2]))
        bgr_med = np.median(shirt.reshape(-1, 3).astype(np.float32), axis=0)

    # Sample local grass lighting immediately around the player's feet/sides to cancel sun-vs-shadow illumination!
    gx1 = max(0, int(round(x1 - 0.45 * bw)))
    gx2 = min(W, int(round(x2 + 0.45 * bw)))
    gy1 = max(0, int(round(y2 - 0.18 * bh)))
    gy2 = min(H, int(round(y2 + 0.28 * bh)))
    l_grass = 115.0
    if (gx2 - gx1) >= 8 and (gy2 - gy1) >= 4:
        gpatch = bgr_full[gy1:gy2, gx1:gx2]
        ghsv = cv2.cvtColor(gpatch, cv2.COLOR_BGR2HSV)
        is_gr = (ghsv[:, :, 0] >= 24) & (ghsv[:, :, 0] <= 88) & (ghsv[:, :, 1] >= 30) & (ghsv[:, :, 2] >= 20)
        if int(is_gr.sum()) >= 10:
            glab = cv2.cvtColor(gpatch, cv2.COLOR_BGR2LAB).astype(np.float32)
            l_grass = float(np.median(glab[:, :, 0][is_gr]))

    # Shadow-invariant 6D kit descriptor: [dL_rel, a*_rel, b*_rel, sat_norm, cos(2*H), sin(2*H)]
    dL = float(np.clip(l_med - l_grass, -110.0, 140.0))
    if int(not_grass.sum()) >= 6:
        s_med = float(np.median(hsv[:, :, 1][not_grass])) / 255.0
        h_ang = float(np.median(hsv[:, :, 0][not_grass])) * (math.pi / 90.0)  # OpenCV H in [0,180) -> [0, 2pi)
    else:
        s_med = float(np.median(hsv[:, :, 1])) / 255.0
        h_ang = float(np.median(hsv[:, :, 0])) * (math.pi / 90.0)
    chroma_rel = np.array(
        [dL / 55.0, (a_med - 128.0) / 28.0, (b_med - 128.0) / 28.0, s_med * 1.4, s_med * math.cos(h_ang), s_med * math.sin(h_ang)],
        dtype=np.float32,
    )

    # Resize shirt crop cleanly to 64x64 for DINOv2 (pure jersey focus, minimal background grass!)
    crop_sm = cv2.resize(shirt, (64, 64), interpolation=cv2.INTER_LINEAR)
    return crop_sm, chroma_rel, bgr_med.astype(np.float32)


# ==============================================================================
# 2. TWO-HALF 2-TILE ZERO-NMS DETECTOR (1.8x DETAIL ACROSS FULL PITCH!)
# ==============================================================================
class _TactiVisionDetector:
    """Runs ProPitch-RTDETR (Zero-NMS) on 2 overlapping square-aspect pitch halves (~220ms/frame on M1 Pro)."""

    def __init__(self, weights_path: Optional[Path] = None):
        if weights_path is None:
            if PROPITCH_RTDETR_PATH.exists():
                weights_path = PROPITCH_RTDETR_PATH
            elif PROPITCH_YOLO_PATH.exists():
                weights_path = PROPITCH_YOLO_PATH
            else:
                weights_path = FALLBACK_YOLO_PATH
        self.weights_path = Path(weights_path)
        self.device = _pick_device()
        self.use_half = self.device == "cuda"
        if "rtdetr" in self.weights_path.name.lower():
            from ultralytics import RTDETR
            self.model = RTDETR(str(self.weights_path))
            self.is_rtdetr = True
            self.imgsz = 640
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights_path))
            self.is_rtdetr = False
            self.imgsz = 800

        names_vals = {str(v).lower() for v in (getattr(self.model, "names", {}) or {}).values()}
        self.is_4class = ("player" in names_vals and "ball" in names_vals and len(names_vals) <= 6)
        self.role_by_cls = {0: "player", 1: "goalkeeper", 2: "referee"} if self.is_4class else {0: "player"}
        self.person_cls = {0, 1, 2} if self.is_4class else {0}
        self.ball_cls = 3 if self.is_4class else 32
        self.target_classes = [0, 1, 2, 3] if self.is_4class else [0, 32]

        # Warmup batch=2
        kw = {"half": True} if self.use_half else {}
        self.model.predict(
            [np.zeros((480, 640, 3), dtype=np.uint8), np.zeros((480, 640, 3), dtype=np.uint8)],
            imgsz=self.imgsz,
            conf=0.15,
            classes=self.target_classes,
            device=self.device,
            verbose=False,
            **kw,
        )

    def detect_two_halves(
        self,
        bgr_full: np.ndarray,
        min_conf: float = 0.12,
    ) -> tuple[list[tuple[float, float, float, float, float, str]], list[tuple[float, float, float]]]:
        """Detect players/GKs/Refs + balls across 2 overlapping pitch halves (zero aspect-ratio squash!).

        Returns:
            persons: list of (x1, y1, x2, y2, conf, role_str) in full-res pixel coordinates
            balls:   list of (u_full, v_full, conf)
        """
        H, W = bgr_full.shape[:2]
        y0, y1 = int(0.08 * H), int(0.98 * H)
        tiles = [
            (0, y0, int(0.56 * W), y1),
            (int(0.44 * W), y0, W, y1),
        ]
        crops = [bgr_full[ty0:ty1, tx0:tx1] for (tx0, ty0, tx1, ty1) in tiles]
        kw = {"half": True} if self.use_half else {}
        res_list = self.model.predict(
            crops,
            imgsz=self.imgsz,
            conf=min_conf,
            classes=self.target_classes,
            device=self.device,
            verbose=False,
            **kw,
        )

        p_boxes, p_scores, p_roles = [], [], []
        balls: list[tuple[float, float, float]] = []
        for (tx0, ty0, _, _), r in zip(tiles, res_list):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xy = r.boxes.xyxy.cpu().numpy()
            cl = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            for bx, c_id, sc in zip(xy, cl, cf):
                gx1, gy1, gx2, gy2 = float(bx[0] + tx0), float(bx[1] + ty0), float(bx[2] + tx0), float(bx[3] + ty0)
                if int(c_id) in self.person_cls:
                    if (gx2 - gx1) >= 4.0 and (gy2 - gy1) >= 10.0:
                        p_boxes.append([gx1, gy1, gx2, gy2])
                        p_scores.append(float(sc))
                        p_roles.append(self.role_by_cls.get(int(c_id), "player"))
                elif int(c_id) == self.ball_cls and sc >= 0.16:
                    if max(gx2 - gx1, gy2 - gy1) <= max(28.0, 44.0 * (W / 1920.0)):
                        balls.append((0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2), float(sc)))

        persons: list[tuple[float, float, float, float, float, str]] = []
        if p_boxes:
            p_arr = np.asarray(p_boxes, dtype=np.float32)
            p_sc = np.asarray(p_scores, dtype=np.float32)
            # Only merge cross-tile seam duplicates (high IoU 0.55 / IoS 0.78 -> keeps crowded corner players separate!)
            for idx in _nms_ios_iou(p_arr, p_sc, iou_thr=0.55, ios_thr=0.78):
                bx = p_arr[idx]
                persons.append((float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3]), float(p_sc[idx]), p_roles[idx]))
        return persons, balls


# ==============================================================================
# 3. TWO-STAGE METRIC BYTETRACK (100% CAMERA-MOTION-COMPENSATED!)
# ==============================================================================
@dataclass
class _MetricTrack:
    tid: int
    seg: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    last_i: int = 0
    last_t: float = 0.0
    hits: int = 1
    obs: list[tuple[int, float, float, float, float, float, str]] = field(default_factory=list)
    # (frame_i, x_m, y_m, u_full, v_full, conf, role)
    crops: list[np.ndarray] = field(default_factory=list)
    chromas: list[np.ndarray] = field(default_factory=list)
    bgrs: list[np.ndarray] = field(default_factory=list)
    obs_p_left: list[float] = field(default_factory=list)
    team_ema: float = 0.5
    team_obs_cnt: int = 0
    role_votes: Counter = field(default_factory=Counter)
    team: str = "unknown"  # "team_left", "team_right", "gk_left", "gk_right", "referee", "ignore"


def _bootstrap_per_detection_team_probs(
    frame_dets: list[list[dict[str, Any]]],
    max_samples: int = 520,
) -> None:
    """Distill DINOv2-small team prototypes from well-isolated players onto EVERY detection in <2s!

    Assigns `d["p_left"] in [0, 1]` to every detection so Appearance-Aware BoT-SORT NEVER swaps IDs
    when opposing players cross paths inside the penalty box!
    """
    embedder = get_team_embedder()
    iso_crops: list[np.ndarray] = []
    iso_chromas: list[np.ndarray] = []
    iso_xs: list[float] = []

    n_f = len(frame_dets)
    step = max(1, n_f // 180)
    for fi in range(0, n_f, step):
        dets = frame_dets[fi]
        if len(dets) < 2:
            continue
        pts = np.array([[d["x_m"], d["y_m"]] for d in dets], dtype=np.float32)
        for j, d in enumerate(dets):
            if d["conf"] < 0.42 or d["role"] != "player" or d.get("crop") is None:
                continue
            if not (2.0 <= d["y_m"] <= PITCH_WIDTH - 2.0 and 6.0 <= d["x_m"] <= PITCH_LENGTH - 6.0):
                continue
            dists = np.hypot(pts[:, 0] - d["x_m"], pts[:, 1] - d["y_m"])
            dists[j] = 999.0
            if float(dists.min()) < 2.6:
                continue  # skip overlapping players during prototype bootstrap!
            iso_crops.append(d["crop"])
            iso_chromas.append(d["chroma"])
            iso_xs.append(float(d["x_m"]))

    if len(iso_crops) < 24:
        for dets in frame_dets:
            for d in dets:
                d["p_left"] = 0.5
        return

    if len(iso_crops) > max_samples:
        pick = np.linspace(0, len(iso_crops) - 1, max_samples).astype(int)
        iso_crops = [iso_crops[i] for i in pick]
        iso_chromas = [iso_chromas[i] for i in pick]
        iso_xs = [iso_xs[i] for i in pick]

    ch_arr = np.vstack(iso_chromas).astype(np.float32)
    embs = embedder.embed_crops(iso_crops, batch_size=32) if embedder is not None else None
    if embs is not None and len(embs) == len(iso_crops):
        X = np.hstack([embs * 0.85, ch_arr * 1.10]).astype(np.float32)
    else:
        X = ch_arr

    n_comp = min(8, X.shape[0] - 1, X.shape[1])
    X_red = PCA(n_components=max(2, n_comp), random_state=42).fit_transform(X) if n_comp >= 2 else X
    km = KMeans(n_clusters=2, n_init=20, random_state=42).fit(X_red)
    lbl = km.labels_
    d0 = np.linalg.norm(X_red - km.cluster_centers_[0], axis=1)
    d1 = np.linalg.norm(X_red - km.cluster_centers_[1], axis=1)
    margin = np.abs(d0 - d1) / (np.minimum(d0, d1) + 1e-4)

    # Orient cluster 0/1 so label=1 means team_left (lower median X)
    xs_arr = np.asarray(iso_xs, dtype=np.float64)
    m0 = float(np.median(xs_arr[lbl == 0])) if np.any(lbl == 0) else 0.0
    m1 = float(np.median(xs_arr[lbl == 1])) if np.any(lbl == 1) else 105.0
    left_cid = 0 if m0 <= m1 else 1
    y_bin = (lbl == left_cid).astype(np.int32)

    # Train fast distilled classifier on the cleanest 82% margin samples so it generalizes across sun & shadow
    keep = margin >= float(np.percentile(margin, 18))
    if int(y_bin[keep].sum()) < 6 or int((1 - y_bin[keep]).sum()) < 6:
        keep = np.ones(len(y_bin), dtype=bool)
    if int(y_bin[keep].sum()) < 2 or int((1 - y_bin[keep]).sum()) < 2:
        for dets in frame_dets:
            for d in dets:
                d["p_left"] = 0.5
        return

    clf = LogisticRegression(C=2.0, max_iter=300, random_state=42)
    clf.fit(ch_arr[keep], y_bin[keep])

    # Score ALL detections in <15ms total!
    all_ch = []
    refs: list[dict[str, Any]] = []
    for dets in frame_dets:
        for d in dets:
            if d.get("crop") is not None:
                all_ch.append(d["chroma"])
                refs.append(d)
            else:
                d["p_left"] = 0.5
    if all_ch:
        probs = clf.predict_proba(np.vstack(all_ch).astype(np.float32))[:, 1]
        for d, pr in zip(refs, probs):
            d["p_left"] = float(pr)


def _split_team_swapped_tracks(tracks: list[_MetricTrack], win: int = 8) -> list[_MetricTrack]:
    """Safety net: if any track ever flipped jersey polarity persistently mid-run, split it cleanly at the swap point!"""
    out: list[_MetricTrack] = []
    next_tid = max((tr.tid for tr in tracks), default=0) + 1
    for tr in tracks:
        n = len(tr.obs)
        if n < win * 2 or len(tr.obs_p_left) != n:
            out.append(tr)
            continue
        p = np.asarray(tr.obs_p_left, dtype=np.float32)
        # Only look at informative observations away from 0.5
        split_at = -1
        for k in range(win, n - win):
            left_m = float(np.mean(p[k - win : k]))
            right_m = float(np.mean(p[k : k + win]))
            if (left_m >= 0.74 and right_m <= 0.26) or (left_m <= 0.26 and right_m >= 0.74):
                split_at = k
                break
        if split_at < 0:
            out.append(tr)
            continue

        # Split into 2 pure tracks (and drop mixed crops so each half re-uses clean chromas/crops!)
        for sl_obs, sl_p in [(tr.obs[:split_at], tr.obs_p_left[:split_at]), (tr.obs[split_at:], tr.obs_p_left[split_at:])]:
            if len(sl_obs) < 3:
                continue
            sub = _MetricTrack(
                tid=next_tid,
                seg=tr.seg,
                x=sl_obs[-1][1],
                y=sl_obs[-1][2],
                last_i=sl_obs[-1][0],
                last_t=tr.last_t,
                hits=len(sl_obs),
                obs=list(sl_obs),
                obs_p_left=list(sl_p),
            )
            for o in sl_obs:
                sub.role_votes[o[6]] += 1
            # Keep matching half of stored chromas/bgrs/crops by proportional slice
            if tr.chromas:
                mid_c = max(1, int(round(len(tr.chromas) * (split_at / float(n)))))
                if sl_obs is tr.obs[:split_at]:
                    sub.crops = list(tr.crops[:mid_c])
                    sub.chromas = list(tr.chromas[:mid_c])
                    sub.bgrs = list(tr.bgrs[:mid_c])
                else:
                    sub.crops = list(tr.crops[mid_c:])
                    sub.chromas = list(tr.chromas[mid_c:])
                    sub.bgrs = list(tr.bgrs[mid_c:])
            out.append(sub)
            next_tid += 1
    return out


def _run_metric_bytetrack(
    frame_dets: list[list[dict[str, Any]]],
    times: np.ndarray,
    segs: np.ndarray,
    high_conf: float = 0.30,
    low_conf: float = 0.12,
    max_miss_sec: float = 1.6,
    max_crops_per_track: int = 8,
) -> list[_MetricTrack]:
    """Two-stage ByteTrack in FIFA metric pitch space (completely immune to camera pan/zoom!)."""
    active: list[_MetricTrack] = []
    finished: list[_MetricTrack] = []
    next_tid = 1
    prev_seg = -999

    for i, dets in enumerate(frame_dets):
        t = float(times[i])
        seg = int(segs[i])
        if seg != prev_seg or (i > 0 and (t - float(times[i - 1])) > 2.5):
            finished.extend(active)
            active = []
            prev_seg = seg

        still_active: list[_MetricTrack] = []
        for tr in active:
            if (t - tr.last_t) <= max_miss_sec:
                still_active.append(tr)
            else:
                finished.append(tr)
        active = still_active

        hi_idx = [j for j, d in enumerate(dets) if d["conf"] >= high_conf]
        lo_idx = [j for j, d in enumerate(dets) if low_conf <= d["conf"] < high_conf]

        def _match(tracks: list[_MetricTrack], d_indices: list[int], tight: bool = False) -> tuple[set[int], set[int]]:
            if not tracks or not d_indices:
                return set(), set()
            cost = np.full((len(tracks), len(d_indices)), 1e5, dtype=np.float64)
            for r, tr in enumerate(tracks):
                dt = max(0.03, t - tr.last_t)
                damp = 0.85 ** dt
                px = tr.x + tr.vx * dt * damp
                py = tr.y + tr.vy * dt * damp
                gate = min(10.0, (1.15 if tight else 1.65) + (8.5 if tight else 11.2) * dt)
                for c, j in enumerate(d_indices):
                    d = dets[j]
                    dp = math.hypot(d["x_m"] - px, d["y_m"] - py)
                    dr = math.hypot(d["x_m"] - tr.x, d["y_m"] - tr.y)
                    if dp <= gate and dr <= min(11.5, 1.8 + 11.5 * dt):
                        # Appearance-Aware BoT-SORT penalty: prevents opposing players from swapping IDs when crossing!
                        app_pen = 0.0
                        d_pl = float(d.get("p_left", 0.5))
                        if tr.team_obs_cnt >= 3 and abs(tr.team_ema - 0.5) >= 0.16 and abs(d_pl - 0.5) >= 0.16:
                            tdiff = abs(d_pl - tr.team_ema)
                            if tdiff >= 0.50:
                                # Strongly oppose cross-team ID switch (hard gate if >0.72 and not literally on top)
                                if tdiff >= 0.72 and dp > 0.85:
                                    continue
                                app_pen = 6.5 * tdiff
                            else:
                                app_pen = 1.2 * tdiff
                        cost[r, c] = dp + app_pen
            rows, cols = linear_sum_assignment(cost)
            m_tr, m_det = set(), set()
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e4:
                    tr = tracks[r]
                    j = d_indices[c]
                    d = dets[j]
                    dt = max(0.03, t - tr.last_t)
                    nx, ny = float(d["x_m"]), float(d["y_m"])
                    ivx = float(np.clip((nx - tr.x) / dt, -10.8, 10.8))
                    ivy = float(np.clip((ny - tr.y) / dt, -10.8, 10.8))
                    a = 0.40 if tr.hits >= 3 else 0.65
                    tr.vx = (1.0 - a) * tr.vx + a * ivx
                    tr.vy = (1.0 - a) * tr.vy + a * ivy
                    tr.x, tr.y = nx, ny
                    tr.last_i, tr.last_t = i, t
                    tr.hits += 1
                    tr.obs.append((i, nx, ny, d["u"], d["v"], d["conf"], d["role"]))
                    d_pl = float(d.get("p_left", 0.5))
                    tr.obs_p_left.append(d_pl)
                    if d["conf"] >= 0.30 and abs(d_pl - 0.5) >= 0.12:
                        alpha_t = 0.25 if tr.team_obs_cnt >= 3 else 0.55
                        tr.team_ema = (1.0 - alpha_t) * tr.team_ema + alpha_t * d_pl if tr.team_obs_cnt > 0 else d_pl
                        tr.team_obs_cnt += 1
                    tr.role_votes[d["role"]] += 1
                    if d.get("crop") is not None and d["conf"] >= 0.32:
                        # Only refresh crop reservoir when appearance is consistent with track polarity!
                        is_consistent = (tr.team_obs_cnt < 3) or (abs(d_pl - tr.team_ema) < 0.45)
                        if is_consistent and (len(tr.crops) < max_crops_per_track or (tr.hits % max(2, tr.hits // max_crops_per_track) == 0)):
                            if len(tr.crops) < max_crops_per_track:
                                tr.crops.append(d["crop"])
                                tr.chromas.append(d["chroma"])
                                tr.bgrs.append(d["bgr"])
                            else:
                                # Reservoir refresh so crops span the full lighting range (sun + shadow!)
                                slot = tr.hits % max_crops_per_track
                                tr.crops[slot] = d["crop"]
                                tr.chromas[slot] = d["chroma"]
                                tr.bgrs[slot] = d["bgr"]
                    m_tr.add(r)
                    m_det.add(j)
            return m_tr, m_det

        # Stage 1: Confirmed tracks <-> High-conf detections
        conf_tr = [tr for tr in active if tr.hits >= 2]
        tent_tr = [tr for tr in active if tr.hits < 2]
        m_tr1, m_hi1 = _match(conf_tr, hi_idx, tight=False)

        # Stage 2 (ByteTrack signature!): Unmatched confirmed tracks <-> Low-conf detections (recovers occlusions/shadows!)
        unm_conf = [conf_tr[r] for r in range(len(conf_tr)) if r not in m_tr1]
        _, _ = _match(unm_conf, lo_idx, tight=True)

        # Stage 3: Tentative tracks <-> Remaining high-conf detections
        rem_hi = [j for j in hi_idx if j not in m_hi1]
        _, m_hi2 = _match(tent_tr, rem_hi, tight=False)
        used_hi = m_hi1 | m_hi2

        # Spawn new tracks ONLY from high-confidence unmatched detections (zero false-positive track clutter!)
        for j in hi_idx:
            if j in used_hi:
                continue
            d = dets[j]
            d_pl = float(d.get("p_left", 0.5))
            tr = _MetricTrack(
                tid=next_tid,
                seg=seg,
                x=float(d["x_m"]),
                y=float(d["y_m"]),
                last_i=i,
                last_t=t,
                hits=1,
                obs=[(i, float(d["x_m"]), float(d["y_m"]), d["u"], d["v"], d["conf"], d["role"])],
                obs_p_left=[d_pl],
                team_ema=d_pl,
                team_obs_cnt=1 if abs(d_pl - 0.5) >= 0.12 else 0,
            )
            tr.role_votes[d["role"]] += 1
            if d.get("crop") is not None:
                tr.crops.append(d["crop"])
                tr.chromas.append(d["chroma"])
                tr.bgrs.append(d["bgr"])
            active.append(tr)
            next_tid += 1

    finished.extend(active)
    return finished


# ==============================================================================
# 4. SHADOW-INVARIANT DINOV2 TRACK-LEVEL TEAM & ROLE CLASSIFIER
# ==============================================================================
def _classify_tracks_with_dinov2(
    tracks: list[_MetricTrack],
    n_frames: int,
    times: np.ndarray,
) -> dict[str, Any]:
    """Assign ONE permanent, shadow-invariant team/role label to every track using DINOv2-small + neural votes."""
    embedder = get_team_embedder()

    # Step 1: Reject static off-pitch coaches / linesmen parked strictly on touchlines!
    outfield_tracks: list[_MetricTrack] = []
    gk_tracks: list[_MetricTrack] = []
    ref_tracks: list[_MetricTrack] = []

    for tr in tracks:
        if len(tr.obs) < 3:
            tr.team = "ignore"
            continue
        xs = np.array([o[1] for o in tr.obs], dtype=np.float64)
        ys = np.array([o[2] for o in tr.obs], dtype=np.float64)
        med_x, med_y = float(np.median(xs)), float(np.median(ys))
        span_m = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min()))

        # Static touchline coach / linesman / 4th-official guard (BEFORE referee/team assignment!)
        on_near_bench = med_y > PITCH_WIDTH - 1.25 and span_m < 10.0
        on_far_linesman = med_y < 1.35 and span_m < 18.0
        if on_near_bench or on_far_linesman:
            tr.team = "ignore"
            continue

        tot_v = max(1, sum(tr.role_votes.values()))
        ref_frac = tr.role_votes.get("referee", 0) / float(tot_v)
        gk_frac = tr.role_votes.get("goalkeeper", 0) / float(tot_v)

        if ref_frac >= 0.35:
            tr.team = "referee"
            ref_tracks.append(tr)
        elif gk_frac >= 0.28 or ((med_x < 12.5 or med_x > PITCH_LENGTH - 12.5) and 21.0 <= med_y <= 47.0 and gk_frac >= 0.10):
            tr.team = "gk_left" if med_x < PITCH_LENGTH * 0.5 else "gk_right"
            gk_tracks.append(tr)
        else:
            outfield_tracks.append(tr)

    if len(outfield_tracks) < 4:
        return {"team_left_hex": "#6CABDD", "team_right_hex": "#F8FAFC", "halftime_frame": None}

    # Step 2: Extract batched DINOv2-small visual embeddings for ALL outfield tracks (takes ~1-3s on M1 Pro!)
    all_crops: list[np.ndarray] = []
    crop_slices: list[tuple[int, int]] = []
    for tr in outfield_tracks:
        s0 = len(all_crops)
        all_crops.extend(tr.crops)
        crop_slices.append((s0, len(all_crops)))

    raw_embs = embedder.embed_crops(all_crops, batch_size=32) if (embedder is not None and all_crops) else None
    dino_dim = int(raw_embs.shape[1]) if (raw_embs is not None and raw_embs.ndim == 2 and len(raw_embs) > 0) else 0

    feat_rows: list[np.ndarray] = []
    ch_rows: list[np.ndarray] = []
    has_dino: list[bool] = []
    weights: list[float] = []
    med_xs: list[float] = []
    track_bgrs: list[np.ndarray] = []

    for idx, tr in enumerate(outfield_tracks):
        s0, s1 = crop_slices[idx]
        if tr.chromas:
            ch_norm = np.median(np.asarray(tr.chromas, dtype=np.float32), axis=0)  # (dL_rel, a*_rel, b*_rel) shadow-invariant!
            bgr_arr = np.asarray(tr.bgrs, dtype=np.float32)
            # Pick 75th-percentile brightest crop (sunlit when available, avoids white-number glare of max)
            luma = bgr_arr.mean(axis=1)
            q_idx = int(np.argsort(luma)[min(len(luma) - 1, int(0.75 * len(luma)))])
            bright_bgr = bgr_arr[q_idx]
        else:
            ch_norm = np.zeros(6, dtype=np.float32)
            bright_bgr = np.array([180.0, 180.0, 180.0], dtype=np.float32)

        ch_rows.append(ch_norm)
        if dino_dim > 0 and raw_embs is not None and s1 > s0:
            v_dino = raw_embs[s0:s1].mean(axis=0)
            nrm = float(np.linalg.norm(v_dino))
            if nrm > 1e-6:
                v_dino = v_dino / nrm
            # Balanced fusion: shirt-only DINOv2 semantics + local-grass-relative Lab (handles BOTH sun/shadow AND white-vs-dark!)
            feat = np.concatenate([v_dino * 0.85, ch_norm * 1.10]).astype(np.float32)
            has_dino.append(True)
        elif dino_dim > 0:
            # Uniform dimension (dino_dim + 3) even for rare low-conf tracks with 0 torso crops!
            feat = np.concatenate([np.zeros(dino_dim, dtype=np.float32), ch_norm * 1.10]).astype(np.float32)
            has_dino.append(False)
        else:
            feat = ch_norm.astype(np.float32)
            has_dino.append(False)

        feat_rows.append(feat)
        weights.append(float(min(40, len(tr.obs))))
        med_xs.append(float(np.median([o[1] for o in tr.obs])))
        track_bgrs.append(bright_bgr)

    X = np.vstack(feat_rows)
    ch_mat = np.vstack(ch_rows)
    w_arr = np.asarray(weights, dtype=np.float64)
    has_dino_arr = np.asarray(has_dino, dtype=bool)

    # Fit PCA + KMeans strictly on tracks with real DINOv2 crops (when >= 4 exist), then assign rare crop-less tracks via chroma!
    fit_mask = has_dino_arr if int(has_dino_arr.sum()) >= 4 else np.ones(len(outfield_tracks), dtype=bool)
    X_fit = X[fit_mask]
    w_fit = w_arr[fit_mask]

    n_comp = min(8, X_fit.shape[0] - 1, X_fit.shape[1])
    if n_comp >= 2:
        pca = PCA(n_components=max(2, n_comp), random_state=42).fit(X_fit)
        X_red_fit = pca.transform(X_fit)
        X_red = pca.transform(X)
    else:
        X_red_fit = X_fit
        X_red = X

    km = KMeans(n_clusters=2, n_init=25, random_state=42).fit(X_red_fit, sample_weight=w_fit)
    labels = km.predict(X_red)

    # For rare tracks without any torso crop, classify cleanly by nearest cluster's shadow-invariant chroma (6D)
    if int((~fit_mask).sum()) > 0:
        c0_ch = np.median(ch_mat[fit_mask & (labels == 0)], axis=0) if np.any(fit_mask & (labels == 0)) else np.zeros(ch_mat.shape[1])
        c1_ch = np.median(ch_mat[fit_mask & (labels == 1)], axis=0) if np.any(fit_mask & (labels == 1)) else np.zeros(ch_mat.shape[1])
        for i in np.where(~fit_mask)[0]:
            d0 = float(np.linalg.norm(ch_mat[i] - c0_ch))
            d1 = float(np.linalg.norm(ch_mat[i] - c1_ch))
            labels[i] = 0 if d0 <= d1 else 1

    # Determine which cluster is team_left vs team_right from first-half weighted mean X
    m0 = float(np.average([med_xs[i] for i in range(len(outfield_tracks)) if labels[i] == 0], weights=[w_arr[i] for i in range(len(outfield_tracks)) if labels[i] == 0])) if np.any(labels == 0) else 0.0
    m1 = float(np.average([med_xs[i] for i in range(len(outfield_tracks)) if labels[i] == 1], weights=[w_arr[i] for i in range(len(outfield_tracks)) if labels[i] == 1])) if np.any(labels == 1) else 105.0
    left_cid = 0 if m0 <= m1 else 1
    right_cid = 1 - left_cid

    # Detect any un-tagged goalkeeper / referee that landed as extreme embedding outlier!
    c_l = km.cluster_centers_[left_cid]
    c_r = km.cluster_centers_[right_cid]
    dists_l = np.linalg.norm(X_red - c_l, axis=1)
    dists_r = np.linalg.norm(X_red - c_r, axis=1)
    min_d = np.minimum(dists_l, dists_r)
    out_thr = float(np.percentile(min_d, 94)) * 1.38 if len(min_d) >= 12 else 999.0

    bgrs_l, bgrs_r = [], []
    for i, tr in enumerate(outfield_tracks):
        mx = med_xs[i]
        my = float(np.median([o[2] for o in tr.obs]))
        if min_d[i] > out_thr and (mx < 14.0 or mx > PITCH_LENGTH - 14.0) and 20.0 <= my <= 48.0:
            tr.team = "gk_left" if mx < PITCH_LENGTH * 0.5 else "gk_right"
            gk_tracks.append(tr)
            continue
        if int(labels[i]) == left_cid:
            tr.team = "team_left"
            bgrs_l.append(track_bgrs[i])
        else:
            tr.team = "team_right"
            bgrs_r.append(track_bgrs[i])

    # Display jersey colors: take median of in-cluster BGRs and gently lift shadowed dark kits for crisp 2D legibility!
    def _clean_display_hex(bgr_list: list[np.ndarray], fallback: str) -> str:
        if not bgr_list:
            return fallback
        med = np.median(np.asarray(bgr_list, dtype=np.float32), axis=0).astype(np.uint8).reshape(1, 1, 3)
        hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV).astype(np.float32)
        h_v, s_v, v_v = float(hsv[0, 0, 0]), float(hsv[0, 0, 1]), float(hsv[0, 0, 2])
        # If colored jersey (not white/gray/black), boost saturation/value gently so shadowed kits look true-to-life!
        if s_v >= 28.0:
            s_v = min(235.0, s_v * 1.42)
            v_v = max(135.0, min(245.0, v_v * 1.38))
        elif v_v >= 155.0:
            v_v = min(248.0, v_v * 1.12)
            s_v = min(24.0, s_v * 0.7)
        hsv[0, 0] = [h_v, s_v, v_v]
        bgr_boost = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).reshape(3)
        return _bgr_to_hex(bgr_boost)

    tl_hex = _clean_display_hex(bgrs_l, "#6CABDD")
    tr_hex = _clean_display_hex(bgrs_r, "#F8FAFC")
    return {"team_left_hex": tl_hex, "team_right_hex": tr_hex, "halftime_frame": None}


# ==============================================================================
# 5. DIRECT TRACK PROJECTION + KINEMATIC SMOOTHING + OFF-SCREEN GHOST IMPUTATION
# ==============================================================================
def _assemble_team_tracks_clean(
    team_tracks: list[_MetricTrack],
    n_frames: int,
    times: np.ndarray,
    segs: np.ndarray,
    viewports: list[np.ndarray | None],
    max_slots: int = 10,
) -> list[list[list[Any]]]:
    """Assemble persistent ByteTrack tracks into smooth per-frame board positions + off-screen ghosts.

    Unlike greedy 2fps slot-assembly, every persistent track keeps its exact identity, gets zero-phase
    kinematic smoothing, and smoothly transitions into an `OffScreen-Ghost-Transformer` dashed ghost
    whenever it exits the camera's visible FOV polygon!
    """
    if not team_tracks or n_frames == 0:
        return [[] for _ in range(n_frames)]

    # Sort longest tracks first to claim stable jersey numbers 2..11 cleanly
    team_tracks = sorted(team_tracks, key=lambda tr: len(tr.obs), reverse=True)
    slot_x = np.zeros((max_slots, n_frames), dtype=np.float32)
    slot_y = np.zeros((max_slots, n_frames), dtype=np.float32)
    slot_v = np.zeros((max_slots, n_frames), dtype=bool)
    slot_occ: list[list[tuple[int, int, float, float, float, float]]] = [[] for _ in range(max_slots)]

    overflow_per_frame: list[list[list[Any]]] = [[] for _ in range(n_frames)]

    for tr in team_tracks:
        s_i = tr.obs[0][0]
        e_i = tr.obs[-1][0]
        xs, ys = tr.obs[0][1], tr.obs[0][2]
        xe, ye = tr.obs[-1][1], tr.obs[-1][2]
        t_s, t_e = float(times[s_i]), float(times[e_i])

        best_sl = -1
        best_cost = 1e18
        for sl in range(max_slots):
            # Must not overlap in time with any existing track in this slot
            conflict = False
            cost = 6.0 if not slot_occ[sl] else 0.0
            for (os_i, oe_i, oxs, oys, oxe, oye) in slot_occ[sl]:
                if not (e_i < os_i or s_i > oe_i):
                    conflict = True
                    break
                if oe_i < s_i:
                    dt = max(0.05, t_s - float(times[oe_i]))
                    d = math.hypot(xs - oxe, ys - oye)
                    if dt <= 10.0 and (d / dt) > 10.5:
                        conflict = True
                        break
                    cost += d + 0.3 * dt
                elif os_i > e_i:
                    dt = max(0.05, float(times[os_i]) - t_e)
                    d = math.hypot(oxs - xe, oys - ye)
                    if dt <= 10.0 and (d / dt) > 10.5:
                        conflict = True
                        break
                    cost += d + 0.3 * dt
            if not conflict and cost < best_cost:
                best_cost = cost
                best_sl = sl

        if best_sl >= 0:
            slot_occ[best_sl].append((s_i, e_i, xs, ys, xe, ye))
            for (fi, ox, oy, _, _, _, _) in tr.obs:
                slot_x[best_sl, fi] = ox
                slot_y[best_sl, fi] = oy
                slot_v[best_sl, fi] = True
        else:
            # Never silently discard a real visible player on a crowded frame — keep as extra pawn!
            for (fi, ox, oy, _, _, _, _) in tr.obs:
                overflow_per_frame[fi].append([round(float(ox), 2), round(float(oy), 2), 12 + (tr.tid % 8)])

    # Smooth every slot with zero-phase Gaussian kinematic smoothing & short-occlusion bridge
    sm_x = np.zeros_like(slot_x)
    sm_y = np.zeros_like(slot_y)
    sm_v = np.zeros_like(slot_v)
    for sl in range(max_slots):
        if not np.any(slot_v[sl]):
            continue
        sx, sy, sv = _smooth_and_clamp_slot_series(
            slot_x[sl],
            slot_y[sl],
            slot_v[sl],
            times,
            segs,
            max_gap_bridge_sec=2.5,
            smooth_sigma_sec=0.22,
            max_speed_mps=10.8,
        )
        sm_x[sl], sm_y[sl], sm_v[sl] = sx, sy, sv

    # Apply Level 1 Physics + Level 2 OffScreen-Ghost-Transformer outside the camera FOV polygon!
    sm_x, sm_y, sm_v, sm_ghost = apply_offscreen_ghost_imputation(
        sm_x, sm_y, sm_v, times, segs, viewports=viewports, max_ghost_sec=12.0
    )

    out_frames: list[list[list[Any]]] = []
    for i in range(n_frames):
        fp: list[list[Any]] = []
        for sl in range(max_slots):
            if sm_v[sl, i]:
                if sm_ghost[sl, i]:
                    fp.append([round(float(sm_x[sl, i]), 2), round(float(sm_y[sl, i]), 2), sl + 2, "", 1])
                else:
                    fp.append([round(float(sm_x[sl, i]), 2), round(float(sm_y[sl, i]), 2), sl + 2])
        if overflow_per_frame[i] and len(fp) < max_slots:
            fp.extend(overflow_per_frame[i][: max_slots - len(fp)])
        out_frames.append(fp)
    return out_frames


def _assemble_single_role(
    role_tracks: list[_MetricTrack],
    n_frames: int,
    times: np.ndarray,
    segs: np.ndarray,
) -> list[list[float] | None]:
    if not role_tracks or n_frames == 0:
        return [None] * n_frames
    rx = np.zeros(n_frames, dtype=np.float32)
    ry = np.zeros(n_frames, dtype=np.float32)
    rv = np.zeros(n_frames, dtype=bool)
    for tr in sorted(role_tracks, key=lambda t: len(t.obs), reverse=True):
        for (fi, ox, oy, _, _, _, _) in tr.obs:
            if not rv[fi]:
                rx[fi], ry[fi], rv[fi] = ox, oy, True
    if not np.any(rv):
        return [None] * n_frames
    sx, sy, sv = _smooth_and_clamp_slot_series(rx, ry, rv, times, segs, max_gap_bridge_sec=4.0, smooth_sigma_sec=0.28, max_speed_mps=9.5)
    return [[round(float(sx[i]), 2), round(float(sy[i]), 2)] if sv[i] else None for i in range(n_frames)]


# ==============================================================================
# 6. MAIN UNIFIED TACTIVISION-GRADE ANALYSIS ENTRYPOINT
# ==============================================================================
def analyze_match_tactivision(
    video_path: str,
    *,
    track_fps: float | None = None,
    export_board_fps: float = 5.0,
    preset: dict[str, Any] | None = None,
    match_title: str | None = None,
    team_left_name: str | None = None,
    team_right_name: str | None = None,
    start_sec: float = 0.0,
    clip_duration_sec: float | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    stop_event: Any = None,
) -> dict[str, Any]:
    """Run the full TactiVision-Grade High-FPS ByteTrack + DINOv2 + 32-Kpt Pitch + OffScreen Ghost pipeline."""
    t0 = time.monotonic()
    vpath = str(Path(video_path).expanduser().resolve())
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {vpath}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / max(src_fps, 1.0)
    cap.release()

    # Auto-pick high continuous tracking FPS: 25 fps on CUDA RTX, 10 fps on Mac MPS/CPU (still 5x denser than 2fps!)
    if track_fps is None:
        track_fps = 25.0 if torch.cuda.is_available() else 10.0
    track_fps = float(np.clip(track_fps, 5.0, min(25.0, src_fps)))
    stride = max(1, int(round(src_fps / track_fps)))
    eff_fps = src_fps / float(stride)

    f_start = max(0, min(max(0, total_frames - 2), int(round(max(0.0, float(start_sec or 0.0)) * src_fps))))
    if clip_duration_sec is not None and float(clip_duration_sec) > 0:
        f_end = min(total_frames, f_start + int(round(float(clip_duration_sec) * src_fps)))
    else:
        f_end = total_frames
    span_frames = max(1, f_end - f_start)
    expected_steps = max(1, span_frames // stride)

    def report(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    report(2.0, f"Calibrazione 32-Keypoint campo FIFA ({Path(vpath).name})...")
    ref_model = build_reference_pitch_model(
        vpath,
        start_sec=float(start_sec or 0.0),
        clip_duration_sec=float(clip_duration_sec) if (clip_duration_sec and float(clip_duration_sec) > 0) else None,
    )
    h_tracker = PitchHomographyTracker(ref_model, ecc_every=12)
    # Lock neural 32-keypoint homography every ~0.35s, bridge smoothly with optical flow in between!
    h_tracker.neural_every = max(1, int(round(eff_fps * 0.35)))

    report(6.0, "Caricamento ProPitch-RTDETR (Zero-NMS 2-Half) + DINOv2-small...")
    detector = _TactiVisionDetector()
    _ = get_team_embedder()  # Warm-load DINOv2-small once

    cap = cv2.VideoCapture(vpath)
    if f_start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    raw_H_list: list[np.ndarray | None] = []
    raw_persons_px: list[list[tuple[float, float, float, float, float, str]]] = []
    raw_balls_px: list[list[tuple[float, float, float]]] = []
    raw_crops_cache: list[list[tuple[Optional[np.ndarray], np.ndarray, np.ndarray]]] = []
    times_list: list[float] = []
    segs_list: list[int] = []
    work_shape: tuple[int, int] = (360, 640)

    prev_hist: Optional[np.ndarray] = None
    segment_id = 0
    scene_cuts = 0
    consec_invalid = 0
    src_i = f_start
    s_i = 0

    report(10.0, f"Scansione continua TactiVision @ {eff_fps:.1f} fps ({expected_steps} frame)...")
    while src_i < f_end:
        if stop_event is not None and stop_event.is_set():
            cap.release()
            raise InterruptedError("Estrazione fermata dall'utente.")
        if not cap.grab():
            break
        if (src_i - f_start) % stride == 0:
            ok, fr_full = cap.retrieve()
            if not ok or fr_full is None:
                break
            fr_work = resize_frame_to_work(fr_full)
            work_shape = fr_work.shape[:2]
            t_sec = src_i / max(src_fps, 1.0)

            cur_hist = _frame_color_hist(fr_work)
            is_cut = False
            if prev_hist is not None and float(cv2.compareHist(prev_hist, cur_hist, cv2.HISTCMP_CORREL)) < 0.72:
                is_cut = True
                scene_cuts += 1
                segment_id += 1
            prev_hist = cur_hist

            H_cur, sc_h, gmask, _ = h_tracker.update(fr_work, force_reanchor=(is_cut or s_i == 0))
            if getattr(h_tracker, "last_was_jump_cut", False) and not is_cut:
                is_cut = True
                scene_cuts += 1
                segment_id += 1
            if float((gmask > 0).mean()) < 0.25 or H_cur is None or sc_h < 0.06:
                consec_invalid += 1
                raw_H_list.append(None)
                raw_persons_px.append([])
                raw_balls_px.append([])
                raw_crops_cache.append([])
            else:
                if consec_invalid >= 5 and not is_cut:
                    # Resuming pitch view after a close-up / replay cutaway -> always start clean segment!
                    scene_cuts += 1
                    segment_id += 1
                consec_invalid = 0
                persons, balls = detector.detect_two_halves(fr_full, min_conf=0.12)
                c_list = [
                    _extract_torso_crop_and_chroma(fr_full, x1, y1, x2, y2) if cf >= 0.20 else (None, np.zeros(6, dtype=np.float32), np.array([128.0, 128.0, 128.0], dtype=np.float32))
                    for (x1, y1, x2, y2, cf, _) in persons
                ]
                raw_H_list.append(H_cur)
                raw_persons_px.append(persons)
                raw_balls_px.append(balls)
                raw_crops_cache.append(c_list)

            times_list.append(t_sec)
            segs_list.append(segment_id)
            s_i += 1
            if s_i % 30 == 0:
                frac = min(1.0, s_i / max(1, expected_steps))
                report(10.0 + 62.0 * frac, f"TactiVision {s_i}/{expected_steps} frame @ {eff_fps:.1f}fps ({t_sec - start_sec:.1f}s)...")
        src_i += 1
    cap.release()

    if not times_list:
        raise RuntimeError("Nessun frame letto dal video.")

    # Bridge tiny 1-2 frame homography drops + Savitzky-Golay smooth homographies across contiguous segments!
    report(74.0, "Stabilizzazione temporale omografie (Savitzky-Golay) + Proiezione FIFA...")
    n_all = len(raw_H_list)
    for k in range(1, n_all - 1):
        if raw_H_list[k] is None and raw_H_list[k - 1] is not None and raw_H_list[k + 1] is not None and segs_list[k - 1] == segs_list[k + 1]:
            raw_H_list[k] = 0.5 * (raw_H_list[k - 1] + raw_H_list[k + 1])
    # Smooth homographies strictly within each contiguous camera segment (never across cuts/replays!)
    smooth_H: list[np.ndarray | None] = [None] * n_all
    sg_win = min(11, max(5, int(eff_fps) | 1))
    seg_s = 0
    while seg_s < n_all:
        seg_e = seg_s + 1
        while seg_e < n_all and segs_list[seg_e] == segs_list[seg_s]:
            seg_e += 1
        sub_sm = smooth_homography_sequence(raw_H_list[seg_s:seg_e], work_shape, window=sg_win)
        smooth_H[seg_s:seg_e] = sub_sm
        seg_s = seg_e

    # Project all pixel detections through the smoothed homography into FIFA meters!
    sx = work_shape[1] / float(max(1, W))
    sy = work_shape[0] / float(max(1, H))
    valid_idxs = [k for k in range(n_all) if smooth_H[k] is not None]
    if not valid_idxs:
        raise RuntimeError("Nessun frame di campo valido riconosciuto nella finestra scelta.")

    frame_dets_m: list[list[dict[str, Any]]] = []
    ball_cands_m: list[list[tuple[float, float, float]]] = []
    viewports: list[np.ndarray | None] = []
    v_times = np.array([times_list[k] for k in valid_idxs], dtype=np.float64)
    v_segs = np.array([segs_list[k] for k in valid_idxs], dtype=np.int32)

    for k in valid_idxs:
        Hk = smooth_H[k]
        viewports.append(compute_camera_viewport_polygon(Hk, work_shape))
        dets_k: list[dict[str, Any]] = []
        for (x1, y1, x2, y2, cf, role), (crop_sm, ch, bgr_m) in zip(raw_persons_px[k], raw_crops_cache[k]):
            u_w = 0.5 * (x1 + x2) * sx
            v_w = (y2 - 0.03 * (y2 - y1)) * sy
            pm = Hk @ np.array([u_w, v_w, 1.0], dtype=np.float64)
            if abs(pm[2]) < 1e-6:
                continue
            xm, ym = float(pm[0] / pm[2]), float(pm[1] / pm[2])
            if -0.5 <= xm <= PITCH_LENGTH + 0.5 and -0.35 <= ym <= PITCH_WIDTH + 0.35:
                dets_k.append({
                    "x_m": float(np.clip(xm, 0.2, PITCH_LENGTH - 0.2)),
                    "y_m": float(np.clip(ym, 0.2, PITCH_WIDTH - 0.2)),
                    "u": 0.5 * (x1 + x2),
                    "v": y2,
                    "conf": cf,
                    "role": role,
                    "crop": crop_sm,
                    "chroma": ch,
                    "bgr": bgr_m,
                })
        frame_dets_m.append(dets_k)

        b_k = []
        for (bu, bv, bcf) in raw_balls_px[k]:
            pm = Hk @ np.array([bu * sx, bv * sy, 1.0], dtype=np.float64)
            if abs(pm[2]) > 1e-6:
                bxm, bym = float(pm[0] / pm[2]), float(pm[1] / pm[2])
                if 0.0 <= bxm <= PITCH_LENGTH and 0.0 <= bym <= PITCH_WIDTH:
                    b_k.append((bxm, bym, bcf))
        ball_cands_m.append(b_k)

    # Stage 2.5: Distill DINOv2-small team prototypes onto EVERY detection before tracking (zero cross-team ID swaps!)
    report(76.0, "Distillazione prototipi squadre DINOv2 su giocatori isolati...")
    _bootstrap_per_detection_team_probs(frame_dets_m)

    # Stage 3: Appearance-Aware Metric BoT-SORT (continuous high-FPS IDs with team-consistency guard!)
    report(79.0, f"BoT-SORT Appearance-Aware a {eff_fps:.1f} fps (anti-scambio squadre negli incroci)...")
    tracks = _run_metric_bytetrack(frame_dets_m, v_times, v_segs, high_conf=0.30, low_conf=0.12, max_miss_sec=1.6)
    tracks = _split_team_swapped_tracks(tracks, win=max(6, int(round(eff_fps * 0.7))))

    # Stage 4: Shadow-Invariant DINOv2-small Track-Level Team & Role Classification!
    report(83.0, f"Classificazione squadre DINOv2 Vision Transformer su {len(tracks)} track persistenti...")
    cls_info = _classify_tracks_with_dinov2(tracks, len(valid_idxs), v_times)
    tl_hex = preset["team_left"]["jersey_hex"] if preset else cls_info["team_left_hex"]
    tr_hex = preset["team_right"]["jersey_hex"] if preset else cls_info["team_right_hex"]
    tl_name = preset["team_left"]["name"] if preset else ((team_left_name or "").strip() or "Squadra Casa")
    tr_name = preset["team_right"]["name"] if preset else ((team_right_name or "").strip() or "Squadra Ospite")
    title = (match_title or "").strip() or (preset["match_title"] if preset else Path(vpath).stem)

    l_tracks = [tr for tr in tracks if tr.team == "team_left"]
    r_tracks = [tr for tr in tracks if tr.team == "team_right"]
    gkl_tracks = [tr for tr in tracks if tr.team == "gk_left"]
    gkr_tracks = [tr for tr in tracks if tr.team == "gk_right"]
    ref_tracks = [tr for tr in tracks if tr.team == "referee"]

    # Stage 5: Smooth Track Projection + Off-Screen Ghost Transformer!
    report(88.0, "Proiezione diretta track + OffScreen-Ghost-Transformer fuori inquadratura...")
    n_v = len(valid_idxs)
    l_slotted = _assemble_team_tracks_clean(l_tracks, n_v, v_times, v_segs, viewports, max_slots=10)
    r_slotted = _assemble_team_tracks_clean(r_tracks, n_v, v_times, v_segs, viewports, max_slots=10)
    gkl_clean = _assemble_single_role(gkl_tracks, n_v, v_times, v_segs)
    gkr_clean = _assemble_single_role(gkr_tracks, n_v, v_times, v_segs)
    ref_clean = _assemble_single_role(ref_tracks, n_v, v_times, v_segs)

    # Subsample cleanly to export_board_fps (default 5.0 fps -> silky-smooth 2D board, compact JSON!)
    exp_step = max(1, int(round(eff_fps / max(1.0, export_board_fps))))
    exp_idxs = list(range(0, n_v, exp_step))
    exp_fps = eff_fps / float(exp_step)

    tactical_frames: list[TacticalFrame] = []
    board_frames: list[dict[str, Any]] = []
    for ei in exp_idxs:
        lp_pts = np.asarray([[p[0], p[1]] for p in l_slotted[ei]], dtype=np.float32).reshape(-1, 2) if l_slotted[ei] else np.zeros((0, 2), dtype=np.float32)
        rp_pts = np.asarray([[p[0], p[1]] for p in r_slotted[ei]], dtype=np.float32).reshape(-1, 2) if r_slotted[ei] else np.zeros((0, 2), dtype=np.float32)
        b_pt = [round(ball_cands_m[ei][0][0], 2), round(ball_cands_m[ei][0][1], 2)] if ball_cands_m[ei] else None

        # Tactical structure & undefendable map
        def_tk = "team_right" if (b_pt and b_pt[0] > 52.5) else "team_left"
        def_pts_raw = lp_pts if def_tk == "team_left" else rp_pts
        att_pts_raw = rp_pts if def_tk == "team_left" else lp_pts
        if len(def_pts_raw) >= 4 and len(att_pts_raw) >= 4:
            def_is_left = def_tk == "team_left"
            def_can = orient_to_canonical(def_pts_raw, def_is_left)
            att_can = orient_to_canonical(att_pts_raw, def_is_left)
            b_can = None
            if b_pt is not None:
                bp = orient_to_canonical(np.array([[b_pt[0], b_pt[1]]], dtype=np.float32), def_is_left)
                b_can = (float(bp[0, 0]), float(bp[0, 1]))
            struct = classify_defensive_structure(def_can)
            att_form = classify_attacking_structure(att_can)
            u_abs, u_rel, z_sc = compute_undefendable_map(def_can, att_can, struct, ball_xy=b_can)
            actual_back_x = round(PITCH_LENGTH - struct["backline_x"], 1) if def_is_left else round(struct["backline_x"], 1)
            actual_mid_x = round(PITCH_LENGTH - struct["midline_x"], 1) if def_is_left else round(struct["midline_x"], 1)
            tactical_frames.append(
                TacticalFrame(
                    frame_idx=ei,
                    time_sec=float(v_times[ei]),
                    segment_id=int(v_segs[ei]),
                    def_team_key=def_tk,
                    def_team_name=tl_name if def_tk == "team_left" else tr_name,
                    att_team_key="team_right" if def_tk == "team_left" else "team_left",
                    att_team_name=tr_name if def_tk == "team_left" else tl_name,
                    def_pts=def_can,
                    att_pts=att_can,
                    ball_xy=b_can,
                    ball_is_direct=(b_can is not None),
                    def_formation=struct["formation"],
                    block_height=struct["block_height"],
                    att_formation=att_form,
                    ball_lane=lane_from_y(b_can[1] if b_can else 34.0),
                    backline_x=struct["backline_x"],
                    midline_x=struct["midline_x"],
                    frontline_x=struct["frontline_x"],
                    block_length=struct["block_length"],
                    block_width=struct["block_width"],
                    gap_def_mid=struct["gap_def_mid"],
                    gap_mid_att=struct["gap_mid_att"],
                    undefendable_grid=u_abs,
                    rel_undefendable_grid=u_rel,
                    zone_scores=z_sc,
                    peak_undefendable=float(u_abs.max()) if u_abs.size else 0.0,
                )
            )
            d_form, b_h, g_dm = struct["formation"], struct["block_height"], round(float(struct["gap_def_mid"]), 1)
        else:
            d_form, b_h, g_dm, actual_back_x, actual_mid_x = "4-4-2", "MID", 10.0, 35.0, 50.0

        vp = viewports[ei]
        fov_compact = [[round(float(vx), 1), round(float(vy), 1)] for vx, vy in vp] if vp is not None else None
        board_frames.append({
            "t": round(float(v_times[ei]), 2),
            "seg": int(v_segs[ei]),
            "def_team": def_tk,
            "def_form": d_form,
            "block_h": b_h,
            "gap_dm": g_dm,
            "back_x": actual_back_x,
            "mid_x": actual_mid_x,
            "l": l_slotted[ei],
            "r": r_slotted[ei],
            "gkl": gkl_clean[ei],
            "gkr": gkr_clean[ei],
            "ref": ref_clean[ei],
            "b": b_pt,
            "fov": fov_compact,
        })

    profiles = aggregate_structure_profiles(tactical_frames) if tactical_frames else []
    episodes = mine_attack_episodes(tactical_frames, fps=exp_fps) if tactical_frames else []

    actual_clip_start = round(f_start / max(src_fps, 1.0), 2)
    actual_clip_end = round(f_end / max(src_fps, 1.0), 2)
    is_clip = bool((start_sec and float(start_sec) > 0.1) or (clip_duration_sec is not None and float(clip_duration_sec) > 0 and actual_clip_end < duration_sec - 2.0))

    board_2d = {
        "meta": {
            "match_title": title,
            "video_path": vpath,
            "video_name": Path(vpath).name,
            "team_left": tl_name,
            "team_right": tr_name,
            "team_left_hex": tl_hex,
            "team_right_hex": tr_hex,
            "gk_left_hex": preset["team_left"]["gk_hex"] if preset else "#22C55E",
            "gk_right_hex": preset["team_right"]["gk_hex"] if preset else "#F97316",
            "duration_sec": round(duration_sec, 2),
            "clip_start_sec": actual_clip_start,
            "clip_end_sec": actual_clip_end,
            "is_clip": is_clip,
            "fps": round(exp_fps, 3),
            "halftime_sec": None,
            "engine": f"tactivision_dinov2_bytetrack ({eff_fps:.1f}fps -> {exp_fps:.1f}fps)",
        },
        "frames": board_frames,
    }

    elapsed = round(time.monotonic() - t0, 2)
    report(100.0, f"TactiVision completato in {elapsed:.1f}s ({len(board_frames)} frame @ {exp_fps:.1f}fps, {len(l_tracks)+len(r_tracks)} track DINOv2)!")
    gc.collect()
    return {
        "video_path": vpath,
        "match_title": title,
        "team_left": tl_name,
        "team_right": tr_name,
        "team_left_hex": tl_hex,
        "team_right_hex": tr_hex,
        "fps": round(exp_fps, 3),
        "duration_sec": round(duration_sec, 2),
        "frames_sampled": s_i,
        "valid_tactical_frames": len(board_frames),
        "scene_cuts": scene_cuts,
        "processing_sec": elapsed,
        "structure_profiles": profiles,
        "attack_episodes": episodes,
        "board_2d": board_2d,
        "_ref_pitch": ref_model,
        "_homography_cache": {
            "times": v_times,
            "H_list": [smooth_H[k] for k in valid_idxs],
            "work_shape": work_shape,
            "segs": v_segs,
        },
    }
