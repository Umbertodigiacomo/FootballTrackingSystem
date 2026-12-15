"""Match3D Studio — Pro Multi-Match GPU Dataset Squeezer (10+ Matches -> 20k+ RGB & 3-Frame Ball Patches).

Designed to run at blazing speed on Google Colab Cloud GPU (A100 / L4 / T4) or Windows NVIDIA RTX,
extracting TWO complementary, zero-posture, ultra-high-purity training datasets simultaneously from
a folder of diverse match videos (Tactical Cam + Broadcast TV, day/night, white/yellow/orange balls!):

  1. `propitch_det` (RGB 4-class football detector):
       0: player      (on-pitch outfielders, spectators/coaches strictly excluded)
       1: goalkeeper  (auto-identified via box proximity + kit color outlier)
       2: referee     (auto-identified via central pitch + kit color outlier)
       3: ball        (5-frame temporally & kinematically verified football + Hard Negative mining!)

  2. `proball_3frame` (1-class Spatiotemporal Motion-Comet Ball detector):
       Input image = camera-stabilized [Gray(t-1), Gray(t), Gray(t+1)] stacked into 3 RGB channels!
       Static lines/cones/posts/ads turn flat monochrome gray; moving balls light up as bright
       R -> G -> B spatiotemporal comets regardless of ball color (white/yellow/orange/patterned)!

Key Engineering Features:
  - Flagship `YOLO11x` 3x2 SAHI player teacher + 5-frame verified ball ensemble (`ball_yolo11_martinjolif` + `YOLO11x`)
  - Strict Match-Level + Temporal Train/Val Split (holds out 1 ENTIRE match unseen when >= 5 matches!)
  - Crash-safe per-match checkpointing (resumes cleanly if Colab disconnects mid-extraction!)
  - Visual QA contact sheets (`qa_propitch_det.jpg` & `qa_proball_3frame.jpg`)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v", ".ts"}


def discover_videos(root_dir: str | Path) -> list[Path]:
    root = Path(root_dir).expanduser().resolve()
    if root.is_file() and root.suffix.lower() in VIDEO_EXTS:
        return [root]
    vids = [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".")
    ]
    return vids


def make_3frame_motion_stack(
    fr_prev: np.ndarray,
    fr_curr: np.ndarray,
    fr_next: np.ndarray,
) -> np.ndarray:
    """Build camera-pan-stabilized spatiotemporal RGB stack: B=Gray(t-1), G=Gray(t), R=Gray(t+1).

    Uses sub-pixel `phaseCorrelate` (~0.8 ms) on downscaled frames so even on panning TV broadcast
    cameras, static white pitch lines/cones/goalposts cancel to flat monochrome gray while ANY
    moving ball (white, yellow, orange, blurry, far-side!) pops out as a crisp R-G-B comet!
    """
    g0 = cv2.cvtColor(fr_prev, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(fr_curr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(fr_next, cv2.COLOR_BGR2GRAY)
    H, W = g1.shape[:2]

    # Fast global translation alignment on 320x180 proxy
    sw, sh = 320, 180
    sx, sy = W / float(sw), H / float(sh)
    s0 = cv2.resize(g0, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    s1 = cv2.resize(g1, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    s2 = cv2.resize(g2, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    han = cv2.createHanningWindow((sw, sh), cv2.CV_32F)

    def _align_to_curr(src_g: np.ndarray, src_s: np.ndarray) -> np.ndarray:
        (dx, dy), resp = cv2.phaseCorrelate(src_s * han, s1 * han)
        if resp < 0.08 or abs(dx) > 45 or abs(dy) > 30:
            return src_g
        M = np.array([[1.0, 0.0, dx * sx], [0.0, 1.0, dy * sy]], dtype=np.float32)
        return cv2.warpAffine(src_g, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    g0_al = _align_to_curr(g0, s0)
    g2_al = _align_to_curr(g2, s2)
    return cv2.merge([g0_al, g1, g2_al])


def _grass_ratio(bgr: np.ndarray) -> float:
    sm = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    g = (h >= 24) & (h <= 92) & (s >= 32) & (v >= 35) & (v <= 230)
    return float(np.mean(g))


def _is_on_pitch_local(bgr: np.ndarray, cx: float, cy: float) -> bool:
    H, W = bgr.shape[:2]
    if cy < 0.11 * H or cy > 0.96 * H:
        return False
    r = max(12, int(round(24 * (W / 1920.0))))
    x0, x1 = max(0, int(cx) - r), min(W, int(cx) + r)
    y0, y1 = max(0, int(cy) - r), min(H, int(cy) + r)
    patch = bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    g = (h >= 24) & (h <= 92) & (s >= 30) & (v >= 35) & (v <= 230)
    return float(np.mean(g)) >= 0.26


def _extract_jersey_lab(bgr: np.ndarray, box: list[float]) -> np.ndarray:
    """Extract grass-masked upper-torso CIELAB color to separate Outfielders vs Goalkeepers vs Referees."""
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    bw, bh = max(2, x1 - x0), max(2, y1 - y0)
    rx0, rx1 = max(0, x0 + int(0.18 * bw)), min(W, x0 + int(0.82 * bw))
    ry0, ry1 = max(0, y0 + int(0.14 * bh)), min(H, y0 + int(0.52 * bh))
    crop = bgr[ry0:ry1, rx0:rx1]
    if crop.size == 0:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    is_g = (hsv[..., 0] >= 25) & (hsv[..., 0] <= 86) & (hsv[..., 1] >= 42) & (hsv[..., 2] >= 35)
    fg = ~is_g
    if int(fg.sum()) >= max(4, int(0.18 * fg.size)):
        return np.median(lab[fg], axis=0).astype(np.float32)
    return np.median(lab.reshape(-1, 3), axis=0).astype(np.float32)


def _classify_roles_in_frame(
    boxes_labs: list[tuple[list[float], np.ndarray]],
    W: int,
    H: int,
    team_centers: Optional[np.ndarray] = None,
) -> list[tuple[list[float], int]]:
    """Assign 0=player, 1=goalkeeper, 2=referee using match team CIELAB centroids + pitch position."""
    out: list[tuple[list[float], int]] = []
    if team_centers is None or len(team_centers) < 2:
        return [(b, 0) for b, _ in boxes_labs]

    # Weight chroma (a, b) slightly more than L to stay robust under sun/shadow
    w_lab = np.array([0.75, 1.45, 1.45], dtype=np.float32)
    t0, t1 = team_centers[0] * w_lab, team_centers[1] * w_lab
    inter_d = max(12.0, float(np.linalg.norm(t0 - t1)))

    # Compute distance of each person to the nearest of the 2 outfield team kits
    scored: list[tuple[int, float, float]] = []
    for idx, (box, lab) in enumerate(boxes_labs):
        v = lab * w_lab
        d_min = min(float(np.linalg.norm(v - t0)), float(np.linalg.norm(v - t1)))
        cx_frac = 0.5 * (box[0] + box[2]) / max(1.0, float(W))
        scored.append((idx, d_min, cx_frac))

    roles = [0] * len(boxes_labs)
    # Outlier kit threshold: distinctly different from BOTH outfield teams!
    out_thr = max(24.0, 0.72 * inter_d)
    outliers = [s for s in scored if s[1] >= out_thr]
    outliers.sort(key=lambda x: -x[1])

    gk_left_used, gk_right_used, ref_used = False, False, False
    for idx, d_min, cx_f in outliers[:4]:
        if cx_f <= 0.22 and not gk_left_used:
            roles[idx] = 1  # Goalkeeper left
            gk_left_used = True
        elif cx_f >= 0.78 and not gk_right_used:
            roles[idx] = 1  # Goalkeeper right
            gk_right_used = True
        elif 0.16 < cx_f < 0.84 and not ref_used:
            roles[idx] = 2  # Referee
            ref_used = True

    for idx, (box, _) in enumerate(boxes_labs):
        out.append((box, roles[idx]))
    return out


def _estimate_match_team_centers(
    cap: cv2.VideoCapture,
    det_m: YOLO,
    sample_frames: list[int],
    W: int,
    H: int,
    device: str,
) -> Optional[np.ndarray]:
    """Quick 10-frame pass per match to learn the 2 dominant outfield team CIELAB jersey colors."""
    labs: list[np.ndarray] = []
    scale_x = W / 1920.0
    use_half = device.startswith("cuda") or device == "0"
    for fi in sample_frames[:10]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok or _grass_ratio(fr) < 0.35:
            continue
        r = det_m.predict(fr, imgsz=1280, conf=0.32, classes=[0], device=device, half=use_half, verbose=False)[0]
        if r.boxes is None:
            continue
        for b in r.boxes.xyxy.cpu().numpy():
            bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            if 16 * scale_x <= bh <= 155 * scale_x and 0.16 * W <= cx <= 0.84 * W and _is_on_pitch_local(fr, cx, float(b[3])):
                labs.append(_extract_jersey_lab(fr, [float(v) for v in b]))
    if len(labs) < 20:
        return None
    X = np.asarray(labs, dtype=np.float32)
    # 2-means clustering in weighted LAB space (robust to 1-2 referees in sample)
    w_lab = np.array([0.75, 1.45, 1.45], dtype=np.float32)
    Xw = X * w_lab
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    _, labels, centers_w = cv2.kmeans(Xw, 2, None, criteria, 6, cv2.KMEANS_PP_CENTERS)
    # Trim extreme 15% outliers (refs/GKs) from each cluster and recompute clean median centers
    c_out = []
    for k in (0, 1):
        pts_k = X[labels.ravel() == k]
        if len(pts_k) < 4:
            return None
        med = np.median(pts_k, axis=0)
        dists = np.linalg.norm((pts_k - med) * w_lab, axis=1)
        keep = dists <= np.percentile(dists, 82)
        c_out.append(np.median(pts_k[keep], axis=0).astype(np.float32))
    return np.asarray(c_out, dtype=np.float32)


def _make_ball_tiles(W: int, H: int) -> list[tuple[int, int, int, int]]:
    """Perspective-aware 7-tile grid (4 far-side zoom + 3 near-side) for 1080p, or 3-tile for <=720p."""
    if W >= 1150:
        yt0, yt1 = int(0.12 * H), int(0.56 * H)
        yb0, yb1 = int(0.44 * H), int(0.97 * H)
        return [
            (0, yt0, int(0.30 * W), yt1),
            (int(0.23 * W), yt0, int(0.54 * W), yt1),
            (int(0.46 * W), yt0, int(0.77 * W), yt1),
            (int(0.70 * W), yt0, W, yt1),
            (0, yb0, int(0.40 * W), yb1),
            (int(0.30 * W), yb0, int(0.70 * W), yb1),
            (int(0.60 * W), yb0, W, yb1),
        ]
    return [
        (0, int(0.08 * H), int(0.62 * W), int(0.98 * H)),
        (int(0.38 * W), int(0.08 * H), W, int(0.98 * H)),
        (0, 0, W, H),
    ]


def _detect_ball_cands(
    frame_bgr: np.ndarray,
    ball_m: YOLO,
    det_m: Optional[YOLO],
    tiles: list[tuple[int, int, int, int]],
    device: str,
    use_half: bool,
) -> list[tuple[float, float, float, float]]:
    """Run dedicated ball model (plus optional YOLO11x sports ball boost) on tiled frame."""
    H, W = frame_bgr.shape[:2]
    scale_x = W / 1920.0
    max_sz = max(24.0, 42.0 * scale_x)
    crops = [frame_bgr[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles]
    raw_cands: list[tuple[float, float, float, float]] = []

    res_b = ball_m.predict(crops, imgsz=640, conf=0.14, device=device, half=use_half, max_det=8, verbose=False)
    for (x0, y0, _, _), r in zip(tiles, res_b):
        if r.boxes is None:
            continue
        for bx, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            bw, bh = float(bx[2] - bx[0]), float(bx[3] - bx[1])
            sz = max(bw, bh)
            if sz > max_sz or min(bw, bh) < 2.0 or (sz / max(1.0, min(bw, bh))) > 2.5:
                continue
            u, v = x0 + 0.5 * (bx[0] + bx[2]), y0 + 0.5 * (bx[1] + bx[3])
            if (u < 0.24 * W and v < 0.14 * H) or v < 0.10 * H or v > 0.96 * H:
                continue
            raw_cands.append((float(u), float(v), float(cf), sz))

    if det_m is not None:
        res_x = det_m.predict(crops, imgsz=640, conf=0.22, classes=[32], device=device, half=use_half, max_det=6, verbose=False)
        for (x0, y0, _, _), r in zip(tiles, res_x):
            if r.boxes is None:
                continue
            for bx, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                bw, bh = float(bx[2] - bx[0]), float(bx[3] - bx[1])
                sz = max(bw, bh)
                if sz > max_sz or min(bw, bh) < 2.5 or (sz / max(1.0, min(bw, bh))) > 2.4:
                    continue
                u, v = x0 + 0.5 * (bx[0] + bx[2]), y0 + 0.5 * (bx[1] + bx[3])
                if (u < 0.24 * W and v < 0.14 * H) or v < 0.10 * H or v > 0.96 * H:
                    continue
                raw_cands.append((float(u), float(v), float(cf) * 0.92, sz))

    # Deduplicate overlapping tile hits
    raw_cands.sort(key=lambda c: -c[2])
    kept: list[tuple[float, float, float, float]] = []
    rad2 = (max(10.0, 16.0 * scale_x)) ** 2
    for c in raw_cands:
        if all((c[0] - k[0]) ** 2 + (c[1] - k[1]) ** 2 > rad2 for k in kept):
            kept.append(c)
    return kept


def _write_rgb_patch(
    crop: np.ndarray,
    x0: int,
    y0: int,
    c_sz: int,
    role_boxes: list[tuple[list[float], int]],
    ball_pt: Optional[tuple[float, float, float]],
    out_img: Path,
    out_lbl: Path,
    out_size: int = 640,
) -> tuple[int, int]:
    lines: list[str] = []
    n_pl, n_bl = 0, 0
    for box, cls_id in role_boxes:
        px0, py0, px1, py1 = box
        ix0, iy0 = max(float(x0), px0), max(float(y0), py0)
        ix1, iy1 = min(float(x0 + c_sz), px1), min(float(y0 + c_sz), py1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        inter = (ix1 - ix0) * (iy1 - iy0)
        area = max(1.0, (px1 - px0) * (py1 - py0))
        if inter / area < 0.58:
            continue
        cx_n = float(np.clip(((ix0 + ix1) * 0.5 - x0) / c_sz, 0.004, 0.996))
        cy_n = float(np.clip(((iy0 + iy1) * 0.5 - y0) / c_sz, 0.004, 0.996))
        bw_n = float(np.clip((ix1 - ix0) / c_sz, 0.005, 0.99))
        bh_n = float(np.clip((iy1 - iy0) / c_sz, 0.008, 0.99))
        lines.append(f"{cls_id} {cx_n:.5f} {cy_n:.5f} {bw_n:.5f} {bh_n:.5f}")
        n_pl += 1

    if ball_pt is not None:
        bu, bv, bsz = ball_pt
        if (x0 + 5 <= bu <= x0 + c_sz - 5) and (y0 + 5 <= bv <= y0 + c_sz - 5):
            cx_n = float(np.clip((bu - x0) / c_sz, 0.004, 0.996))
            cy_n = float(np.clip((bv - y0) / c_sz, 0.004, 0.996))
            bw_n = float(np.clip(bsz / c_sz, 0.007, 0.14))
            lines.append(f"3 {cx_n:.5f} {cy_n:.5f} {bw_n:.5f} {bw_n:.5f}")
            n_bl += 1

    img_save = crop
    if img_save.shape[0] != out_size or img_save.shape[1] != out_size:
        interp = cv2.INTER_CUBIC if img_save.shape[0] < out_size else cv2.INTER_AREA
        img_save = cv2.resize(img_save, (out_size, out_size), interpolation=interp)
    cv2.imwrite(str(out_img), img_save, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return n_pl, n_bl


def _write_3frame_ball_patch(
    stack_crop: np.ndarray,
    x0: int,
    y0: int,
    c_sz: int,
    ball_pt: Optional[tuple[float, float, float]],
    out_img: Path,
    out_lbl: Path,
    out_size: int = 640,
) -> int:
    lines: list[str] = []
    n_bl = 0
    if ball_pt is not None:
        bu, bv, bsz = ball_pt
        if (x0 + 5 <= bu <= x0 + c_sz - 5) and (y0 + 5 <= bv <= y0 + c_sz - 5):
            cx_n = float(np.clip((bu - x0) / c_sz, 0.004, 0.996))
            cy_n = float(np.clip((bv - y0) / c_sz, 0.004, 0.996))
            bw_n = float(np.clip(bsz / c_sz, 0.008, 0.15))
            lines.append(f"0 {cx_n:.5f} {cy_n:.5f} {bw_n:.5f} {bw_n:.5f}")
            n_bl = 1
    img_save = stack_crop
    if img_save.shape[0] != out_size or img_save.shape[1] != out_size:
        interp = cv2.INTER_CUBIC if img_save.shape[0] < out_size else cv2.INTER_AREA
        img_save = cv2.resize(img_save, (out_size, out_size), interpolation=interp)
    cv2.imwrite(str(out_img), img_save, [cv2.IMWRITE_JPEG_QUALITY, 93])
    out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return n_bl


def _draw_qa_grid(samples: list[tuple[Path, Path, str]], out_path: Path, title: str, is_ball_only: bool = False) -> None:
    cols, rows = 4, 3
    cw, ch = 320, 320
    canvas = np.full((rows * ch + 36, cols * cw, 3), 18, dtype=np.uint8)
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 245, 250), 1, cv2.LINE_AA)
    cls_cols = {0: (70, 230, 120), 1: (255, 220, 40), 2: (230, 80, 255), 3: (0, 235, 255)}
    cls_lbls = {0: "", 1: "GK", 2: "REF", 3: "BALL"}
    for idx, (ip, lp, tag) in enumerate(samples[:12]):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        tile = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                toks = line.strip().split()
                if len(toks) < 5:
                    continue
                cid = int(toks[0])
                cx, cy, bw, bh = map(float, toks[1:5])
                x0, y0 = int((cx - bw / 2) * cw), int((cy - bh / 2) * ch)
                x1, y1 = int((cx + bw / 2) * cw), int((cy + bh / 2) * ch)
                if is_ball_only or cid == 3:
                    cv2.rectangle(tile, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (0, 240, 255), 2)
                    cv2.putText(tile, "BALL", (x0, max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 240, 255), 1)
                else:
                    col = cls_cols.get(cid, (200, 200, 200))
                    cv2.rectangle(tile, (x0, y0), (x1, y1), col, 1 if cid == 0 else 2)
                    if cls_lbls.get(cid):
                        cv2.putText(tile, cls_lbls[cid], (x0, max(12, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
        cv2.rectangle(tile, (0, 0), (175, 20), (0, 0, 0), -1)
        cv2.putText(tile, tag[:24], (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        r, c = divmod(idx, cols)
        canvas[36 + r * ch : 36 + (r + 1) * ch, c * cw : (c + 1) * cw] = tile
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def build_pro_datasets_from_matches(
    matches_dir: str | Path,
    output_root: str | Path = "/content/pro_datasets",
    ball_teacher_weights: str | Path = "match3d/models/ball_yolo11_martinjolif.pt",
    player_teacher_weights: str = "yolo11x.pt",
    frames_per_match: int = 160,
    max_matches: int = 20,
    out_patch_size: int = 640,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract BOTH `propitch_det` (4-class RGB) and `proball_3frame` (3-frame motion comet) from all matches."""
    t_all = time.monotonic()
    rng = random.Random(seed)
    videos = discover_videos(matches_dir)[:max_matches]
    if not videos:
        raise FileNotFoundError(f"Nessun video trovato in: {matches_dir}")

    out_root = Path(output_root).expanduser().resolve()
    det_root = out_root / "propitch_det"
    b3f_root = out_root / "proball_3frame"
    ckpt_dir = out_root / "_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for root_d in (det_root, b3f_root):
        for sp in ("train", "val"):
            (root_d / "images" / sp).mkdir(parents=True, exist_ok=True)
            (root_d / "labels" / sp).mkdir(parents=True, exist_ok=True)

    device = "0" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
    use_half = device == "0"
    print(f"🚀 Loading Flagship Teachers on device={device} (FP16={use_half}): {player_teacher_weights} + {ball_teacher_weights}", flush=True)
    det_m = YOLO(str(player_teacher_weights))
    ball_m = YOLO(str(ball_teacher_weights))

    # Strict Zero-Shot Validation Strategy: if >= 5 matches, hold out the LAST match 100% unseen in val!
    held_out_match = videos[-1] if len(videos) >= 5 else None
    print(f"📂 Found {len(videos)} matches! Held-out 100% unseen val match: {held_out_match.name if held_out_match else 'last 18% of every match'}", flush=True)

    summary_matches: list[dict[str, Any]] = []
    qa_det_samples: list[tuple[Path, Path, str]] = []
    qa_3f_samples: list[tuple[Path, Path, str]] = []

    for m_idx, vpath in enumerate(videos):
        m_hash = hashlib.md5(f"{vpath.name}_{vpath.stat().st_size}".encode()).hexdigest()[:10]
        ckpt_file = ckpt_dir / f"done_{m_hash}.json"
        if ckpt_file.exists():
            prev_st = json.loads(ckpt_file.read_text(encoding="utf-8"))
            summary_matches.append(prev_st)
            print(f"[{m_idx+1}/{len(videos)}] ⏭️ Resume skip (already extracted): {vpath.name} ({prev_st['det_patches']} RGB, {prev_st['b3f_patches']} 3-frame)", flush=True)
            continue

        t_m0 = time.monotonic()
        cap = cv2.VideoCapture(str(vpath))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dur_s = tot_f / max(1.0, fps)
        if tot_f < 100 or W < 320:
            cap.release()
            continue

        scale_x = W / 1920.0
        # 5-frame burst step: ~0.04s between consecutive frames (25 Hz temporal spacing -> crisp 3-frame ball comets!)
        step_f = max(1, int(round(fps / 25.0)))
        tiles_ball = _make_ball_tiles(W, H)
        tiles_pl = [
            (0, int(0.12 * H), int(0.40 * W), int(0.62 * H)),
            (int(0.30 * W), int(0.12 * H), int(0.70 * W), int(0.62 * H)),
            (int(0.60 * W), int(0.12 * H), W, int(0.62 * H)),
            (0, int(0.46 * H), int(0.40 * W), H),
            (int(0.30 * W), int(0.46 * H), int(0.70 * W), H),
            (int(0.60 * W), int(0.46 * H), W, H),
        ]

        # Sample evenly across playable match span (skipping very first/last 2% intros/credits)
        n_samp = max(35, min(frames_per_match, int(dur_s / 6.0))) if dur_s < 1200 else frames_per_match
        if held_out_match is not None and vpath == held_out_match:
            # Cap unseen held-out val match to ~65 diverse frames (~650 val patches!)
            n_samp = min(n_samp, 65)
        ts_list = np.linspace(max(20.0, 0.025 * dur_s), max(30.0, 0.96 * dur_s), n_samp).tolist()
        sample_f_idxs = [int(round(t * fps)) for t in ts_list]

        # Learn this match's 2 outfield jersey colors (for GK & Referee auto-labeling!)
        team_centers = _estimate_match_team_centers(cap, det_m, sample_f_idxs[:: max(1, len(sample_f_idxs) // 12)], W, H, device)

        m_stats = {
            "match": vpath.name,
            "res": f"{W}x{H}@{fps:.0f}fps",
            "dur_min": round(dur_s / 60.0, 1),
            "is_heldout_val": bool(held_out_match is not None and vpath == held_out_match),
            "frames_kept": 0,
            "det_patches": 0,
            "b3f_patches": 0,
            "balls_verified": 0,
            "players_labeled": 0,
            "gks_labeled": 0,
            "refs_labeled": 0,
            "hard_negs": 0,
        }

        print(f"\n[{m_idx+1}/{len(videos)}] 🎬 Extracting {vpath.name} ({W}x{H}@{fps:.0f}fps, {dur_s/60:.1f}m, {n_samp} bursts)...", flush=True)

        p_seq = 0
        for s_i, f_mid in enumerate(sample_f_idxs):
            if f_mid < 2 * step_f + 2 or f_mid + 2 * step_f + 2 >= tot_f:
                continue

            # Split assignment: held-out match -> 100% val; other matches -> 0..86% train | 88..96% val!
            if held_out_match is not None and vpath == held_out_match:
                split = "val"
            elif held_out_match is not None:
                split = "val" if (f_mid / float(tot_f)) >= 0.87 else "train"
            else:
                split = "val" if (f_mid / float(tot_f)) >= 0.82 else "train"

            # Read 5-frame burst: [f-2s, f-1s, f, f+1s, f+2s] sequentially (1 seek per burst!)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_mid - 2 * step_f)
            need_n = 4 * step_f + 1
            buf: list[np.ndarray] = []
            for _ in range(need_n):
                ok, fr = cap.read()
                if not ok:
                    break
                buf.append(fr)
            if len(buf) < need_n:
                continue
            f_m2, f_m1, f_0, f_p1, f_p2 = buf[0], buf[step_f], buf[2 * step_f], buf[3 * step_f], buf[4 * step_f]

            if _grass_ratio(f_0) < 0.34:
                continue

            # 1) TEACHER A: Flagship YOLO11x 3x2 SAHI Player + GK + Referee Detection!
            crops_pl = [f_0[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles_pl]
            r_pl = det_m.predict(crops_pl, imgsz=640, conf=0.28, classes=[0], device=device, half=use_half, verbose=False)
            raw_p: list[list[float]] = []
            for (x0, y0, _, _), r in zip(tiles_pl, r_pl):
                if r.boxes is None:
                    continue
                for bx, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    bw, bh = float(bx[2] - bx[0]), float(bx[3] - bx[1])
                    if 14 * scale_x <= bh <= 155 * scale_x and 5 * scale_x <= bw <= 100 * scale_x:
                        cx, fy = x0 + 0.5 * (bx[0] + bx[2]), y0 + float(bx[3])
                        if _is_on_pitch_local(f_0, cx, fy):
                            raw_p.append([x0 + float(bx[0]), y0 + float(bx[1]), x0 + float(bx[2]), y0 + float(bx[3]), float(cf)])
            raw_p.sort(key=lambda b: -b[4])
            kept_p: list[tuple[list[float], np.ndarray]] = []
            for b in raw_p:
                cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                if all((cx - 0.5 * (k[0][0] + k[0][2])) ** 2 + (cy - 0.5 * (k[0][1] + k[0][3])) ** 2 > (14 * scale_x) ** 2 for k in kept_p):
                    kept_p.append((b[:4], _extract_jersey_lab(f_0, b[:4])))
            if len(kept_p) < 8:
                continue

            role_boxes = _classify_roles_in_frame(kept_p, W, H, team_centers)
            foot_pts = [(0.5 * (b[0] + b[2]), b[3]) for b, _ in role_boxes]

            # 2) TEACHER B: 5-Frame Temporally + Kinematically Verified Ball Ensemble!
            d_m1 = _detect_ball_cands(f_m1, ball_m, None, tiles_ball, device, use_half)
            d_0 = _detect_ball_cands(f_0, ball_m, det_m, tiles_ball, device, use_half)
            d_p1 = _detect_ball_cands(f_p1, ball_m, None, tiles_ball, device, use_half)
            # Also check +-2 if needed for fast blurs
            d_m2 = _detect_ball_cands(f_m2, ball_m, None, tiles_ball, device, use_half) if d_0 else []
            d_p2 = _detect_ball_cands(f_p2, ball_m, None, tiles_ball, device, use_half) if d_0 else []

            verified_ball: Optional[tuple[float, float, float]] = None
            verified_is_moving = False
            hard_neg_cands: list[tuple[float, float]] = []
            best_sc = -1e9

            for (bu, bv, bcf, bsz) in d_0:
                if not _is_on_pitch_local(f_0, bu, bv) and bcf < 0.62:
                    hard_neg_cands.append((bu, bv))
                    continue

                # Find nearest neighbor in f-1, f+1, f-2, f+2
                dm1 = min((math.hypot(bu - u, bv - v) for u, v, _, _ in d_m1), default=999.0)
                dp1 = min((math.hypot(bu - u, bv - v) for u, v, _, _ in d_p1), default=999.0)
                dm2 = min((math.hypot(bu - u, bv - v) for u, v, _, _ in d_m2), default=999.0)
                dp2 = min((math.hypot(bu - u, bv - v) for u, v, _, _ in d_p2), default=999.0)

                max_step = 46.0 * scale_x
                n_corrob = int(dm1 <= max_step) + int(dp1 <= max_step) + int(dm2 <= 1.8 * max_step) + int(dp2 <= 1.8 * max_step)

                # Local pixel motion around (bu, bv) between f_0 and f_m1 / f_p1
                ix, iy = int(bu), int(bv)
                rm = max(5, int(round(9 * scale_x)))
                mot = 0.0
                if rm <= ix < W - rm and rm <= iy < H - rm:
                    g_c = cv2.cvtColor(f_0[iy - rm : iy + rm, ix - rm : ix + rm], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    g_p = cv2.cvtColor(f_m1[iy - rm : iy + rm, ix - rm : ix + rm], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    g_n = cv2.cvtColor(f_p1[iy - rm : iy + rm, ix - rm : ix + rm], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    mot = max(float(np.percentile(np.abs(g_c - g_p), 90)), float(np.percentile(np.abs(g_c - g_n), 90)))

                # Displacement check (kills static spare balls on cones & static white marks!)
                disp_vals = [d for d in (dm1, dp1) if d <= max_step]
                max_disp = max(disp_vals) if disp_vals else 0.0
                is_moving = (mot >= 8.0) or (max_disp >= 2.2 * scale_x)

                # Reject cleat-trap false positives right at players' feet unless moving & confident
                min_foot = min((math.hypot(bu - fx, bv - fy) for fx, fy in foot_pts), default=999.0)
                if min_foot < 9.5 * scale_x and bcf < 0.56 and not (n_corrob >= 2 and is_moving):
                    hard_neg_cands.append((bu, bv))
                    continue

                is_valid = (
                    (n_corrob >= 2 and bcf >= 0.24 and (is_moving or bcf >= 0.52))
                    or (n_corrob >= 1 and bcf >= 0.42 and is_moving)
                    or (bcf >= 0.72 and _is_on_pitch_local(f_0, bu, bv))
                )
                if not is_valid:
                    hard_neg_cands.append((bu, bv))
                    continue

                sc = 2.4 * bcf + 0.45 * n_corrob + (0.55 if is_moving else 0.0)
                if sc > best_sc:
                    best_sc = sc
                    v_frac = float(np.clip((bv / float(H) - 0.18) / 0.68, 0.0, 1.0))
                    bsz_clean = float(max(7.5, min(bsz * 1.15, (9.5 + 7.5 * v_frac) * scale_x)))
                    verified_ball = (bu, bv, bsz_clean)
                    verified_is_moving = is_moving

            if verified_ball is not None:
                for (bu, bv, _, _) in d_0:
                    if math.hypot(bu - verified_ball[0], bv - verified_ball[1]) >= 65.0 * scale_x:
                        hard_neg_cands.append((bu, bv))

            # Build camera-stabilized 3-frame motion-comet stack for Model 2 (`proball_3frame`)!
            stack_3f = make_3frame_motion_stack(f_m1, f_0, f_p1)

            def _emit_rgb(x0: int, y0: int, c_sz: int, tag: str) -> None:
                nonlocal p_seq
                crop = f_0[y0 : y0 + c_sz, x0 : x0 + c_sz]
                if crop.shape[0] != c_sz or crop.shape[1] != c_sz:
                    return
                stem = f"m{m_hash}_f{f_mid:06d}_p{p_seq:04d}_{tag}"
                ip = det_root / "images" / split / f"{stem}.jpg"
                lp = det_root / "labels" / split / f"{stem}.txt"
                npl, nbl = _write_rgb_patch(crop, x0, y0, c_sz, role_boxes, verified_ball, ip, lp, out_patch_size)
                if npl == 0 and nbl == 0 and tag != "hneg":
                    ip.unlink(missing_ok=True)
                    lp.unlink(missing_ok=True)
                    return
                p_seq += 1
                m_stats["det_patches"] += 1
                m_stats["players_labeled"] += npl
                if tag == "hneg":
                    m_stats["hard_negs"] += 1
                if len(qa_det_samples) < 12 and split == "train" and (nbl > 0 or tag == "hneg") and rng.random() < 0.04:
                    qa_det_samples.append((ip, lp, f"{vpath.stem[:10]}|{tag}"))

            def _emit_3f(x0: int, y0: int, c_sz: int, tag: str, include_ball: bool = True) -> None:
                nonlocal p_seq
                crop = stack_3f[y0 : y0 + c_sz, x0 : x0 + c_sz]
                if crop.shape[0] != c_sz or crop.shape[1] != c_sz:
                    return
                stem = f"m{m_hash}_f{f_mid:06d}_b{p_seq:04d}_{tag}"
                ip = b3f_root / "images" / split / f"{stem}.jpg"
                lp = b3f_root / "labels" / split / f"{stem}.txt"
                _write_3frame_ball_patch(crop, x0, y0, c_sz, (verified_ball if include_ball else None), ip, lp, out_patch_size)
                p_seq += 1
                m_stats["b3f_patches"] += 1
                if len(qa_3f_samples) < 12 and split == "train" and include_ball and verified_ball is not None and rng.random() < 0.05:
                    qa_3f_samples.append((ip, lp, f"{vpath.stem[:10]}|{tag}"))

            # A) Ball-Centric Multi-Scale Patches (BOTH RGB 4-class AND 3-Frame Motion-Comet!)
            if verified_ball is not None:
                m_stats["balls_verified"] += 1
                bu, bv, _ = verified_ball
                # Wide 640px around ball
                cs1 = min(640, W, H)
                x0 = max(0, min(W - cs1, int(bu) - rng.randint(int(0.18 * cs1), int(0.82 * cs1))))
                y0 = max(0, min(H - cs1, int(bv) - rng.randint(int(0.18 * cs1), int(0.82 * cs1))))
                _emit_rgb(x0, y0, cs1, "ball640")
                _emit_3f(x0, y0, cs1, "b3f640", include_ball=True)

                # Far-side super-zoom (384px) or midfield zoom (448px)
                cs2 = min(384 if bv < 0.48 * H else 448, W, H)
                x0 = max(0, min(W - cs2, int(bu) - rng.randint(int(0.20 * cs2), int(0.80 * cs2))))
                y0 = max(0, min(H - cs2, int(bv) - rng.randint(int(0.20 * cs2), int(0.80 * cs2))))
                _emit_rgb(x0, y0, cs2, "ball_zm")
                if verified_is_moving or rng.random() < 0.55:
                    _emit_3f(x0, y0, cs2, "b3f_zm", include_ball=True)

            # B) 4 Multi-Scale Tactical Pitch Patches (players, GKs, Refs — guarded against unlabeled balls!)
            pitch_crops = [
                (rng.randint(0, max(1, int(0.32 * W))), int(0.14 * H), min(520, W, H)),
                (rng.randint(int(0.32 * W), max(int(0.32 * W) + 1, int(0.66 * W))), int(0.14 * H), min(520, W, H)),
                (rng.randint(0, max(1, int(0.35 * W))), int(0.40 * H), min(620, W, H)),
                (rng.randint(int(0.35 * W), max(int(0.35 * W) + 1, int(0.64 * W))), int(0.40 * H), min(620, W, H)),
            ]
            for px0, py0, pcs in pitch_crops:
                px0 = max(0, min(W - pcs, px0))
                py0 = max(0, min(H - pcs, py0))
                if verified_ball is None:
                    # Skip crop if an unverified raw ball candidate sits inside (prevents false-negative ball supervision!)
                    if any(bcf >= 0.22 and px0 <= bu <= px0 + pcs and py0 <= bv <= py0 + pcs for bu, bv, bcf, _ in d_0):
                        continue
                _emit_rgb(px0, py0, pcs, "pitch")

            # C) Up to 2 Hard-Negative Patches (cleats, cones, goalposts, lines — ZERO ball label in BOTH datasets!)
            rng.shuffle(hard_neg_cands)
            hn_em = 0
            for hu, hv in hard_neg_cands:
                if hn_em >= 2:
                    break
                cs_h = min(480, W, H)
                hx0 = max(0, min(W - cs_h, int(hu) - cs_h // 2 + rng.randint(-55, 55)))
                hy0 = max(0, min(H - cs_h, int(hv) - cs_h // 2 + rng.randint(-55, 55)))
                if verified_ball is not None:
                    if (hx0 - 14 <= verified_ball[0] <= hx0 + cs_h + 14) and (hy0 - 14 <= verified_ball[1] <= hy0 + cs_h + 14):
                        continue
                _emit_rgb(hx0, hy0, cs_h, "hneg")
                _emit_3f(hx0, hy0, cs_h, "hneg3f", include_ball=False)
                hn_em += 1

            # Also emit 1 pure open-grass negative 3-frame patch when verified_ball exists elsewhere (balances bg!)
            if verified_ball is not None and hn_em == 0 and rng.random() < 0.45:
                cs_n = min(560, W, H)
                nx0 = int(0.60 * W) if verified_ball[0] < 0.45 * W else int(0.05 * W)
                nx0 = max(0, min(W - cs_n, nx0))
                ny0 = max(0, min(H - cs_n, int(0.28 * H)))
                if not (nx0 - 14 <= verified_ball[0] <= nx0 + cs_n + 14 and ny0 - 14 <= verified_ball[1] <= ny0 + cs_n + 14):
                    _emit_3f(nx0, ny0, cs_n, "bg3f", include_ball=False)

            m_stats["frames_kept"] += 1
            m_stats["gks_labeled"] += sum(1 for _, c in role_boxes if c == 1)
            m_stats["refs_labeled"] += sum(1 for _, c in role_boxes if c == 2)

            if (s_i + 1) % 30 == 0:
                print(
                    f"   ... {s_i+1}/{len(sample_f_idxs)} bursts | RGB={m_stats['det_patches']} | 3-Frame={m_stats['b3f_patches']} | balls={m_stats['balls_verified']}",
                    flush=True,
                )

        cap.release()
        m_stats["elapsed_sec"] = round(time.monotonic() - t_m0, 1)
        ckpt_file.write_text(json.dumps(m_stats, indent=2), encoding="utf-8")
        summary_matches.append(m_stats)
        print(
            f"   ✅ Done {vpath.name} in {m_stats['elapsed_sec']}s -> RGB={m_stats['det_patches']} | 3-Frame={m_stats['b3f_patches']} | balls={m_stats['balls_verified']} | GKs={m_stats['gks_labeled']} | Refs={m_stats['refs_labeled']}",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Write Ultralytics data.yaml files for BOTH datasets!
    det_yaml = det_root / "data.yaml"
    det_yaml.write_text(
        f"path: {det_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: player\n"
        "  1: goalkeeper\n"
        "  2: referee\n"
        "  3: ball\n",
        encoding="utf-8",
    )
    b3f_yaml = b3f_root / "data.yaml"
    b3f_yaml.write_text(
        f"path: {b3f_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: ball\n",
        encoding="utf-8",
    )

    # Ensure QA sheets always have 12 samples even on resume runs!
    if len(qa_det_samples) < 12:
        imgs = sorted((det_root / "images" / "train").glob("*ball*.jpg"))[:8] + sorted((det_root / "images" / "train").glob("*hneg*.jpg"))[:4]
        for ip in imgs:
            lp = det_root / "labels" / "train" / f"{ip.stem}.txt"
            qa_det_samples.append((ip, lp, ip.stem[-16:]))
    if len(qa_3f_samples) < 12:
        imgs = sorted((b3f_root / "images" / "train").glob("*b3f*.jpg"))[:9] + sorted((b3f_root / "images" / "train").glob("*hneg*.jpg"))[:3]
        for ip in imgs:
            lp = b3f_root / "labels" / "train" / f"{ip.stem}.txt"
            qa_3f_samples.append((ip, lp, ip.stem[-16:]))

    qa_det_p = out_root / "qa_propitch_det.jpg"
    qa_3f_p = out_root / "qa_proball_3frame.jpg"
    _draw_qa_grid(qa_det_samples, qa_det_p, "ProPitch-Detector QA (GREEN=Player, CYAN=GK, MAGENTA=Ref, YELLOW=Ball)", is_ball_only=False)
    _draw_qa_grid(qa_3f_samples, qa_3f_p, "ProBall-3Frame QA ([Gray t-1, t, t+1] -> Moving Ball = R-G-B Comet!)", is_ball_only=True)

    totals = {
        "matches_processed": len(summary_matches),
        "held_out_val_match": str(held_out_match) if held_out_match else None,
        "det_train_patches": len(list((det_root / "images" / "train").glob("*.jpg"))),
        "det_val_patches": len(list((det_root / "images" / "val").glob("*.jpg"))),
        "b3f_train_patches": len(list((b3f_root / "images" / "train").glob("*.jpg"))),
        "b3f_val_patches": len(list((b3f_root / "images" / "val").glob("*.jpg"))),
        "det_yaml": str(det_yaml),
        "b3f_yaml": str(b3f_yaml),
        "qa_det": str(qa_det_p),
        "qa_3f": str(qa_3f_p),
        "elapsed_min": round((time.monotonic() - t_all) / 60.0, 2),
        "per_match": summary_matches,
    }
    (out_root / "manifest.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
    return totals


def main() -> None:
    p = argparse.ArgumentParser(description="Build Pro 10-Match GPU Datasets (4-class RGB + 3-Frame Motion-Comet Ball)")
    p.add_argument("--matches-dir", required=True, help="Folder containing your ~10 diverse match videos")
    p.add_argument("--output", default="/content/pro_datasets", help="Output dataset root directory")
    p.add_argument("--ball-teacher", default="match3d/models/ball_yolo11_martinjolif.pt", help="Dedicated ball teacher weights")
    p.add_argument("--player-teacher", default="yolo11x.pt", help="Flagship player teacher weights (default: yolo11x.pt)")
    p.add_argument("--frames-per-match", type=int, default=160, help="5-frame bursts sampled per match (default: 160)")
    p.add_argument("--max-matches", type=int, default=25, help="Max matches to process (default: 25)")
    args = p.parse_args()

    res = build_pro_datasets_from_matches(
        matches_dir=args.matches_dir,
        output_root=args.output,
        ball_teacher_weights=args.ball_teacher,
        player_teacher_weights=args.player_teacher,
        frames_per_match=args.frames_per_match,
        max_matches=args.max_matches,
    )
    print("\n=== PRO 10-MATCH DATASETS COMPLETE ===")
    print(json.dumps({k: v for k, v in res.items() if k != "per_match"}, indent=2))


if __name__ == "__main__":
    main()
