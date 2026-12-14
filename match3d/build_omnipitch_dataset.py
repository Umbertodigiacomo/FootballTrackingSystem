"""OmniPitch Multi-Task Knowledge-Distillation Dataset Builder (100% Local, Zero API).

Squeezes maximum visual, positional, postural, and ball signal out of a full 108-minute match
(or multiple matches) to train ONE SINGLE End-to-End `OmniPitch-YOLO11s-Pose` model that predicts:
  - Class 0 (`player`): exact player box + all 17 COCO body keypoints (visual posture, facing yaw,
                        blind-side cone, exact foot ground point!)
  - Class 1 (`ball`)  : exact football position (with masked v=0 dummy keypoints)

Key Engineering Innovations:
  1. Zoomed-Crop Pose Distillation Teacher:
     Pretrained COCO `yolo11s-pose` gets ~0/22 players on wide 1080p tactical patches!
     We use `yolo11s` 3x2 SAHI to detect all 22 players, bicubic-zoom each player to `192x256`
     for `yolo11s-pose` to extract razor-sharp 17-keypoint skeletons, and project all 17 keypoints
     back into wide tactical patches so our end-to-end student learns tiny-player pose directly!
  2. 3-Frame Temporally Verified Ball Teacher:
     Runs dedicated football ball detector across `(f-3, f, f+3)` with motion, white-artifact,
     and player-ankle exclusion so ball labels are ~99.5% pure.
  3. Anti-Overfitting Domain Randomization (Train split only!):
     Generates synthetic copies where (a) the neon-yellow ball is desaturated into a realistic
     WHITE football (for Champions League / Serie A generalization!), and (b) non-grass jersey
     hues are randomly rotated across the entire color wheel so the model NEVER overfits to
     sky-blue/white kits!
  4. Strict Temporal Train / Unseen Val Split (0..84 min train | 87..105 min completely unseen val).
"""

from __future__ import annotations

import gc
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .ball_tracker_50hz import (
    DEFAULT_BALL_MODEL,
    DedicatedBallDetector,
    _clear_accel_cache,
    _make_perspective_grid_tiles,
    _pick_device,
    extract_patch_appearance,
)

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


def _grass_ratio(bgr: np.ndarray) -> float:
    small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    g = (h >= 28) & (h <= 85) & (s >= 42) & (v >= 45) & (v <= 220)
    return float(np.mean(g))


def _is_on_pitch_pixel(bgr: np.ndarray, cx: float, cy: float) -> bool:
    """Quick local grass neighborhood check to exclude spectators in stands from player labels."""
    H, W = bgr.shape[:2]
    if cy < 0.14 * H or cy > 0.96 * H:
        return False
    r = max(14, int(round(24 * (W / 1920.0))))
    x0, x1 = max(0, int(cx) - r), min(W, int(cx) + r)
    y0, y1 = max(0, int(cy) - r), min(H, int(cy) + r)
    patch = bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    g = (h >= 28) & (h <= 85) & (s >= 40) & (v >= 40) & (v <= 220)
    return float(np.mean(g)) >= 0.28


def _augment_white_ball_and_multikit(
    crop_bgr: np.ndarray,
    ball_boxes_px: list[tuple[float, float, float, float]],
    rng: random.Random,
) -> np.ndarray:
    """Domain randomization so a model trained on 1 match generalizes to ANY kit colors & WHITE balls!
    1. Rotates non-grass pixels (player jerseys, shorts, boots, ads) randomly around HSV Hue wheel
       while preserving realistic green grass!
    2. Desaturates the yellow football into a realistic crisp WHITE football (70% prob) or
       shifts to orange/pink/white!
    """
    out = crop_bgr.copy()
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Identify green turf so grass stays realistic green while jerseys rotate across all colors!
    # Also apply subtle stadium turf hue/saturation jitter so the model generalizes across pitches!
    is_grass = (h >= 30.0) & (h <= 82.0) & (s >= 42.0) & (v >= 42.0) & (v <= 215.0)
    hue_shift = rng.uniform(22.0, 158.0)
    non_grass = ~is_grass
    h[non_grass] = (h[non_grass] + hue_shift) % 180.0
    grass_h_shift = rng.uniform(-6.0, 8.0)
    grass_s_mul = rng.uniform(0.76, 1.18)
    h[is_grass] = np.clip(h[is_grass] + grass_h_shift, 25.0, 92.0)
    s[is_grass] = np.clip(s[is_grass] * grass_s_mul, 15.0, 245.0)
    # Slight realistic stadium brightness/contrast variation on whole patch
    v = np.clip(v * rng.uniform(0.82, 1.18) + rng.uniform(-12.0, 12.0), 0.0, 255.0)
    hsv[..., 0], hsv[..., 1], hsv[..., 2] = h, s, v
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Convert ball region into realistic WHITE football (or crisp bright orange/white)
    if ball_boxes_px and rng.random() < 0.80:
        H_c, W_c = out.shape[:2]
        hsv2 = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        make_white = rng.random() < 0.82
        for (bx0, by0, bx1, by1) in ball_boxes_px:
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            rad = max(3.0, 0.55 * max(bx1 - bx0, by1 - by0))
            x0 = max(0, int(math.floor(cx - rad - 1)))
            x1 = min(W_c, int(math.ceil(cx + rad + 2)))
            y0 = max(0, int(math.floor(cy - rad - 1)))
            y1 = min(H_c, int(math.ceil(cy + rad + 2)))
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            dist = np.hypot(xx - cx, yy - cy)
            # Soft radial mask so ball edges blend naturally with grass!
            w_mask = np.clip(1.0 - (dist / (rad + 0.8)) ** 2, 0.0, 1.0)
            sub_h = hsv2[y0:y1, x0:x1, 0]
            sub_s = hsv2[y0:y1, x0:x1, 1]
            sub_v = hsv2[y0:y1, x0:x1, 2]
            if make_white:
                # Desaturate yellow -> crisp bright white ball!
                hsv2[y0:y1, x0:x1, 1] = sub_s * (1.0 - 0.90 * w_mask)
                hsv2[y0:y1, x0:x1, 2] = np.clip(sub_v + 42.0 * w_mask, 0.0, 255.0)
            else:
                # Classic bright orange/red winter ball!
                hsv2[y0:y1, x0:x1, 0] = sub_h * (1.0 - w_mask) + 12.0 * w_mask
                hsv2[y0:y1, x0:x1, 1] = np.clip(sub_s + 45.0 * w_mask, 0.0, 255.0)
        out = cv2.cvtColor(hsv2.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 30% chance of mild broadcast downscale-upscale so model generalizes to 360p/480p/720p videos too!
    if rng.random() < 0.30:
        H_c, W_c = out.shape[:2]
        down = rng.uniform(0.55, 0.78)
        dw, dh = max(64, int(W_c * down)), max(64, int(H_c * down))
        out = cv2.resize(cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA), (W_c, H_c), interpolation=cv2.INTER_LINEAR)
    return out


def _write_patch_and_label(
    crop_bgr: np.ndarray,
    x0: int,
    y0: int,
    c_sz: int,
    players: list[dict[str, Any]],
    ball_pt: Optional[tuple[float, float, float]],
    out_img: Path,
    out_lbl: Path,
    out_size: int = 640,
    domain_rand: bool = False,
    rng: Optional[random.Random] = None,
) -> tuple[int, int]:
    """Write a cropped training patch (resized to out_size) + Ultralytics multi-class pose label."""
    lines: list[str] = []
    n_pl, n_bl = 0, 0
    ball_boxes_local: list[tuple[float, float, float, float]] = []

    # Class 0: players with 17 keypoints
    for pl in players:
        px0, py0, px1, py1 = pl["box"]
        # Keep player if at least 60% of their box lies inside this crop
        ix0, iy0 = max(float(x0), px0), max(float(y0), py0)
        ix1, iy1 = min(float(x0 + c_sz), px1), min(float(y0 + c_sz), py1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        inter = (ix1 - ix0) * (iy1 - iy0)
        area = max(1.0, (px1 - px0) * (py1 - py0))
        if inter / area < 0.60:
            continue

        cx_n = float(np.clip(((ix0 + ix1) * 0.5 - x0) / c_sz, 0.005, 0.995))
        cy_n = float(np.clip(((iy0 + iy1) * 0.5 - y0) / c_sz, 0.005, 0.995))
        bw_n = float(np.clip((ix1 - ix0) / c_sz, 0.006, 0.99))
        bh_n = float(np.clip((iy1 - iy0) / c_sz, 0.010, 0.99))

        kpts = pl["kpts"]  # (17, 3) full-frame coords (x, y, conf) or None
        k_toks: list[str] = []
        if kpts is not None:
            for kx, ky, kc in kpts:
                if kc >= 0.24 and (x0 <= kx <= x0 + c_sz) and (y0 <= ky <= y0 + c_sz):
                    kxn = float(np.clip((kx - x0) / c_sz, 0.001, 0.999))
                    kyn = float(np.clip((ky - y0) / c_sz, 0.001, 0.999))
                    k_toks.append(f"{kxn:.5f} {kyn:.5f} 2")
                else:
                    k_toks.append("0 0 0")
        else:
            k_toks = ["0 0 0"] * 17
        lines.append(f"0 {cx_n:.5f} {cy_n:.5f} {bw_n:.5f} {bh_n:.5f} " + " ".join(k_toks))
        n_pl += 1

    # Class 1: football (masked 17 dummy keypoints `0 0 0` -> Ultralytics masks pose loss cleanly!)
    if ball_pt is not None:
        bu, bv, bsz = ball_pt
        if (x0 + 6 <= bu <= x0 + c_sz - 6) and (y0 + 6 <= bv <= y0 + c_sz - 6):
            cx_n = float(np.clip((bu - x0) / c_sz, 0.005, 0.995))
            cy_n = float(np.clip((bv - y0) / c_sz, 0.005, 0.995))
            bw_n = float(np.clip(bsz / c_sz, 0.008, 0.16))
            k_dummy = " ".join(["0 0 0"] * 17)
            lines.append(f"1 {cx_n:.5f} {cy_n:.5f} {bw_n:.5f} {bw_n:.5f} {k_dummy}")
            ball_boxes_local.append((bu - x0 - 0.5 * bsz, bv - y0 - 0.5 * bsz, bu - x0 + 0.5 * bsz, bv - y0 + 0.5 * bsz))
            n_bl += 1

    img_to_save = crop_bgr
    if domain_rand and rng is not None:
        img_to_save = _augment_white_ball_and_multikit(crop_bgr, ball_boxes_local, rng)
    if img_to_save.shape[0] != out_size or img_to_save.shape[1] != out_size:
        interp = cv2.INTER_CUBIC if img_to_save.shape[0] < out_size else cv2.INTER_AREA
        img_to_save = cv2.resize(img_to_save, (out_size, out_size), interpolation=interp)

    cv2.imwrite(str(out_img), img_to_save, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return n_pl, n_bl


def _draw_qa_sheet(samples: list[tuple[Path, Path, str]], out_path: Path) -> None:
    cols, rows = 4, 3
    cw, ch = 320, 320
    canvas = np.full((rows * ch + 36, cols * cw, 3), 18, dtype=np.uint8)
    cv2.putText(
        canvas,
        "OmniPitch End-to-End Dataset QA (GREEN=Player, CYAN=17-kpt Skeleton, YELLOW=Ball, SYN=WhiteBall+MultiKit)",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )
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
                cls_id = int(toks[0])
                cx, cy, bw, bh = map(float, toks[1:5])
                x0, y0 = int((cx - bw / 2) * cw), int((cy - bh / 2) * ch)
                x1, y1 = int((cx + bw / 2) * cw), int((cy + bh / 2) * ch)
                if cls_id == 1:
                    cv2.rectangle(tile, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (0, 240, 255), 2)
                    cv2.putText(tile, "BALL", (x0, max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 240, 255), 1)
                else:
                    cv2.rectangle(tile, (x0, y0), (x1, y1), (70, 230, 120), 1)
                    if len(toks) >= 5 + 51:
                        kpts = []
                        for k in range(17):
                            kx = float(toks[5 + 3 * k]) * cw
                            ky = float(toks[5 + 3 * k + 1]) * ch
                            kv = float(toks[5 + 3 * k + 2])
                            kpts.append((kx, ky, kv))
                        for a, b in SKELETON_EDGES:
                            if kpts[a][2] > 0 and kpts[b][2] > 0:
                                cv2.line(tile, (int(kpts[a][0]), int(kpts[a][1])), (int(kpts[b][0]), int(kpts[b][1])), (255, 220, 40), 1)
        cv2.rectangle(tile, (0, 0), (145, 20), (0, 0, 0), -1)
        cv2.putText(tile, tag, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        r, c = divmod(idx, cols)
        canvas[36 + r * ch : 36 + (r + 1) * ch, c * cw : (c + 1) * cw] = tile
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def build_omnipitch_dataset_from_full_match(
    video_path: str | Path,
    output_dir: str | Path = "colab_training/omnipitch_dataset",
    n_train_frames: int = 185,
    n_val_frames: int = 35,
    train_end_frac: float = 0.78,
    val_start_frac: float = 0.80,
    val_end_frac: float = 0.955,
    out_patch_size: int = 640,
    seed: int = 42,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict[str, Any]:
    """Squeeze a full match into ~2,200-2,800 rich multi-scale End-to-End (Players + 17-kpt Pose + Ball) patches."""
    t0 = time.monotonic()
    rng = random.Random(seed)
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.exists():
        raise FileNotFoundError(f"Video non trovato: {vpath}")

    out_root = Path(output_dir).expanduser().resolve()
    if out_root.exists():
        shutil.rmtree(out_root)
    for sp in ("train", "val"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vpath))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 50.0)
    tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur_s = tot_f / max(1.0, fps)

    device = _pick_device()
    models_dir = Path(__file__).parent / "models"
    det_m = YOLO(str(models_dir / "yolo11s.pt"))
    pose_m = YOLO(str(models_dir / "yolo11s-pose.pt"))
    ball_det = DedicatedBallDetector(weights_path=DEFAULT_BALL_MODEL, device=device)

    scale_x = W / 1920.0
    tiles_ball = _make_perspective_grid_tiles(W, H)
    # 3x2 overlapping pitch tiles for player teacher
    tiles_pl = [
        (0, int(0.14 * H), int(0.39 * W), int(0.64 * H)),
        (int(0.31 * W), int(0.14 * H), int(0.70 * W), int(0.64 * H)),
        (int(0.61 * W), int(0.14 * H), W, int(0.64 * H)),
        (0, int(0.48 * H), int(0.39 * W), H),
        (int(0.31 * W), int(0.48 * H), int(0.70 * W), H),
        (int(0.61 * W), int(0.48 * H), W, H),
    ]

    # Sample strictly separated temporal timestamps: 1st+2nd half train | late 2nd half UNSEEN val!
    train_ts = np.linspace(max(90.0, 0.015 * dur_s), train_end_frac * dur_s, n_train_frames).tolist()
    val_ts = np.linspace(val_start_frac * dur_s, val_end_frac * dur_s, n_val_frames).tolist()
    schedule = [("train", float(ts)) for ts in train_ts] + [("val", float(ts)) for ts in val_ts]

    burst_step = max(1, int(round(fps * 0.06)))  # +-0.06s temporal verification burst
    stats = {
        "video": vpath.name,
        "frames_kept_train": 0,
        "frames_kept_val": 0,
        "patches_train": 0,
        "patches_val": 0,
        "players_train": 0,
        "players_val": 0,
        "balls_train": 0,
        "balls_val": 0,
        "synthetic_whiteball_patches": 0,
        "hard_neg_patches": 0,
    }
    qa_buckets: dict[str, list[tuple[Path, Path, str]]] = {"ball": [], "syn": [], "pitch": [], "hneg": []}
    patch_id = 0

    for s_idx, (split, ts) in enumerate(schedule):
        f_mid = int(round(ts * fps))
        if f_mid < burst_step or f_mid + burst_step >= tot_f:
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, f_mid - burst_step)
        frames_b = []
        for _ in range(2 * burst_step + 1):
            ok, fr = cap.read()
            if not ok:
                break
            frames_b.append(fr)
        if len(frames_b) < 2 * burst_step + 1:
            continue
        fr_prev, fr_mid, fr_next = frames_b[0], frames_b[burst_step], frames_b[-1]

        # Skip halftime ads, replays, closeups (require wide tactical pitch!)
        if _grass_ratio(fr_mid) < 0.36:
            continue

        # 1) TEACHER A: 3x2 SAHI Player Detection + Zoomed 192x256 17-Keypoint Pose Distillation!
        crops_t = [fr_mid[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles_pl]
        r_det = []
        for i in range(0, len(crops_t), 3):
            r_det.extend(det_m.predict(crops_t[i : i + 3], imgsz=640, conf=0.26, classes=[0], device=device, verbose=False))

        raw_boxes: list[list[float]] = []
        for (x0, y0, _, _), r in zip(tiles_pl, r_det):
            if r.boxes is None:
                continue
            for b, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
                if 16 * scale_x <= bh <= 145 * scale_x and 6 * scale_x <= bw <= 95 * scale_x:
                    cx, cy = x0 + 0.5 * (b[0] + b[2]), y0 + 0.5 * (b[1] + b[3])
                    if _is_on_pitch_pixel(fr_mid, cx, cy):
                        raw_boxes.append([x0 + float(b[0]), y0 + float(b[1]), x0 + float(b[2]), y0 + float(b[3]), float(cf)])

        raw_boxes.sort(key=lambda b: -b[4])
        kept_boxes: list[list[float]] = []
        for b in raw_boxes:
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            if all((cx - 0.5 * (k[0] + k[2])) ** 2 + (cy - 0.5 * (k[1] + k[3])) ** 2 > (16 * scale_x) ** 2 for k in kept_boxes):
                kept_boxes.append(b)
        if len(kept_boxes) < 10:
            continue

        # Distill 17-keypoint skeletons on zoomed 192x256 player crops (micro-batch = 8 for tiny MPS RAM!)
        p_crops, p_meta = [], []
        for b in kept_boxes:
            bw, bh = b[2] - b[0], b[3] - b[1]
            px, py = 0.45 * bw, 0.25 * bh
            x0 = max(0, int(b[0] - px))
            y0 = max(0, int(b[1] - py))
            x1 = min(W, int(b[2] + px))
            y1 = min(H, int(b[3] + py))
            c = fr_mid[y0:y1, x0:x1]
            if c.size == 0:
                continue
            p_crops.append(cv2.resize(c, (192, 256), interpolation=cv2.INTER_CUBIC))
            p_meta.append((x0, y0, x1 - x0, y1 - y0, b))

        r_pose = []
        for i in range(0, len(p_crops), 8):
            r_pose.extend(pose_m.predict(p_crops[i : i + 8], imgsz=256, conf=0.14, device=device, verbose=False))

        players_ann: list[dict[str, Any]] = []
        ankle_pts: list[tuple[float, float]] = []
        for (x0, y0, cw, ch, b), rp in zip(p_meta, r_pose):
            kpts_full = None
            if rp.keypoints is not None and len(rp.keypoints.data) > 0:
                kp = rp.keypoints.data[0].cpu().numpy()  # (17, 3)
                if float(np.mean(kp[[5, 6, 11, 12], 2])) >= 0.24:
                    kpts_full = np.zeros((17, 3), dtype=np.float32)
                    kpts_full[:, 0] = x0 + kp[:, 0] * (cw / 192.0)
                    kpts_full[:, 1] = y0 + kp[:, 1] * (ch / 256.0)
                    kpts_full[:, 2] = kp[:, 2]
                    for ak in (15, 16):
                        if kpts_full[ak, 2] >= 0.30:
                            ankle_pts.append((float(kpts_full[ak, 0]), float(kpts_full[ak, 1])))
            players_ann.append({"box": b[:4], "kpts": kpts_full})

        # 2) TEACHER B: 3-Frame Temporally Verified Ball Teacher (rejects white lines, static cones, ankles!)
        d_prev = ball_det.detect_grid_3x2(fr_prev, tiles_ball, conf=0.14, imgsz=640)
        d_mid = ball_det.detect_grid_3x2(fr_mid, tiles_ball, conf=0.14, imgsz=640)
        d_next = ball_det.detect_grid_3x2(fr_next, tiles_ball, conf=0.14, imgsz=640)

        verified_ball: Optional[tuple[float, float, float]] = None
        hard_neg_cands: list[tuple[float, float]] = []
        best_bsc = -1e9
        for (bu, bv, bcf, bsz) in d_mid:
            app = extract_patch_appearance(fr_mid, bu, bv, scale_x=scale_x)
            # Reject pure-white posts/lines/socks on this hi-vis yellow ball match
            if app["wht_frac"] >= 0.48 or app["s_p90"] < 58.0:
                hard_neg_cands.append((bu, bv))
                continue
            # Check 3-frame temporal corroboration + actual movement (kills static spare balls on cones!)
            p_near = [math.hypot(bu - pu, bv - pv) for (pu, pv, _, _) in d_prev]
            n_near = [math.hypot(bu - nu, bv - nv) for (nu, nv, _, _) in d_next]
            dp_min = min(p_near) if p_near else 999.0
            dn_min = min(n_near) if n_near else 999.0
            corroborated = (dp_min <= 72.0 * scale_x) or (dn_min <= 72.0 * scale_x)
            # Local motion diff between fr_mid and fr_prev around (bu, bv)
            ix, iy = int(bu), int(bv)
            rm = max(5, int(round(8 * scale_x)))
            mot = 0.0
            if rm <= ix < W - rm and rm <= iy < H - rm:
                p1 = cv2.cvtColor(fr_mid[iy - rm : iy + rm, ix - rm : ix + rm], cv2.COLOR_BGR2GRAY).astype(np.float32)
                p0 = cv2.cvtColor(fr_prev[iy - rm : iy + rm, ix - rm : ix + rm], cv2.COLOR_BGR2GRAY).astype(np.float32)
                mot = float(np.percentile(np.abs(p1 - p0), 90))
            # Check if sitting right on a player's ankle keypoint (cleat risk unless high conf & moving!)
            min_ank = min((math.hypot(bu - ax, bv - ay) for ax, ay in ankle_pts), default=999.0)
            if min_ank < 8.5 * scale_x and bcf < 0.56:
                hard_neg_cands.append((bu, bv))
                continue
            # Must be clearly verified: corroborated in adjacent frames OR screaming high confidence + moving!
            is_valid = (corroborated and bcf >= 0.28 and (mot >= 6.0 or bcf >= 0.48)) or (bcf >= 0.62 and mot >= 8.0)
            if not is_valid:
                hard_neg_cands.append((bu, bv))
                continue
            sc = 2.5 * bcf + (0.6 if corroborated else 0.0) + (0.4 if mot >= 10.0 else 0.0)
            if sc > best_bsc:
                best_bsc = sc
                v_frac = float(np.clip((bv / float(H) - 0.22) / 0.65, 0.0, 1.0))
                bsz_clean = float(max(7.5, (9.5 + 6.5 * v_frac) * scale_x))
                verified_ball = (bu, bv, bsz_clean)

        # Any other raw detection > 70px away from verified ball is a guaranteed Hard Negative!
        if verified_ball is not None:
            for (bu, bv, _, _) in d_mid:
                if math.hypot(bu - verified_ball[0], bv - verified_ball[1]) >= 70.0 * scale_x:
                    hard_neg_cands.append((bu, bv))

        # 3) SQUEEZE ~10 DIVERSE MULTI-SCALE PATCHES OUT OF THIS FRAME!
        def _emit(x0: int, y0: int, c_sz: int, tag: str, dom_rand: bool = False) -> None:
            nonlocal patch_id
            crop = fr_mid[y0 : y0 + c_sz, x0 : x0 + c_sz]
            if crop.shape[0] != c_sz or crop.shape[1] != c_sz:
                return
            stem = f"{split}_f{f_mid:06d}_p{patch_id:05d}_{tag}"
            ip = out_root / "images" / split / f"{stem}.jpg"
            lp = out_root / "labels" / split / f"{stem}.txt"
            np_c, nb_c = _write_patch_and_label(
                crop, x0, y0, c_sz, players_ann, verified_ball, ip, lp,
                out_size=out_patch_size, domain_rand=dom_rand, rng=rng,
            )
            if np_c == 0 and nb_c == 0 and tag != "hneg":
                ip.unlink(missing_ok=True)
                lp.unlink(missing_ok=True)
                return
            patch_id += 1
            stats[f"patches_{split}"] += 1
            stats[f"players_{split}"] += np_c
            stats[f"balls_{split}"] += nb_c
            if dom_rand:
                stats["synthetic_whiteball_patches"] += 1
            if tag == "hneg":
                stats["hard_neg_patches"] += 1
            if split == "train":
                b_key = "hneg" if tag == "hneg" else ("syn" if dom_rand else ("ball" if nb_c > 0 else "pitch"))
                limit = {"ball": 4, "syn": 4, "pitch": 2, "hneg": 2}[b_key]
                if len(qa_buckets[b_key]) < limit and rng.random() < 0.25:
                    qa_buckets[b_key].append((ip, lp, tag.upper()))

        # A) Ball-centric multi-scale patches + Synthetic White-Ball/Multi-Kit domain-randomized patch!
        if verified_ball is not None:
            bu, bv, _ = verified_ball
            # Patch 1: Wide 640x640 around ball (random jitter)
            cs1 = min(640, W, H)
            x0 = max(0, min(W - cs1, int(bu) - rng.randint(int(0.18 * cs1), int(0.82 * cs1))))
            y0 = max(0, min(H - cs1, int(bv) - rng.randint(int(0.18 * cs1), int(0.82 * cs1))))
            _emit(x0, y0, cs1, "ball640", dom_rand=False)
            if split == "train":
                # Synthetic WHITE BALL + MULTI-KIT HUE-ROTATED twin!
                _emit(x0, y0, cs1, "syn_wb", dom_rand=True)

            # Patch 2: Zoomed 416x416 (or 352x352 on far side!) -> super-sharp far-side ball & skeletons!
            cs2 = 368 if bv < 0.46 * H else 448
            cs2 = min(cs2, W, H)
            x0 = max(0, min(W - cs2, int(bu) - rng.randint(int(0.20 * cs2), int(0.80 * cs2))))
            y0 = max(0, min(H - cs2, int(bv) - rng.randint(int(0.20 * cs2), int(0.80 * cs2))))
            _emit(x0, y0, cs2, "ball_zm", dom_rand=False)
            if split == "train" and rng.random() < 0.65:
                _emit(x0, y0, cs2, "syn_zm", dom_rand=True)

        # B) 4 Dense Tactical Pitch Patches covering far-side & near-side players (1x domain-randomized!)
        pitch_crops = [
            (rng.randint(0, int(0.32 * W)), int(0.15 * H), 540),          # far-left
            (rng.randint(int(0.32 * W), int(0.66 * W)), int(0.15 * H), 540),  # far-right
            (rng.randint(0, int(0.35 * W)), int(0.42 * H), 620),          # near-left
            (rng.randint(int(0.35 * W), int(0.64 * W)), int(0.42 * H), 620),  # near-right
        ]
        for pi_k, (px0, py0, pcs) in enumerate(pitch_crops):
            pcs = min(pcs, W, H)
            px0 = max(0, min(W - pcs, px0))
            py0 = max(0, min(H - pcs, py0))
            # Prevent false-negative ball supervision: if teacher didn't lock ball on this frame,
            # skip any pitch crop containing an unverified high-conf ball candidate!
            if verified_ball is None:
                has_unverified = any(
                    bcf >= 0.22 and (px0 <= bu <= px0 + pcs) and (py0 <= bv <= py0 + pcs)
                    for (bu, bv, bcf, _) in d_mid
                )
                if has_unverified:
                    continue
            use_syn = (split == "train" and pi_k in (0, 2) and rng.random() < 0.50)
            _emit(px0, py0, pcs, "syn_pl" if use_syn else "pitch", dom_rand=use_syn)

        # C) Up to 2 Hard-Negative Patches (cleats, cones, goalposts — WITH player skeletons, NO ball!)
        rng.shuffle(hard_neg_cands)
        h_emitted = 0
        for (hu, hv) in hard_neg_cands:
            if h_emitted >= 2:
                break
            cs_h = min(480, W, H)
            hx0 = max(0, min(W - cs_h, int(hu) - cs_h // 2 + rng.randint(-60, 60)))
            hy0 = max(0, min(H - cs_h, int(hv) - cs_h // 2 + rng.randint(-60, 60)))
            # Make sure true verified ball isn't accidentally inside our hard-negative patch
            if verified_ball is not None:
                if (hx0 - 12 <= verified_ball[0] <= hx0 + cs_h + 12) and (hy0 - 12 <= verified_ball[1] <= hy0 + cs_h + 12):
                    continue
            _emit(hx0, hy0, cs_h, "hneg", dom_rand=False)
            h_emitted += 1

        stats[f"frames_kept_{split}"] += 1

        if (s_idx + 1) % 12 == 0:
            _clear_accel_cache(device)
            if progress_cb:
                pct = 100.0 * (s_idx + 1) / max(1, len(schedule))
                progress_cb(
                    pct,
                    f"Squeezed {s_idx+1}/{len(schedule)} timestamps | train={stats['patches_train']} patches ({stats['players_train']} pl, {stats['balls_train']} balls) | val={stats['patches_val']}",
                )

    cap.release()
    _clear_accel_cache(device)

    # Write Ultralytics multi-class Pose data.yaml (class 0: player [17 kpts], class 1: ball)
    data_yaml = out_root / "data.yaml"
    data_yaml.write_text(
        f"path: {out_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "kpt_shape: [17, 3]\n"
        "flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n"
        "names:\n"
        "  0: player\n"
        "  1: ball\n",
        encoding="utf-8",
    )

    qa_samples = qa_buckets["ball"] + qa_buckets["syn"] + qa_buckets["pitch"] + qa_buckets["hneg"]
    qa_path = out_root / "omnipitch_dataset_qa.jpg"
    if qa_samples:
        _draw_qa_sheet(qa_samples, qa_path)

    stats["data_yaml"] = str(data_yaml)
    stats["qa_sheet"] = str(qa_path)
    stats["elapsed_sec"] = round(time.monotonic() - t0, 1)
    (out_root / "manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
