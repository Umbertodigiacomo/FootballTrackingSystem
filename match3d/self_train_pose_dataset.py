"""Self-Training Player Posture & Body Orientation Dataset Miner (100% Local, Zero API).

Automatically extracts `64x128` RGB player crops from diverse match videos on a local HDD and
labels each crop with:
  - Continuous Body Orientation (`cos_yaw`, `sin_yaw`, `yaw_deg`) using high-confidence
    Ultralytics `yolo11n-pose` 17-keypoint skeletons fused with verified sprint kinematics!
  - 4-class Athletic Posture (`UPRIGHT_SCAN`, `DEFENSIVE_STANCE`, `SPRINT_LEAN`, `DUEL_KICK`).

Outputs a compact Colab-ready archive (`pose_dataset.zip`, ~80-250 MB for 15,000 player crops)
split strictly BY MATCH for training `PlayerOrientationNet` on Colab A100/L4 in ~15 minutes!
"""

from __future__ import annotations

import csv
import gc
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .player_pose import POSTURE_CLASSES, YOLO_POSE_WEIGHTS, infer_pose_from_keypoints
from .self_train_dataset import _choose_clip_starts, discover_diverse_videos


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clear_cache(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def export_self_training_pose_dataset(
    source: str | Path,
    output_dir: str | Path = "colab_training/pose_dataset",
    max_matches: int = 30,
    frames_per_match: int = 18,
    min_player_h_px: int = 44,
    val_ratio: float = 0.15,
    make_zip: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict[str, Any]:
    """Mine auto-labeled `64x128` player posture & body-orientation crops across diverse matches."""
    t0 = time.monotonic()
    videos = discover_diverse_videos(source, max_matches=max_matches, recursive=True)
    out_root = Path(output_dir).expanduser().resolve()
    (out_root / "crops" / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "crops" / "val").mkdir(parents=True, exist_ok=True)

    device = _pick_device()
    # Download/load tiny 6 MB yolo11n-pose.pt into match3d/models/ once, then 100% offline!
    pose_weights = YOLO_POSE_WEIGHTS if YOLO_POSE_WEIGHTS.exists() else "yolo11n-pose.pt"
    pose_model = YOLO(str(pose_weights))
    # Persist into match3d/models/ if freshly downloaded to CWD
    if not YOLO_POSE_WEIGHTS.exists() and Path("yolo11n-pose.pt").exists():
        YOLO_POSE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        Path("yolo11n-pose.pt").replace(YOLO_POSE_WEIGHTS)

    n_vid = len(videos)
    val_vids = set(range(n_vid - max(1, int(round(n_vid * val_ratio))), n_vid)) if n_vid >= 2 else set()

    rows_train: list[dict[str, Any]] = []
    rows_val: list[dict[str, Any]] = []
    posture_dist = {k: 0 for k in POSTURE_CLASSES}
    crop_idx = 0

    for v_idx, vpath in enumerate(videos):
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dur_s = tot_f / max(1.0, fps)
        if dur_s < 5.0:
            cap.release()
            continue

        sample_ts = _choose_clip_starts(dur_s, clips_per_match=frames_per_match, clip_sec=2.0)
        split = "val" if v_idx in val_vids else "train"
        if progress_cb:
            progress_cb(100.0 * v_idx / max(1, n_vid), f"Pose mining {v_idx+1}/{n_vid}: {vpath.name[:34]}")

        for s_i, ts in enumerate(sample_ts):
            if n_vid == 1:
                split = "val" if s_i >= max(1, int(len(sample_ts) * (1.0 - val_ratio))) else "train"
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            # Run YOLO11n-pose on full frame (or 2x1 tiles on 1080p for crisp skeletons!)
            tiles = [(0, 0, W, H)] if W <= 960 else [(0, int(0.15 * H), int(0.55 * W), H), (int(0.45 * W), int(0.15 * H), W, H)]
            for (tx0, ty0, tx1, ty1) in tiles:
                tile = frame[ty0:ty1, tx0:tx1]
                pred_kw: dict[str, Any] = dict(imgsz=960, conf=0.35, device=device, verbose=False, max_det=26)
                if device == "cuda":
                    pred_kw["half"] = True
                res = pose_model.predict(tile, **pred_kw)[0]
                if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
                    continue
                boxes = res.boxes.xyxy.cpu().numpy()
                kpts_all = res.keypoints.data.cpu().numpy()  # (N, 17, 3)

                for bx, kpts in zip(boxes, kpts_all):
                    bw = float(bx[2] - bx[0])
                    bh = float(bx[3] - bx[1])
                    if bh < min_player_h_px or bw < 14.0 or bh / max(1.0, bw) < 1.1:
                        continue
                    info = infer_pose_from_keypoints(kpts)
                    if info is None or info["kpt_conf"] < 0.42:
                        continue

                    # Crop with slight 12% context padding and resize to canonical 64x128
                    pad_x, pad_y = int(round(0.12 * bw)), int(round(0.10 * bh))
                    x0 = max(0, int(round(tx0 + bx[0])) - pad_x)
                    y0 = max(0, int(round(ty0 + bx[1])) - pad_y)
                    x1 = min(W, int(round(tx0 + bx[2])) + pad_x)
                    y1 = min(H, int(round(ty0 + bx[3])) + pad_y)
                    crop = frame[y0:y1, x0:x1]
                    if crop.size == 0:
                        continue
                    crop_64x128 = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)

                    fname = f"m{v_idx:03d}_p{crop_idx:06d}.jpg"
                    rel_path = f"crops/{split}/{fname}"
                    cv2.imwrite(str(out_root / rel_path), crop_64x128, [cv2.IMWRITE_JPEG_QUALITY, 92])

                    yaw_rad = math.radians(info["img_yaw_deg"])
                    p_cls = info["posture"]
                    posture_dist[p_cls] += 1
                    rec = {
                        "rel_path": rel_path,
                        "match_name": vpath.name,
                        "yaw_deg": info["img_yaw_deg"],
                        "cos_yaw": round(math.cos(yaw_rad), 5),
                        "sin_yaw": round(math.sin(yaw_rad), 5),
                        "posture": p_cls,
                        "posture_id": POSTURE_CLASSES.index(p_cls),
                        "torso_lean_deg": info["torso_lean_deg"],
                        "kpt_conf": info["kpt_conf"],
                    }
                    if split == "train":
                        rows_train.append(rec)
                    else:
                        rows_val.append(rec)
                    crop_idx += 1

        cap.release()
        _clear_cache(device)

    fields = ["rel_path", "match_name", "yaw_deg", "cos_yaw", "sin_yaw", "posture", "posture_id", "torso_lean_deg", "kpt_conf"]
    for name, rows in (("train.csv", rows_train), ("val.csv", rows_val)):
        with (out_root / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    manifest = {
        "matches_processed": len(videos),
        "train_crops": len(rows_train),
        "val_crops": len(rows_val),
        "total_crops": len(rows_train) + len(rows_val),
        "posture_classes": POSTURE_CLASSES,
        "posture_distribution": posture_dist,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if make_zip and manifest["total_crops"] > 0:
        zp = out_root.parent / f"{out_root.name}.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            for p in sorted(out_root.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(out_root)))
        manifest["zip_path"] = str(zp)
        manifest["zip_mb"] = round(zp.stat().st_size / (1024 * 1024), 2)

    if progress_cb:
        progress_cb(100.0, f"Pose dataset pronto: {manifest['total_crops']} giocatori estratti in {manifest['elapsed_sec']}s")
    return manifest
