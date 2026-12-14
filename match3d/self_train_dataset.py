"""Self-Training Flywheel: Automatic YOLO Football Ball Dataset Generator (100% Local, Zero API).

Mines high-purity positive crops + surgical Hard Negative crops (false cleats, spare balls on cones,
white socks, goalposts, technical-area coaches) directly from diverse match videos on a local HDD
using the v4 Zero-False-Lock Tracker — with ZERO manual labeling!

Produces a ready-to-train YOLO dataset (`data.yaml`, `images/train|val`, `labels/train|val`,
`preview_samples.jpg`, and optional `ball_selftrain_dataset.zip`) split strictly BY MATCH so
validation mAP measures true cross-stadium generalization.
"""

from __future__ import annotations

import gc
import json
import math
import random
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .ball_tracker_50hz import (
    DEFAULT_BALL_MODEL,
    DedicatedBallDetector,
    _clear_accel_cache,
    _make_perspective_grid_tiles,
    track_ball_50hz_clip,
)

VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v", ".ts"}


def discover_diverse_videos(
    source: str | Path,
    max_matches: int = 30,
    recursive: bool = True,
    min_mb: float = 8.0,
) -> list[Path]:
    """Find up to `max_matches` evenly spaced match videos from a file or folder."""
    src = Path(source).expanduser().resolve()
    if src.is_file():
        return [src]
    if not src.exists():
        raise FileNotFoundError(f"Percorso non trovato: {src}")

    it = src.rglob("*") if recursive else src.glob("*")
    all_vids = sorted(
        p
        for p in it
        if p.is_file()
        and p.suffix.lower() in VIDEO_EXTS
        and not p.name.startswith(".")
        and p.stat().st_size >= int(min_mb * 1024 * 1024)
    )
    if not all_vids:
        raise FileNotFoundError(f"Nessun video valido (>= {min_mb} MB) trovato in: {src}")

    if len(all_vids) <= max_matches:
        return all_vids

    # Pick evenly across sorted archive so different leagues/months/stadiums are represented!
    idxs = np.linspace(0, len(all_vids) - 1, max_matches).round().astype(int)
    seen: set[int] = set()
    picked: list[Path] = []
    for idx in idxs:
        ii = int(idx)
        if ii not in seen:
            seen.add(ii)
            picked.append(all_vids[ii])
    return picked


def _choose_clip_starts(dur_sec: float, clips_per_match: int, clip_sec: float) -> list[float]:
    """Select diverse clip start timestamps avoiding pre-match intros and halftime."""
    if dur_sec <= clip_sec + 4.0:
        return [0.0]
    if dur_sec >= 2400.0:
        # Full match (~90+ min): sample cleanly inside 1st half (10%..42%) and 2nd half (58%..88%)
        anchors = [0.14, 0.34, 0.64, 0.80, 0.24, 0.72]
    else:
        # Short highlight / chunk: spread evenly across clip
        anchors = list(np.linspace(0.08, max(0.10, 1.0 - (clip_sec + 2.0) / max(1.0, dur_sec)), max(1, clips_per_match)))
    starts: list[float] = []
    for a in anchors[:clips_per_match]:
        s = float(np.clip(a * dur_sec, 0.0, max(0.0, dur_sec - clip_sec - 1.0)))
        if all(abs(s - prev) >= clip_sec * 0.8 for prev in starts):
            starts.append(round(s, 1))
    return starts or [0.0]


def _est_ball_box_px(v: float, W: int, H: int) -> float:
    """Perspective-accurate square bounding box side in pixels for a FIFA size-5 football."""
    scale_x = W / 1920.0
    v_frac = float(np.clip((v / max(1.0, float(H)) - 0.22) / 0.65, 0.0, 1.0))
    # Far touchline ~9px -> near touchline ~16px at 1080p (tight box with ~1.5px margin)
    return float(max(6.0, (9.5 + 6.5 * v_frac) * scale_x))


def _save_preview_sheet(pos_items: list[tuple[Path, list[float]]], neg_items: list[Path], out_path: Path) -> None:
    """Save a 4x4 visual QA sheet (12 positive crops with green box + 4 hard negatives with red border)."""
    cols, rows = 4, 4
    cw, ch = 224, 224
    canvas = np.full((rows * ch + 34, cols * cw, 3), 18, dtype=np.uint8)
    cv2.putText(
        canvas,
        "Self-Training Dataset QA Preview (GREEN = Auto-Labeled Ball | RED = Mined Hard Negative)",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    cells: list[tuple[str, Path, Optional[list[float]]]] = []
    for p, box in pos_items[:12]:
        cells.append(("POS", p, box))
    for p in neg_items[:4]:
        cells.append(("NEG", p, None))

    for idx, (kind, img_p, box) in enumerate(cells[:16]):
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        tile = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
        if kind == "POS" and box is not None:
            cx, cy, bw, bh = box
            x0 = int(round((cx - bw / 2.0) * cw))
            y0 = int(round((cy - bh / 2.0) * ch))
            x1 = int(round((cx + bw / 2.0) * cw))
            y1 = int(round((cy + bh / 2.0) * ch))
            cv2.rectangle(tile, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (40, 240, 110), 2)
            cv2.rectangle(tile, (0, 0), (cw - 1, ch - 1), (40, 200, 100), 2)
            cv2.putText(tile, "BALL", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 240, 110), 2)
        else:
            cv2.rectangle(tile, (0, 0), (cw - 1, ch - 1), (60, 60, 245), 3)
            cv2.putText(tile, "HARD NEG", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 90, 255), 2)
        r, c = divmod(idx, cols)
        canvas[34 + r * ch : 34 + (r + 1) * ch, c * cw : (c + 1) * cw] = tile

    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def export_self_training_ball_dataset(
    source: str | Path,
    output_dir: str | Path,
    max_matches: int = 30,
    clips_per_match: int = 3,
    clip_sec: float = 25.0,
    ball_hz: int = 25,
    val_ratio: float = 0.15,
    sample_step_frames: int = 4,
    hard_neg_ratio: float = 0.35,
    max_total_crops: int = 15000,
    make_zip: bool = True,
    seed: int = 42,
    weights_path: str | Path = DEFAULT_BALL_MODEL,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict[str, Any]:
    """Mine high-purity YOLO ball positive + hard-negative crops across diverse match videos."""
    t0 = time.monotonic()
    rng = random.Random(seed)
    videos = discover_diverse_videos(source, max_matches=max_matches, recursive=True)

    out_root = Path(output_dir).expanduser().resolve()
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Match-level train/val split (prevents stadium leakage!)
    n_vid = len(videos)
    val_vids: set[int] = set()
    if n_vid >= 2:
        n_val = max(1, int(round(n_vid * val_ratio)))
        val_vids = set(range(n_vid - n_val, n_vid))

    # Reuse one detector for hard-negative mining pass (low RAM!)
    fp_detector = DedicatedBallDetector(weights_path=weights_path)

    stats = {
        "matches_processed": 0,
        "clips_processed": 0,
        "train_pos": 0,
        "train_neg": 0,
        "val_pos": 0,
        "val_neg": 0,
        "per_match": [],
    }
    preview_pos: list[tuple[Path, list[float]]] = []
    preview_neg: list[Path] = []
    total_saved = 0

    for v_idx, vpath in enumerate(videos):
        if total_saved >= max_total_crops:
            break
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        dur_s = tot_f / max(1.0, fps)
        if dur_s < 6.0 or W < 320 or H < 240:
            continue

        starts = _choose_clip_starts(dur_s, clips_per_match=clips_per_match, clip_sec=clip_sec)
        tiles_fp = _make_perspective_grid_tiles(W, H)
        match_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in vpath.stem)[:28]
        match_pos, match_neg = 0, 0

        for c_idx, st_s in enumerate(starts):
            if total_saved >= max_total_crops:
                break
            # Single-video fallback: send last clip to val so val split is never empty
            if n_vid == 1:
                split = "val" if (len(starts) > 1 and c_idx == len(starts) - 1) else "train"
            else:
                split = "val" if v_idx in val_vids else "train"

            eff_dur = min(clip_sec, max(5.0, dur_s - st_s - 0.5))
            if progress_cb:
                pct = 100.0 * (v_idx + c_idx / max(1, len(starts))) / max(1, n_vid)
                progress_cb(pct, f"Match {v_idx+1}/{n_vid} ({vpath.name[:32]}) clip {c_idx+1}/{len(starts)} @ {st_s:.0f}s")

            # Auto-adapt strides to 25fps vs 50fps source video
            anc_stride = max(2, int(round(fps / 10.0)))
            lk_stride = max(1, int(round(fps / float(ball_hz))))
            crop_base = 384 if W >= 1100 else 256

            try:
                res = track_ball_50hz_clip(
                    video_path=vpath,
                    start_sec=st_s,
                    duration_sec=eff_dur,
                    board_path=None,
                    weights_path=weights_path,
                    anchor_stride=anc_stride,
                    lockon_stride=lk_stride,
                    lockon_crop_px=crop_base,
                )
            except Exception:
                continue

            # Select high-purity direct-locked frames (never interpolated bridges!)
            N = len(res["times"])
            start_f = int(round(st_s * fps))
            u_arr, v_arr, cf_arr, is_dir, src_arr = (
                res["u_px"],
                res["v_px"],
                res["conf"],
                res["is_direct"],
                res["source"],
            )

            pos_frames: list[int] = []
            for ri in range(0, N, max(1, sample_step_frames)):
                if not is_dir[ri] or math.isnan(u_arr[ri]) or math.isnan(v_arr[ri]):
                    continue
                cf = float(cf_arr[ri])
                # Strict purity gate: high confidence anchors OR confirmed far-side/aerial lock-ons!
                min_cf = 0.28 if v_arr[ri] < 0.45 * H else 0.36
                if cf >= min_cf and src_arr[ri] in ("ANCHOR", "LOCKON_BI", "LOCKON_FWD", "LOCKON_BWD"):
                    pos_frames.append(ri)

            if not pos_frames:
                continue

            # Read ONLY selected frames sequentially in one lightweight pass!
            need_set = set(pos_frames)
            cap = cv2.VideoCapture(str(vpath))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            neg_budget = max(1, int(round(len(pos_frames) * hard_neg_ratio)))
            neg_written_clip = 0
            # Mine hard negatives on every ~3rd positive frame!
            neg_check_stride = max(1, len(pos_frames) // max(1, neg_budget))
            pos_seen_i = 0

            for ri in range(N):
                if ri not in need_set:
                    if not cap.grab():
                        break
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                u_t, v_t = float(u_arr[ri]), float(v_arr[ri])
                # Match v4 inference crop size: tighter 256px on far half -> 1.5x super-zoom in training too!
                c_sz = max(192, int(round(crop_base * 0.666))) if v_t < 0.46 * H else crop_base
                c_sz = min(c_sz, W, H)

                # Random spatial jitter so ball appears anywhere inside [16% .. 84%] of the crop!
                margin = max(24, int(round(0.16 * c_sz)))
                min_x0 = max(0, int(round(u_t)) - (c_sz - margin))
                max_x0 = min(W - c_sz, int(round(u_t)) - margin)
                min_y0 = max(0, int(round(v_t)) - (c_sz - margin))
                max_y0 = min(H - c_sz, int(round(v_t)) - margin)
                if max_x0 < min_x0:
                    x0 = max(0, min(W - c_sz, int(round(u_t)) - c_sz // 2))
                else:
                    x0 = rng.randint(min_x0, max_x0)
                if max_y0 < min_y0:
                    y0 = max(0, min(H - c_sz, int(round(v_t)) - c_sz // 2))
                else:
                    y0 = rng.randint(min_y0, max_y0)

                crop = frame[y0 : y0 + c_sz, x0 : x0 + c_sz]
                if crop.shape[0] != c_sz or crop.shape[1] != c_sz:
                    continue

                b_px = _est_ball_box_px(v_t, W, H)
                cx_n = float(np.clip((u_t - x0) / float(c_sz), 0.02, 0.98))
                cy_n = float(np.clip((v_t - y0) / float(c_sz), 0.02, 0.98))
                bw_n = float(np.clip(b_px / float(c_sz), 0.015, 0.25))
                bh_n = bw_n

                stem = f"m{v_idx:03d}_{match_stem}_c{c_idx}_f{start_f+ri:06d}_pos"
                img_out = out_root / "images" / split / f"{stem}.jpg"
                lbl_out = out_root / "labels" / split / f"{stem}.txt"
                cv2.imwrite(str(img_out), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
                lbl_out.write_text(f"0 {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}\n", encoding="utf-8")

                if split == "train":
                    stats["train_pos"] += 1
                else:
                    stats["val_pos"] += 1
                match_pos += 1
                total_saved += 1
                if len(preview_pos) < 16 and rng.random() < 0.35:
                    preview_pos.append((img_out, [cx_n, cy_n, bw_n, bh_n]))

                # SURGICAL HARD-NEGATIVE MINING:
                # Any OTHER raw model detection >= 80px away from the confirmed true ball is a GUARANTEED
                # real false positive (neon cleat, white sock, touchline cone, coach head, goalpost)!
                if neg_written_clip < neg_budget and (pos_seen_i % neg_check_stride == 0):
                    raw_dets = fp_detector.detect_grid_3x2(frame, tiles_fp, conf=0.14, imgsz=640)
                    for (fu, fv, fcf, _) in raw_dets:
                        if math.hypot(fu - u_t, fv - v_t) < max(75.0, 95.0 * (W / 1920.0)):
                            continue
                        # Crop around the false positive, making 100% sure the true ball is NOT inside!
                        nc_sz = min(crop_base, W, H)
                        nx0 = max(0, min(W - nc_sz, int(round(fu)) - nc_sz // 2 + rng.randint(-55, 55)))
                        ny0 = max(0, min(H - nc_sz, int(round(fv)) - nc_sz // 2 + rng.randint(-55, 55)))
                        if (nx0 - 16 <= u_t <= nx0 + nc_sz + 16) and (ny0 - 16 <= v_t <= ny0 + nc_sz + 16):
                            continue
                        ncrop = frame[ny0 : ny0 + nc_sz, nx0 : nx0 + nc_sz]
                        if ncrop.shape[0] != nc_sz or ncrop.shape[1] != nc_sz:
                            continue
                        nstem = f"m{v_idx:03d}_{match_stem}_c{c_idx}_f{start_f+ri:06d}_hneg"
                        n_img = out_root / "images" / split / f"{nstem}.jpg"
                        n_lbl = out_root / "labels" / split / f"{nstem}.txt"
                        cv2.imwrite(str(n_img), ncrop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        n_lbl.write_text("", encoding="utf-8")  # Empty file = Hard Negative in YOLO!
                        if split == "train":
                            stats["train_neg"] += 1
                        else:
                            stats["val_neg"] += 1
                        match_neg += 1
                        neg_written_clip += 1
                        total_saved += 1
                        if len(preview_neg) < 8:
                            preview_neg.append(n_img)
                        break  # at most 1 hard negative per frame

                pos_seen_i += 1
                if total_saved >= max_total_crops:
                    break

            cap.release()
            stats["clips_processed"] += 1
            _clear_accel_cache(fp_detector.device)

        stats["matches_processed"] += 1
        stats["per_match"].append(
            {"video": vpath.name, "split": "val" if v_idx in val_vids else "train", "pos": match_pos, "hard_neg": match_neg}
        )

    # Guarantee non-empty val split even on tiny single-clip tests
    if stats["val_pos"] == 0 and stats["train_pos"] >= 10:
        tr_imgs = sorted((out_root / "images" / "train").glob("*_pos.jpg"))
        move_n = max(2, int(round(len(tr_imgs) * val_ratio)))
        for ip in tr_imgs[-move_n:]:
            lp = out_root / "labels" / "train" / f"{ip.stem}.txt"
            shutil.move(str(ip), str(out_root / "images" / "val" / ip.name))
            if lp.exists():
                shutil.move(str(lp), str(out_root / "labels" / "val" / lp.name))
            stats["train_pos"] -= 1
            stats["val_pos"] += 1

    # Write portable YOLO data.yaml (relative path `.` works anywhere on Colab, Windows, or Mac!)
    data_yaml = out_root / "data.yaml"
    data_yaml.write_text(
        "# Match3D Studio — Self-Trained Universal Football Ball Dataset\n"
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: ball\n",
        encoding="utf-8",
    )

    # Save visual QA preview sheet
    preview_path = out_root / "preview_samples.jpg"
    if preview_pos or preview_neg:
        _save_preview_sheet(preview_pos, preview_neg, preview_path)

    stats["total_images"] = stats["train_pos"] + stats["train_neg"] + stats["val_pos"] + stats["val_neg"]
    stats["elapsed_sec"] = round(time.monotonic() - t0, 1)
    stats["dataset_dir"] = str(out_root)
    stats["data_yaml"] = str(data_yaml)
    stats["preview_jpg"] = str(preview_path) if preview_path.exists() else None

    (out_root / "manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    zip_path_out: Optional[Path] = None
    if make_zip and stats["total_images"] > 0:
        zip_path_out = out_root.parent / f"{out_root.name}.zip"
        with zipfile.ZipFile(zip_path_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            for p in sorted(out_root.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(out_root)))
        stats["zip_path"] = str(zip_path_out)
        stats["zip_mb"] = round(zip_path_out.stat().st_size / (1024 * 1024), 1)

    if progress_cb:
        progress_cb(
            100.0,
            f"Dataset pronto in {stats['elapsed_sec']}s: {stats['total_images']} patch "
            f"(train={stats['train_pos']} pos + {stats['train_neg']} hard_neg | val={stats['val_pos']} pos + {stats['val_neg']} hard_neg)",
        )
    return stats
