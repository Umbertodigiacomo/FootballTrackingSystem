"""Match3D Studio — Overnight Pro GPU Dataset Builder (RT-DETR Zero-NMS + ProBall v2 + OffScreen Transformer).

Combines TWO high-value sources automatically on Google Colab Cloud GPU (zero manual labeling!):
  1. Public CC-BY-4.0 Human-Labeled Football Dataset (`martinjolif/football-player-detection`)
     with real human annotations of overlapping players in crowds, goalkeepers, referees, and balls.
  2. All user matches already sitting in `My Drive/match3d_training/matches/` processed via:
       - Dual-Teacher (`martinjolif/yolo-football-player-detection` + `YOLO11x`) for crisp GK/Ref/Player labels
       - 32-Keypoint FIFA Pitch Homography (`martinjolif/yolo-football-pitch-detection`) for:
           (a) Explicit Penalty-Spot & Center-Spot Hard Negatives (`(11,34)`, `(94,34)`, `(52.5,34)`)
           (b) Clean 2D FIFA multi-player sequences (`offscreen_sequences.npz`) to train our
               self-supervised `OffScreenGhostTransformer`!

Canonical 4-class schema across ALL models:
  0: player
  1: goalkeeper
  2: referee
  3: ball
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from colab_training.build_pro_10match_datasets import (
    _detect_ball_cands,
    _draw_qa_grid,
    _grass_ratio,
    _is_on_pitch_local,
    _make_ball_tiles,
    _write_3frame_ball_patch,
    _write_rgb_patch,
    discover_videos,
    make_3frame_motion_stack,
)
from match3d.pitch_calibration import _FIFA_32_KPTS_M
from match3d.pitch_model import PITCH_LENGTH, PITCH_WIDTH

# HuggingFace `martinjolif/football-player-detection` class map:
#   HF:  0:ball, 1:goalkeeper, 2:player, 3:referee
#   Ours: 0:player, 1:goalkeeper, 2:referee, 3:ball
_HF_TO_CANONICAL_CLS = {0: 3, 1: 1, 2: 0, 3: 2}
_FIXED_SPOTS_M = np.array(
    [[11.0, 34.0], [PITCH_LENGTH - 11.0, 34.0], [0.5 * PITCH_LENGTH, 0.5 * PITCH_WIDTH]],
    dtype=np.float64,
)


def _download_hf_assets(cache_dir: Path) -> dict[str, Path]:
    """Download public CC-BY-4.0 / AGPL-3.0 football assets from HuggingFace (zero auth required)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    hf_ds_dir = cache_dir / "hf_football_players"
    if not (hf_ds_dir / "data" / "train" / "images").exists():
        print("⬇️  Downloading human-labeled dataset `martinjolif/football-player-detection`...", flush=True)
        snapshot_download(
            repo_id="martinjolif/football-player-detection",
            repo_type="dataset",
            local_dir=str(hf_ds_dir),
        )

    player_teacher_pt = Path(
        hf_hub_download(
            repo_id="martinjolif/yolo-football-player-detection",
            filename="yolo-football-player-detection.pt",
            local_dir=str(cache_dir / "hf_models"),
        )
    )
    pitch_kp_pt = Path(
        hf_hub_download(
            repo_id="martinjolif/yolo-football-pitch-detection",
            filename="yolo-football-pitch-detection.pt",
            local_dir=str(cache_dir / "hf_models"),
        )
    )
    return {
        "hf_dataset_dir": hf_ds_dir,
        "player_teacher_pt": player_teacher_pt,
        "pitch_kp_pt": pitch_kp_pt,
    }


def _ingest_human_labeled_dataset(
    hf_ds_dir: Path,
    det_root: Path,
    out_patch_size: int = 640,
    tile_crops_per_train_img: int = 4,
) -> dict[str, int]:
    """Import human-labeled football crowds/GKs/Refs/balls (BOTH full frames + zoomed 2x2 crops!)."""
    stats = {"train_imgs": 0, "val_imgs": 0, "players": 0, "gks": 0, "refs": 0, "balls": 0}
    data_dir = hf_ds_dir / "data"
    split_map = [("train", "train"), ("valid", "val"), ("test", "val")]

    for src_sp, dst_sp in split_map:
        img_dir = data_dir / src_sp / "images"
        lbl_dir = data_dir / src_sp / "labels"
        if not img_dir.exists():
            continue
        img_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        for idx, ip in enumerate(img_files):
            lp = lbl_dir / f"{ip.stem}.txt"
            if not lp.exists():
                continue
            bgr = cv2.imread(str(ip))
            if bgr is None:
                continue
            H, W = bgr.shape[:2]
            raw_lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            boxes: list[tuple[list[float], int]] = []
            for ln in raw_lines:
                parts = ln.split()
                if len(parts) < 5:
                    continue
                old_c = int(float(parts[0]))
                new_c = _HF_TO_CANONICAL_CLS.get(old_c)
                if new_c is None:
                    continue
                cx, cy, bw, bh = float(parts[1]) * W, float(parts[2]) * H, float(parts[3]) * W, float(parts[4]) * H
                x1, y1 = max(0.0, cx - 0.5 * bw), max(0.0, cy - 0.5 * bh)
                x2, y2 = min(float(W), cx + 0.5 * bw), min(float(H), cy + 0.5 * bh)
                if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0:
                    boxes.append(([x1, y1, x2, y2], new_c))
            if not boxes:
                continue

            # 1) Emit full frame (resized cleanly to out_patch_size) so RT-DETR learns full-frame pitch scale!
            stem_full = f"hf_{src_sp}_{idx:05d}_full"
            out_img = det_root / "images" / dst_sp / f"{stem_full}.jpg"
            out_lbl = det_root / "labels" / dst_sp / f"{stem_full}.txt"
            cv2.imwrite(str(out_img), cv2.resize(bgr, (out_patch_size, out_patch_size), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 93])
            lbl_out = []
            for (x1, y1, x2, y2), c in boxes:
                lbl_out.append(f"{c} {0.5*(x1+x2)/W:.6f} {0.5*(y1+y2)/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
                if c == 0: stats["players"] += 1
                elif c == 1: stats["gks"] += 1
                elif c == 2: stats["refs"] += 1
                elif c == 3: stats["balls"] += 1
            out_lbl.write_text("\n".join(lbl_out) + "\n", encoding="utf-8")
            stats[f"{dst_sp}_imgs"] += 1

            # 2) Emit overlapping 2x2 zoomed crops on train split (so RT-DETR masters SAHI close-ups & far-side!)
            if dst_sp == "train" and tile_crops_per_train_img > 0 and min(W, H) >= 480:
                cs = min(int(0.60 * min(W, H)), 640)
                coords = [
                    (0, int(0.08 * H)),
                    (max(0, W - cs), int(0.08 * H)),
                    (max(0, (W - cs) // 2), int(0.14 * H)),
                    (max(0, (W - cs) // 2), max(0, H - cs)),
                ]
                for ci, (x0, y0) in enumerate(coords[:tile_crops_per_train_img]):
                    x0 = max(0, min(W - cs, x0))
                    y0 = max(0, min(H - cs, y0))
                    crop = bgr[y0 : y0 + cs, x0 : x0 + cs]
                    c_lines = []
                    for (x1, y1, x2, y2), c in boxes:
                        ix1, iy1 = max(float(x0), x1), max(float(y0), y1)
                        ix2, iy2 = min(float(x0 + cs), x2), min(float(y0 + cs), y2)
                        if (ix2 - ix1) < 3.0 or (iy2 - iy1) < 3.0:
                            continue
                        orig_a = max(1.0, (x2 - x1) * (y2 - y1))
                        if ((ix2 - ix1) * (iy2 - iy1)) / orig_a < 0.35:
                            continue
                        c_lines.append(
                            f"{c} {(0.5*(ix1+ix2)-x0)/cs:.6f} {(0.5*(iy1+iy2)-y0)/cs:.6f} {(ix2-ix1)/cs:.6f} {(iy2-iy1)/cs:.6f}"
                        )
                    if len(c_lines) < 2:
                        continue
                    stem_c = f"hf_{src_sp}_{idx:05d}_c{ci}"
                    cv2.imwrite(
                        str(det_root / "images" / "train" / f"{stem_c}.jpg"),
                        cv2.resize(crop, (out_patch_size, out_patch_size), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 93],
                    )
                    (det_root / "labels" / "train" / f"{stem_c}.txt").write_text("\n".join(c_lines) + "\n", encoding="utf-8")
                    stats["train_imgs"] += 1

    print(f"✅ Human-labeled HF dataset ingested: {json.dumps(stats)}", flush=True)
    return stats


def _estimate_frame_homography_gpu(pitch_m: YOLO, bgr: np.ndarray, device: str, use_half: bool) -> Optional[np.ndarray]:
    """Predict H_img_to_pitch on GPU using our 32-keypoint FIFA pitch model."""
    H, W = bgr.shape[:2]
    res = pitch_m.predict(bgr, imgsz=640, conf=0.22, device=device, half=use_half, verbose=False)[0]
    if res.keypoints is None or res.keypoints.xy is None or len(res.keypoints.xy) == 0:
        return None
    xy = res.keypoints.xy[0].cpu().numpy().astype(np.float64)
    if xy.shape[0] != 32:
        return None
    cf = res.keypoints.conf[0].cpu().numpy().astype(np.float64) if res.keypoints.conf is not None else np.ones(32)
    margin = max(5.0, 0.008 * min(W, H))
    valid = (cf >= 0.42) & (xy[:, 0] >= margin) & (xy[:, 0] <= W - margin) & (xy[:, 1] >= margin) & (xy[:, 1] <= H - margin)
    idxs = np.where(valid)[0]
    if len(idxs) < 5:
        return None
    img_pts = xy[idxs]
    pitch_pts = _FIFA_32_KPTS_M[idxs]
    if float(np.std(pitch_pts[:, 0])) < 4.0 or float(np.std(pitch_pts[:, 1])) < 4.0:
        return None
    H_p2i, mask = cv2.findHomography(pitch_pts, img_pts, cv2.RANSAC, ransacReprojThreshold=max(6.0, 0.009 * W))
    if H_p2i is None or mask is None or int(mask.sum()) < 5:
        return None
    try:
        H_i2p = np.linalg.inv(H_p2i)
        if abs(H_i2p[2, 2]) < 1e-8:
            return None
        return H_i2p / H_i2p[2, 2]
    except np.linalg.LinAlgError:
        return None


def _project_fixed_spots_to_img(H_img_to_pitch: np.ndarray, W: int, H: int) -> list[tuple[float, float]]:
    """Project the 2 penalty spots and center spot into pixel coordinates for explicit Hard-Negative mining."""
    try:
        H_p2i = np.linalg.inv(H_img_to_pitch)
    except np.linalg.LinAlgError:
        return []
    pts_h = np.hstack([_FIXED_SPOTS_M, np.ones((len(_FIXED_SPOTS_M), 1), dtype=np.float64)])
    proj = (H_p2i @ pts_h.T).T
    out = []
    for row in proj:
        if row[2] <= 1e-4:
            continue
        u, v = float(row[0] / row[2]), float(row[1] / row[2])
        if 40 <= u <= W - 40 and 40 <= v <= H - 40:
            out.append((u, v))
    return out


def _dual_teacher_players(
    fb_teacher: YOLO,
    coco_teacher: YOLO,
    bgr: np.ndarray,
    tiles_pl: list[tuple[int, int, int, int]],
    device: str,
    use_half: bool,
) -> list[tuple[list[float], int]]:
    """Combine football-specialized teacher (accurate GK/Ref/Player) + YOLO11x (extra far-side recall)."""
    H, W = bgr.shape[:2]
    scale_x = W / 1920.0
    crops = [bgr[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles_pl]

    # 1) Specialized football teacher (`0:ball, 1:goalkeeper, 2:player, 3:referee` -> remapped!)
    r_fb = fb_teacher.predict(crops, imgsz=640, conf=0.30, device=device, half=use_half, verbose=False)
    # 2) Flagship YOLO11x person recall booster
    r_co = coco_teacher.predict(crops, imgsz=640, conf=0.32, classes=[0], device=device, half=use_half, verbose=False)

    raw: list[tuple[list[float], float, int]] = []
    for (x0, y0, _, _), r in zip(tiles_pl, r_fb):
        if r.boxes is None:
            continue
        for bx, cf, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            canon = _HF_TO_CANONICAL_CLS.get(int(cl))
            if canon not in (0, 1, 2):
                continue
            bw, bh = float(bx[2] - bx[0]), float(bx[3] - bx[1])
            if 12 * scale_x <= bh <= 165 * scale_x and 5 * scale_x <= bw <= 110 * scale_x:
                gx1, gy1, gx2, gy2 = x0 + float(bx[0]), y0 + float(bx[1]), x0 + float(bx[2]), y0 + float(bx[3])
                if _is_on_pitch_local(bgr, 0.5 * (gx1 + gx2), gy2):
                    # Prioritize specialized football teacher slightly over generic COCO
                    raw.append(([gx1, gy1, gx2, gy2], float(cf) + 0.15, canon))

    for (x0, y0, _, _), r in zip(tiles_pl, r_co):
        if r.boxes is None:
            continue
        for bx, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            bw, bh = float(bx[2] - bx[0]), float(bx[3] - bx[1])
            if 12 * scale_x <= bh <= 165 * scale_x and 5 * scale_x <= bw <= 110 * scale_x:
                gx1, gy1, gx2, gy2 = x0 + float(bx[0]), y0 + float(bx[1]), x0 + float(bx[2]), y0 + float(bx[3])
                if _is_on_pitch_local(bgr, 0.5 * (gx1 + gx2), gy2):
                    raw.append(([gx1, gy1, gx2, gy2], float(cf), 0))

    raw.sort(key=lambda t: -t[1])
    kept: list[tuple[list[float], int]] = []
    for bx, _, cl in raw:
        ax1, ay1, ax2, ay2 = bx
        aa = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        dup = False
        for kbx, _ in kept:
            ix1, iy1 = max(ax1, kbx[0]), max(ay1, kbx[1])
            ix2, iy2 = min(ax2, kbx[2]), min(ay2, kbx[3])
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                ka = max(1.0, (kbx[2] - kbx[0]) * (kbx[3] - kbx[1]))
                if inter / (aa + ka - inter) > 0.45 or inter / min(aa, ka) > 0.65:
                    dup = True
                    break
        if not dup:
            kept.append((bx, cl))
    return kept


def build_overnight_pro_datasets(
    matches_dir: str | Path,
    output_root: str | Path,
    ball_teacher_weights: str | Path,
    frames_per_match: int = 100,
    max_matches: int = 20,
    out_patch_size: int = 640,
) -> dict[str, Any]:
    """Build ALL 3 overnight datasets cleanly (crash-safe per match!) directly on Colab GPU."""
    t_all = time.monotonic()
    device = "cuda:0" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    use_half = device.startswith("cuda")

    out_root = Path(output_root).expanduser().resolve()
    det_root = out_root / "rtdetr_det"
    b3f_root = out_root / "proball_3frame_v2"
    ckpt_dir = out_root / "_checkpoints"
    seq_dir = out_root / "_offscreen_seqs"
    for root in (det_root, b3f_root):
        for sp in ("train", "val"):
            (root / "images" / sp).mkdir(parents=True, exist_ok=True)
            (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seq_dir.mkdir(parents=True, exist_ok=True)

    # 1) Download HuggingFace human-labeled dataset + football teachers + 32-kpt pitch model
    hf = _download_hf_assets(out_root / "_hf_cache")
    hf_flag = ckpt_dir / "hf_ingested.json"
    if not hf_flag.exists():
        hf_stats = _ingest_human_labeled_dataset(hf["hf_dataset_dir"], det_root, out_patch_size=out_patch_size)
        hf_flag.write_text(json.dumps(hf_stats, indent=2), encoding="utf-8")
    else:
        hf_stats = json.loads(hf_flag.read_text(encoding="utf-8"))
        print(f"⏭️  HF human-labeled dataset already ingested: {hf_stats}", flush=True)

    videos = discover_videos(matches_dir)[:max_matches]
    if not videos:
        raise FileNotFoundError(f"No match videos found in {matches_dir}")
    held_out_match = videos[-1] if len(videos) >= 4 else None

    print(f"🚀 Loading Dual-Teacher + 32-Kpt Pitch + Ball Teacher on {device}...", flush=True)
    fb_teacher = YOLO(str(hf["player_teacher_pt"]))
    coco_teacher = YOLO("yolo11x.pt")
    ball_teacher = YOLO(str(ball_teacher_weights))
    pitch_teacher = YOLO(str(hf["pitch_kp_pt"]))

    rng = random.Random(2026)
    qa_det_samples: list[tuple[Path, Path, str]] = []
    qa_3f_samples: list[tuple[Path, Path, str]] = []
    per_match_stats: list[dict[str, Any]] = []

    for m_idx, vpath in enumerate(videos):
        m_hash = hashlib.md5(vpath.name.encode("utf-8")).hexdigest()[:8]
        ckpt_file = ckpt_dir / f"{m_hash}_{vpath.stem[:24]}.json"
        if ckpt_file.exists():
            print(f"[{m_idx+1}/{len(videos)}] ⏭️  Already extracted {vpath.name} — resuming cleanly!", flush=True)
            per_match_stats.append(json.loads(ckpt_file.read_text(encoding="utf-8")))
            continue

        t_m0 = time.monotonic()
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dur_s = tot_f / max(1.0, fps)
        if tot_f < 100 or W < 320:
            cap.release()
            continue

        step_f = max(1, int(round(fps / 25.0)))
        tiles_ball = _make_ball_tiles(W, H)
        tiles_pl = [
            (0, int(0.10 * H), int(0.40 * W), int(0.62 * H)),
            (int(0.30 * W), int(0.10 * H), int(0.70 * W), int(0.62 * H)),
            (int(0.60 * W), int(0.10 * H), W, int(0.62 * H)),
            (0, int(0.45 * H), int(0.40 * W), H),
            (int(0.30 * W), int(0.45 * H), int(0.70 * W), H),
            (int(0.60 * W), int(0.45 * H), W, H),
        ]

        n_samp = max(35, min(frames_per_match, int(dur_s / 8.0))) if dur_s < 1200 else frames_per_match
        if held_out_match is not None and vpath == held_out_match:
            n_samp = min(n_samp, 55)
        ts_list = np.linspace(max(25.0, 0.03 * dur_s), max(35.0, 0.96 * dur_s), n_samp).tolist()
        sample_f_idxs = [int(round(t * fps)) for t in ts_list]

        m_stats = {
            "match": vpath.name,
            "is_heldout_val": bool(held_out_match is not None and vpath == held_out_match),
            "det_patches": 0,
            "b3f_patches": 0,
            "balls_verified": 0,
            "spot_hard_negs": 0,
            "offscreen_frames": 0,
        }
        offscreen_records: list[dict[str, Any]] = []
        print(f"\n[{m_idx+1}/{len(videos)}] 🎬 {vpath.name} ({W}x{H}@{fps:.0f}fps, {dur_s/60:.1f}m, {n_samp} bursts)...", flush=True)

        p_seq = 0
        for s_i, f_mid in enumerate(sample_f_idxs):
            if f_mid < 2 * step_f + 2 or f_mid + 2 * step_f + 2 >= tot_f:
                continue
            if held_out_match is not None and vpath == held_out_match:
                split = "val"
            elif held_out_match is not None:
                split = "val" if (f_mid / float(tot_f)) >= 0.88 else "train"
            else:
                split = "val" if (f_mid / float(tot_f)) >= 0.84 else "train"

            cap.set(cv2.CAP_PROP_POS_FRAMES, f_mid - 2 * step_f)
            need_n = 4 * step_f + 1
            buf = []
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

            # A) Dual-Teacher Players + Crisp GK + Crisp Referee!
            role_boxes = _dual_teacher_players(fb_teacher, coco_teacher, f_0, tiles_pl, device, use_half)
            if len(role_boxes) < 6:
                continue

            # B) 32-Keypoint Pitch Homography -> Penalty/Center Spot Hard Negs + 2D Off-Screen Sequences!
            H_i2p = _estimate_frame_homography_gpu(pitch_teacher, f_0, device, use_half)
            spot_pxs = _project_fixed_spots_to_img(H_i2p, W, H) if H_i2p is not None else []

            # C) 5-Frame Temporally + Kinematically Verified Ball Ensemble!
            scale_x = W / 1920.0
            foot_pts = [(0.5 * (b[0] + b[2]), b[3]) for b, _ in role_boxes]
            d_m1 = _detect_ball_cands(f_m1, ball_teacher, None, tiles_ball, device, use_half)
            d_0 = _detect_ball_cands(f_0, ball_teacher, coco_teacher, tiles_ball, device, use_half)
            d_p1 = _detect_ball_cands(f_p1, ball_teacher, None, tiles_ball, device, use_half)
            d_m2 = _detect_ball_cands(f_m2, ball_teacher, None, tiles_ball, device, use_half) if d_0 else []
            d_p2 = _detect_ball_cands(f_p2, ball_teacher, None, tiles_ball, device, use_half) if d_0 else []

            verified_ball: Optional[tuple[float, float, float]] = None
            hard_neg_cands: list[tuple[float, float]] = []
            best_sc = -1e9
            for (bu, bv, bcf, bsz) in d_0:
                if not _is_on_pitch_local(f_0, bu, bv) and bcf < 0.62:
                    hard_neg_cands.append((bu, bv))
                    continue
                dm1 = min((math.hypot(bu - u, bv - v) for u, v, _, _ in d_m1), default=999.0)
                dp1 = min((math.hypot(bu - u, bv - v) for u, v, _, _ in d_p1), default=999.0)
                dm2 = min((math.hypot(bu - u, bv - v) for u, v, _, _ in d_m2), default=999.0)
                dp2 = min((math.hypot(bu - u, bv - v) for u, v, _, _ in d_p2), default=999.0)
                max_step = 46.0 * scale_x
                n_corrob = int(dm1 <= max_step) + int(dp1 <= max_step) + int(dm2 <= 1.8 * max_step) + int(dp2 <= 1.8 * max_step)
                ix, iy = int(bu), int(bv)
                rm = max(5, int(round(9 * scale_x)))
                mot = 0.0
                if rm <= ix < W - rm and rm <= iy < H - rm:
                    g_c = cv2.cvtColor(f_0[iy - rm : iy + rm, ix - rm : ix + rm], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    g_p = cv2.cvtColor(f_m1[iy - rm : iy + rm, ix - rm : ix + rm], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    g_n = cv2.cvtColor(f_p1[iy - rm : iy + rm, ix - rm : ix + rm], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    mot = max(float(np.percentile(np.abs(g_c - g_p), 90)), float(np.percentile(np.abs(g_c - g_n), 90)))
                disp_vals = [d for d in (dm1, dp1) if d <= max_step]
                is_moving = (mot >= 8.0) or ((max(disp_vals) if disp_vals else 0.0) >= 2.2 * scale_x)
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
            if verified_ball is not None:
                for (bu, bv, _, _) in d_0:
                    if math.hypot(bu - verified_ball[0], bv - verified_ball[1]) >= 65.0 * scale_x:
                        hard_neg_cands.append((bu, bv))

            # Record clean 2D player positions on wide frames (>=14 players!) for Off-Screen Transformer training!
            if H_i2p is not None and len(role_boxes) >= 14:
                pts_2d = []
                for bx, cl in role_boxes:
                    if cl == 2:  # skip referee
                        continue
                    u_f, v_f = 0.5 * (bx[0] + bx[2]), bx[3]
                    pm = H_i2p @ np.array([u_f, v_f, 1.0], dtype=np.float64)
                    if abs(pm[2]) > 1e-6:
                        xm, ym = float(pm[0] / pm[2]), float(pm[1] / pm[2])
                        if 0.0 <= xm <= PITCH_LENGTH and 0.0 <= ym <= PITCH_WIDTH:
                            pts_2d.append([round(xm, 2), round(ym, 2), 1 if cl == 1 else 0])
                if len(pts_2d) >= 14:
                    ball_2d = None
                    if verified_ball is not None:
                        pm_b = H_i2p @ np.array([verified_ball[0], verified_ball[1], 1.0], dtype=np.float64)
                        if abs(pm_b[2]) > 1e-6:
                            ball_2d = [round(float(pm_b[0] / pm_b[2]), 2), round(float(pm_b[1] / pm_b[2]), 2)]
                    offscreen_records.append({"t": round(f_mid / fps, 2), "pts": pts_2d, "ball": ball_2d})
                    m_stats["offscreen_frames"] += 1

            # Build 3-frame motion-comet stack
            stack_3f = make_3frame_motion_stack(f_m1, f_0, f_p1)

            def _emit_rgb(x0: int, y0: int, c_sz: int, tag: str) -> None:
                nonlocal p_seq
                crop = f_0[y0 : y0 + c_sz, x0 : x0 + c_sz]
                if crop.shape[0] != c_sz or crop.shape[1] != c_sz:
                    return
                stem = f"ov_{m_hash}_f{f_mid:06d}_p{p_seq:04d}_{tag}"
                ip = det_root / "images" / split / f"{stem}.jpg"
                lp = det_root / "labels" / split / f"{stem}.txt"
                npl, nbl = _write_rgb_patch(crop, x0, y0, c_sz, role_boxes, verified_ball, ip, lp, out_patch_size)
                if npl == 0 and nbl == 0 and "neg" not in tag:
                    ip.unlink(missing_ok=True)
                    lp.unlink(missing_ok=True)
                    return
                p_seq += 1
                m_stats["det_patches"] += 1
                if len(qa_det_samples) < 12 and split == "train" and rng.random() < 0.03:
                    qa_det_samples.append((ip, lp, f"{vpath.stem[:10]}|{tag}"))

            def _emit_3f(x0: int, y0: int, c_sz: int, tag: str, include_ball: bool = True) -> None:
                nonlocal p_seq
                crop = stack_3f[y0 : y0 + c_sz, x0 : x0 + c_sz]
                if crop.shape[0] != c_sz or crop.shape[1] != c_sz:
                    return
                stem = f"ov_{m_hash}_f{f_mid:06d}_b{p_seq:04d}_{tag}"
                ip = b3f_root / "images" / split / f"{stem}.jpg"
                lp = b3f_root / "labels" / split / f"{stem}.txt"
                _write_3frame_ball_patch(crop, x0, y0, c_sz, (verified_ball if include_ball else None), ip, lp, out_patch_size)
                p_seq += 1
                m_stats["b3f_patches"] += 1
                if len(qa_3f_samples) < 12 and split == "train" and rng.random() < 0.04:
                    qa_3f_samples.append((ip, lp, f"{vpath.stem[:10]}|{tag}"))

            # 1) Ball-centric patches (both RGB + 3-Frame!)
            if verified_ball is not None:
                m_stats["balls_verified"] += 1
                bu, bv, _ = verified_ball
                for cs, tg in ((min(640, W, H), "b640"), (min(384 if bv < 0.48 * H else 448, W, H), "bzm")):
                    x0 = max(0, min(W - cs, int(bu) - rng.randint(int(0.20 * cs), int(0.80 * cs))))
                    y0 = max(0, min(H - cs, int(bv) - rng.randint(int(0.20 * cs), int(0.80 * cs))))
                    _emit_rgb(x0, y0, cs, tg)
                    _emit_3f(x0, y0, cs, f"3f_{tg}", include_ball=True)

            # 2) Multi-scale pitch crops (especially far-side top band!)
            for px0, py0, pcs in (
                (rng.randint(0, max(1, int(0.35 * W))), int(0.10 * H), min(520, W, H)),
                (rng.randint(int(0.35 * W), max(int(0.35 * W) + 1, int(0.65 * W))), int(0.10 * H), min(520, W, H)),
                (rng.randint(0, max(1, int(0.45 * W))), int(0.40 * H), min(640, W, H)),
            ):
                px0, py0 = max(0, min(W - pcs, px0)), max(0, min(H - pcs, py0))
                if verified_ball is None and any(bcf >= 0.20 and px0 <= bu <= px0 + pcs and py0 <= bv <= py0 + pcs for bu, bv, bcf, _ in d_0):
                    continue
                _emit_rgb(px0, py0, pcs, "pitch")

            # 3) EXPLICIT PENALTY-SPOT & CENTER-SPOT HARD NEGATIVES (kills penalty-spot false positives forever!)
            for su, sv in spot_pxs:
                if verified_ball is not None and math.hypot(su - verified_ball[0], sv - verified_ball[1]) < 95.0:
                    continue
                if any(bcf >= 0.25 and math.hypot(su - bu, sv - bv) < 40.0 for bu, bv, bcf, _ in d_0) and verified_ball is None:
                    continue
                cs_s = min(480, W, H)
                sx0 = max(0, min(W - cs_s, int(su) - cs_s // 2 + rng.randint(-60, 60)))
                sy0 = max(0, min(H - cs_s, int(sv) - cs_s // 2 + rng.randint(-60, 60)))
                if verified_ball is not None and (sx0 - 15 <= verified_ball[0] <= sx0 + cs_s + 15) and (sy0 - 15 <= verified_ball[1] <= sy0 + cs_s + 15):
                    continue
                _emit_3f(sx0, sy0, cs_s, "spot_hneg", include_ball=False)
                _emit_rgb(sx0, sy0, cs_s, "spot_hneg")
                m_stats["spot_hard_negs"] += 1

            # 4) Cleat / Cone Hard Negatives
            for hu, hv in hard_neg_cands[:1]:
                cs_h = min(480, W, H)
                hx0 = max(0, min(W - cs_h, int(hu) - cs_h // 2))
                hy0 = max(0, min(H - cs_h, int(hv) - cs_h // 2))
                if verified_ball is not None and (hx0 - 15 <= verified_ball[0] <= hx0 + cs_h + 15) and (hy0 - 15 <= verified_ball[1] <= hy0 + cs_h + 15):
                    continue
                _emit_3f(hx0, hy0, cs_h, "hneg3f", include_ball=False)

        cap.release()
        if offscreen_records:
            (seq_dir / f"{m_hash}.json").write_text(json.dumps(offscreen_records), encoding="utf-8")
        m_stats["elapsed_sec"] = round(time.monotonic() - t_m0, 1)
        ckpt_file.write_text(json.dumps(m_stats, indent=2), encoding="utf-8")
        per_match_stats.append(m_stats)
        print(f"   ✅ Done {vpath.name} in {m_stats['elapsed_sec']}s -> {m_stats}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    det_yaml = det_root / "dataset.yaml"
    det_yaml.write_text(
        f"path: {det_root}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n  1: goalkeeper\n  2: referee\n  3: ball\n",
        encoding="utf-8",
    )
    b3f_yaml = b3f_root / "dataset.yaml"
    b3f_yaml.write_text(
        f"path: {b3f_root}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n",
        encoding="utf-8",
    )

    qa_det_path = out_root / "qa_overnight_rtdetr.jpg"
    qa_3f_path = out_root / "qa_overnight_3frame_v2.jpg"
    _draw_qa_grid(qa_det_samples, qa_det_path, "Overnight RT-DETR Dataset (Human Crowds + Dual-Teacher 9 Matches)", is_ball_only=False)
    _draw_qa_grid(qa_3f_samples, qa_3f_path, "Overnight ProBall 3-Frame v2 (+ Penalty/Center Spot Hard Negatives)", is_ball_only=True)

    # Count final images cleanly
    det_tr = len(list((det_root / "images" / "train").glob("*.jpg")))
    det_va = len(list((det_root / "images" / "val").glob("*.jpg")))
    b3f_tr = len(list((b3f_root / "images" / "train").glob("*.jpg")))
    b3f_va = len(list((b3f_root / "images" / "val").glob("*.jpg")))

    return {
        "det_yaml": str(det_yaml),
        "b3f_yaml": str(b3f_yaml),
        "seq_dir": str(seq_dir),
        "qa_det": str(qa_det_path),
        "qa_3f": str(qa_3f_path),
        "held_out_val_match": str(held_out_match) if held_out_match else None,
        "pitch_kp_pt": str(hf["pitch_kp_pt"]),
        "det_train_imgs": det_tr,
        "det_val_imgs": det_va,
        "b3f_train_imgs": b3f_tr,
        "b3f_val_imgs": b3f_va,
        "hf_human_stats": hf_stats,
        "elapsed_min": round((time.monotonic() - t_all) / 60.0, 1),
        "per_match": per_match_stats,
    }
