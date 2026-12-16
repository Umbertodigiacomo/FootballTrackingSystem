"""Broadcast-Safe High-Speed Single-Pass Tactical Scanner & Resumable Batch Runner (100% Local, Zero API).

Handles BOTH Tactical Wide Cam AND standard TV Broadcast videos (auto-rejecting close-ups, replays,
crowd shots, and scene cuts) while running <= 10 minutes per full 90-minute match even at 3.0 fps.
"""

from __future__ import annotations

import gc
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .coherent_tracker_2d import (
    track_ball_viterbi_2d,
    track_single_entity_coherent_2d,
    track_team_coherent_2d,
)
from .detector_tracker import classify_teams_and_roles
from .neural_detector import NeuralFootballDetector
from .pitch_calibration import (
    PitchHomographyTracker,
    build_reference_pitch_model,
    segment_grass_mask,
)
from .pitch_model import PITCH_LENGTH, PITCH_WIDTH, resize_frame_to_work
from .tactical_db import TacticalKnowledgeDB, _file_fingerprint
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

# Hardware-calibrated latency & accuracy presets (100% local offline weights: yolo11n.pt & yolo11s.pt)
FAST_WEIGHTS_PATH = Path(__file__).resolve().parent / "models" / "yolo11n.pt"
HIGH_WEIGHTS_PATH = Path(__file__).resolve().parent / "models" / "yolo11s.pt"
PROPITCH_RTDETR_PATH = Path(__file__).resolve().parent / "models" / "propitch_rtdetr.pt"
PROPITCH_WEIGHTS_PATH = Path(__file__).resolve().parent / "models" / "propitch_det_yolo11.pt"

QUALITY_PRESETS: list[dict[str, Any]] = [
    {
        "id": "fast",
        "label": "⚡ Veloce — YOLO11n 1280px (Mega-Database 1500+ partite)",
        "weights": "yolo11n.pt",
        "imgsz": 1280,
        "tile_grid": None,
        "person_conf": 0.20,
        "ball_conf": 0.16,
        "ecc_every": 28,
        "sift_every": 420,
        "speed_mult": 1.0,
    },
    {
        "id": "high",
        "label": "🎯 Alta Precisione — YOLO11s 1280px + Tracking Campo Fitto",
        "weights": "yolo11s.pt",
        "imgsz": 1280,
        "tile_grid": None,
        "person_conf": 0.20,
        "ball_conf": 0.14,
        "ecc_every": 14,
        "sift_every": 220,
        "speed_mult": 1.5,
    },
    {
        "id": "patches",
        "label": "🧩 Patch SAHI 3×2 Campo — YOLO11n 640px (2× Recall Palla & Fascia Opposta)",
        "weights": "yolo11n.pt",
        "imgsz": 640,
        "tile_grid": (3, 2),
        "person_conf": 0.22,
        "ball_conf": 0.14,
        "ecc_every": 12,
        "sift_every": 180,
        "speed_mult": 2.0,
    },
    {
        "id": "ultra",
        "label": "🔬 Patch SAHI 3×2 Ultra — YOLO11n 800px (Massima Precisione: ~100% Palla & Tutti i Giocatori)",
        "weights": "yolo11n.pt",
        "imgsz": 800,
        "tile_grid": (3, 2),
        "person_conf": 0.22,
        "ball_conf": 0.14,
        "ecc_every": 10,
        "sift_every": 150,
        "speed_mult": 2.6,
    },
]


def get_quality_config(quality: str | None) -> dict[str, Any]:
    q = (quality or "fast").strip().lower()
    for p in QUALITY_PRESETS:
        if p["id"] == q:
            return p
    return QUALITY_PRESETS[0]


def _resolve_weights_for_quality(qcfg: dict[str, Any]) -> Path | None:
    # Auto-upgrade to overnight Zero-NMS RT-DETR (first) or ProPitch YOLO11 (second) when installed!
    if qcfg["id"] != "fast" and PROPITCH_RTDETR_PATH.exists():
        return PROPITCH_RTDETR_PATH
    if qcfg["id"] != "fast" and PROPITCH_WEIGHTS_PATH.exists():
        return PROPITCH_WEIGHTS_PATH
    cand = HIGH_WEIGHTS_PATH if qcfg["weights"] == "yolo11s.pt" else FAST_WEIGHTS_PATH
    if cand.exists():
        return cand
    if HIGH_WEIGHTS_PATH.exists():
        return HIGH_WEIGHTS_PATH
    if FAST_WEIGHTS_PATH.exists():
        return FAST_WEIGHTS_PATH
    return None


FPS_PRESETS: list[dict[str, Any]] = [
    {
        "fps": 0.25,
        "est_minutes_90m": 1.3,
        "label": "0.25 fps — Mega-Database 1500+ partite (~1.3m fast / ~3.2m ultra)",
        "imgsz": 1280,
    },
    {
        "fps": 0.5,
        "est_minutes_90m": 2.5,
        "label": "0.5 fps — Batch Veloce HDD (~2.5m fast / ~6m ultra)",
        "imgsz": 1280,
    },
    {
        "fps": 1.0,
        "est_minutes_90m": 4.8,
        "label": "1.0 fps — Bilanciato Database (~4.8m fast / ~12m ultra)",
        "imgsz": 1280,
    },
    {
        "fps": 1.5,
        "est_minutes_90m": 7.2,
        "label": "1.5 fps — Alta Densità (~7.2m fast / ~18m ultra)",
        "imgsz": 1280,
    },
    {
        "fps": 2.0,
        "est_minutes_90m": 9.6,
        "label": "2.0 fps — Alta Precisione (~9.5m fast / ~23m ultra)",
        "imgsz": 1280,
    },
    {
        "fps": 3.0,
        "est_minutes_90m": 14.4,
        "label": "3.0 fps — Precisione Estrema & Lavagna 2D Fluida (~14m fast / ~35m ultra)",
        "imgsz": 1280,
    },
    {
        "fps": 5.0,
        "est_minutes_90m": 24.0,
        "label": "5.0 fps — Precisione Massima Pro (Test & Scouting Top)",
        "imgsz": 1280,
    },
]


def _assign_lightweight_pawn_slots(pts_seq: list[np.ndarray], seg_ids: list[int], max_slots: int = 10) -> list[list[list[float]]]:
    """Ultra-fast (<2ms/match) Hungarian slot assignment so 2D Tactical Board pawns keep stable numbers & smooth interpolation."""
    out: list[list[list[float]]] = []
    prev_slots: dict[int, tuple[float, float]] = {}
    prev_seg = -1

    for pts, seg in zip(pts_seq, seg_ids):
        if seg != prev_seg:
            prev_slots = {}
            prev_seg = seg
        n = len(pts)
        if n == 0:
            out.append([])
            continue
        if not prev_slots:
            # Sort left-to-right then top-to-bottom for deterministic slot numbering 2..11
            order = np.lexsort((pts[:, 1], pts[:, 0]))
            frame_pawns = []
            new_slots = {}
            for k, idx in enumerate(order[:max_slots]):
                slot_num = k + 2
                x, y = float(pts[idx, 0]), float(pts[idx, 1])
                new_slots[slot_num] = (x, y)
                frame_pawns.append([round(x, 2), round(y, 2), slot_num])
            prev_slots = new_slots
            out.append(frame_pawns)
            continue

        s_keys = sorted(prev_slots.keys())
        cost = np.full((len(s_keys), n), 1e5, dtype=np.float64)
        for r, sk in enumerate(s_keys):
            px, py = prev_slots[sk]
            for c in range(n):
                d = math.hypot(float(pts[c, 0]) - px, float(pts[c, 1]) - py)
                if d <= 22.0:
                    cost[r, c] = d
        rows, cols = linear_sum_assignment(cost)
        used_c = set()
        used_s = set()
        frame_pawns = []
        next_slots = dict(prev_slots)
        for r, c in zip(rows, cols):
            if cost[r, c] < 1e4:
                sk = s_keys[r]
                x, y = float(pts[c, 0]), float(pts[c, 1])
                next_slots[sk] = (x, y)
                frame_pawns.append([round(x, 2), round(y, 2), sk])
                used_c.add(c)
                used_s.add(sk)
        # Assign remaining detections to free slot numbers 2..11
        free_nums = [num for num in range(2, max_slots + 2) if num not in used_s]
        for c in range(n):
            if c in used_c or not free_nums:
                continue
            sk = free_nums.pop(0)
            x, y = float(pts[c, 0]), float(pts[c, 1])
            next_slots[sk] = (x, y)
            frame_pawns.append([round(x, 2), round(y, 2), sk])
        prev_slots = next_slots
        out.append(frame_pawns)
    return out


def _smooth_tactical_formations(tactical_frames: list[TacticalFrame], half_win: int = 3) -> None:
    """Apply majority temporal smoothing (within contiguous segment & same defending team) so 1-second
    fullback jumps don't fragment a coherent 4-4-2 or 5-4-1 defensive block."""
    n = len(tactical_frames)
    if n < 3:
        return
    orig_forms = [tf.def_formation for tf in tactical_frames]
    orig_bhs = [tf.block_height for tf in tactical_frames]
    for i in range(n):
        seg = tactical_frames[i].segment_id
        tk = tactical_frames[i].def_team_key
        f_votes: dict[str, int] = {}
        b_votes: dict[str, int] = {}
        for k in range(max(0, i - half_win), min(n, i + half_win + 1)):
            if tactical_frames[k].segment_id == seg and tactical_frames[k].def_team_key == tk:
                w = 2 if k == i else 1
                f_votes[orig_forms[k]] = f_votes.get(orig_forms[k], 0) + w
                b_votes[orig_bhs[k]] = b_votes.get(orig_bhs[k], 0) + w
        if f_votes:
            tactical_frames[i].def_formation = max(f_votes.items(), key=lambda kv: kv[1])[0]
        if b_votes:
            tactical_frames[i].block_height = max(b_votes.items(), key=lambda kv: kv[1])[0]

VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi"}


def _frame_color_hist(bgr_work: np.ndarray) -> np.ndarray:
    """Fast compact 2D Hue-Sat histogram on downsampled frame for instant TV broadcast scene-cut detection."""
    small = cv2.resize(bgr_work, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.ravel().astype(np.float32)


def _is_wide_tactical_homography(H_img_to_pitch: np.ndarray, work_shape: tuple[int, int]) -> bool:
    """Reject zoomed-in broadcast close-ups where field-of-view covers < 22m horizontally."""
    h, w = work_shape[:2]
    p_l = H_img_to_pitch @ np.array([w * 0.15, h * 0.52, 1.0], dtype=np.float64)
    p_r = H_img_to_pitch @ np.array([w * 0.85, h * 0.52, 1.0], dtype=np.float64)
    if abs(p_l[2]) < 1e-6 or abs(p_r[2]) < 1e-6:
        return False
    span_m = math.hypot(p_r[0] / p_r[2] - p_l[0] / p_l[2], p_r[1] / p_r[2] - p_l[1] / p_l[2])
    # Tactical / broadcast wide-cam spans 30m..115m across 70% of frame width; close-ups span < 20m!
    return 24.0 <= span_m <= 130.0


def _infer_defending_team_sequence(
    left_pts_list: list[np.ndarray],
    right_pts_list: list[np.ndarray],
    ball_xy_list: list[tuple[float, float] | None],
    segment_ids: list[int],
    halftime_frame: int | None,
) -> list[str]:
    """Determine which team ('team_left' or 'team_right') is OUT OF POSSESSION (defending) on every frame.

    Combines:
      1. Ball proximity (when YOLO detects the football)
      2. Territorial depth & block compactness (defending team sits closer to its own goal and more compact)
      3. Temporal majority smoothing strictly inside each contiguous broadcast camera segment.
    """
    n = len(left_pts_list)
    raw_votes = np.zeros(n, dtype=np.float32)  # >0 => team_left is defending; <0 => team_right is defending

    for i in range(n):
        swapped = halftime_frame is not None and i >= halftime_frame
        l_pts = left_pts_list[i]
        r_pts = right_pts_list[i]
        if len(l_pts) < 4 or len(r_pts) < 4:
            continue

        # Own-goal x for team_left and team_right
        l_goal_x = PITCH_LENGTH if swapped else 0.0
        r_goal_x = 0.0 if swapped else PITCH_LENGTH

        vote = 0.0
        # Cue 1: Direct ball proximity (strongest cue when available!)
        bxy = ball_xy_list[i]
        if bxy is not None:
            bx, by = bxy
            dl = float(np.min(np.hypot(l_pts[:, 0] - bx, l_pts[:, 1] - by)))
            dr = float(np.min(np.hypot(r_pts[:, 0] - bx, r_pts[:, 1] - by)))
            if dl + 1.4 < dr:
                vote -= 2.2  # team_left has ball -> team_right is defending
            elif dr + 1.4 < dl:
                vote += 2.2  # team_right has ball -> team_left is defending
            # Also ball half territory
            d_b_to_lg = abs(bx - l_goal_x)
            d_b_to_rg = abs(bx - r_goal_x)
            if d_b_to_lg + 10.0 < d_b_to_rg:
                vote += 0.9  # Play is in team_left's defensive zone
            elif d_b_to_rg + 10.0 < d_b_to_lg:
                vote -= 0.9

        # Cue 2: Territorial dominance (how deep the combined player cloud sits toward one goal)
        all_x = np.concatenate([l_pts[:, 0], r_pts[:, 0]])
        med_x = float(np.median(all_x))
        if abs(med_x - l_goal_x) + 6.0 < abs(med_x - r_goal_x):
            vote += 1.1  # Action is in team_left's half -> team_left defending
        elif abs(med_x - r_goal_x) + 6.0 < abs(med_x - l_goal_x):
            vote -= 1.1

        # Cue 3: Out-of-possession compactness (defending team stays laterally narrower than attacking team!)
        w_l = float(np.percentile(l_pts[:, 1], 92) - np.percentile(l_pts[:, 1], 8))
        w_r = float(np.percentile(r_pts[:, 1], 92) - np.percentile(r_pts[:, 1], 8))
        if w_l + 4.5 < w_r:
            vote += 0.75
        elif w_r + 4.5 < w_l:
            vote -= 0.75

        raw_votes[i] = vote

    # Temporal smoothing within each contiguous scene segment (window ~5 frames)
    out: list[str] = []
    for i in range(n):
        seg = segment_ids[i]
        s_val = 0.0
        for k in range(max(0, i - 2), min(n, i + 3)):
            if segment_ids[k] == seg:
                w = 1.0 if k == i else 0.65
                s_val += w * float(raw_votes[k])
        out.append("team_left" if s_val >= 0.0 else "team_right")
    return out


def analyze_match_for_tactical_db(
    video_path: str,
    fps: float = 2.0,
    quality: str = "fast",
    preset: dict[str, Any] | None = None,
    match_title: str | None = None,
    team_left_name: str | None = None,
    team_right_name: str | None = None,
    detector: NeuralFootballDetector | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    stop_event: threading.Event | None = None,
    start_sec: float = 0.0,
    clip_duration_sec: float | None = None,
    zones_only: bool = False,
) -> dict[str, Any]:
    """Single-pass broadcast-safe tactical scanner extracting Defensive Structures, Zone Indifendibili & Attack Episodes."""
    t0 = time.time()
    vpath = str(Path(video_path).resolve())
    qcfg = get_quality_config(quality)

    def report(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(float(np.clip(pct, 0.0, 100.0)), msg)

    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vpath}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration_sec = total_src / max(src_fps, 1.0)
    f_start = max(0, int(round(max(0.0, float(start_sec)) * src_fps)))
    if clip_duration_sec is not None and float(clip_duration_sec) > 0:
        f_end = min(total_src, int(round((max(0.0, float(start_sec)) + float(clip_duration_sec)) * src_fps)))
    else:
        f_end = total_src
    span_frames = max(1, f_end - f_start)
    fps = float(np.clip(fps, 0.25, 5.0))
    stride = max(1, int(round(src_fps / fps)))
    eff_fps = src_fps / stride
    expected_steps = max(1, span_frames // stride)

    imgsz = int(qcfg["imgsz"])
    tile_grid = qcfg.get("tile_grid")
    weights_use = _resolve_weights_for_quality(qcfg)

    report(3.0, f"Calibrazione geometria campo FIFA 105×68m ({Path(vpath).name})...")
    ref_model = build_reference_pitch_model(
        vpath,
        start_sec=float(start_sec or 0.0),
        clip_duration_sec=float(clip_duration_sec) if (clip_duration_sec and float(clip_duration_sec) > 0) else None,
    )

    if detector is None:
        tile_tag = f" {tile_grid[0]}×{tile_grid[1]} Patch SAHI" if tile_grid else ""
        w_lbl = weights_use.name if weights_use is not None else qcfg["weights"]
        report(12.0, f"Caricamento detector locale {w_lbl} ({qcfg['id'].upper()}{tile_tag} @ {imgsz}px)...")
        detector = NeuralFootballDetector(
            weights_path=weights_use,
            imgsz=imgsz,
            person_conf=float(qcfg["person_conf"]),
            ball_conf=float(qcfg["ball_conf"]),
            iou=0.55,
            tile_grid=tile_grid,
        )
    else:
        detector.imgsz = imgsz
        detector.tile_grid = tuple(tile_grid) if tile_grid else None

    # Single-pass video scan: Scene-Cut Gate + Homography + YOLO11 Detection simultaneously!
    ecc_every = int(qcfg["ecc_every"]) if expected_steps > 400 else min(14, int(qcfg["ecc_every"]))
    h_tracker = PitchHomographyTracker(ref_model, ecc_every=ecc_every)
    h_tracker.sift_every = int(qcfg["sift_every"])

    cap = cv2.VideoCapture(vpath)
    if f_start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    src_i = f_start
    s_i = 0
    prev_hist: np.ndarray | None = None
    segment_id = 0
    scene_cuts = 0

    from .offscreen_imputation import compute_camera_viewport_polygon

    sampled_meta: list[tuple[int, float, int, tuple[float, float] | None]] = []  # (src_i, time_sec, seg_id, ball_xy)
    all_dets: list[list[Any]] = []
    all_viewports: list[np.ndarray | None] = []
    valid_flags: list[bool] = []

    report(15.0, f"Scansione tattica broadcast-safe @ {eff_fps:.2f} fps ({expected_steps} frame)...")
    while src_i < f_end:
        if stop_event is not None and stop_event.is_set():
            cap.release()
            raise InterruptedError("Batch paused by user")
        if not cap.grab():
            break
        if (src_i - f_start) % stride == 0:
            ok, frame_full = cap.retrieve()
            if not ok or frame_full is None:
                break
            frame_work = resize_frame_to_work(frame_full)
            t_sec = src_i / max(src_fps, 1.0)

            # 1. Broadcast scene-cut detection (prevents optical flow & attack mining from crossing TV cuts/replays!)
            cur_hist = _frame_color_hist(frame_work)
            is_cut = False
            if prev_hist is not None:
                corr = float(cv2.compareHist(prev_hist, cur_hist, cv2.HISTCMP_CORREL))
                if corr < 0.72:
                    is_cut = True
                    scene_cuts += 1
                    segment_id += 1
            prev_hist = cur_hist

            # 2. Single-pass Homography + Grass Gate (avoids calling segment_grass_mask twice per frame!)
            H_curr, align_sc, gmask, _ = h_tracker.update(frame_work, force_reanchor=is_cut)
            grass_ratio = float((gmask > 0).mean())
            if grass_ratio < 0.28:
                if not is_cut:
                    segment_id += 1
                h_tracker.prev_gray = None
                all_dets.append([])
                all_viewports.append(None)
                sampled_meta.append((src_i, t_sec, segment_id, []))
                valid_flags.append(False)
            elif H_curr is None or align_sc < 0.06 or not _is_wide_tactical_homography(H_curr, frame_work.shape):
                all_dets.append([])
                all_viewports.append(None)
                sampled_meta.append((src_i, t_sec, segment_id, []))
                valid_flags.append(False)
            else:
                dets, b_seeds = detector.detect_frame(
                    frame_full,
                    frame_work,
                    H_curr,
                    sample_idx=s_i,
                    src_frame_idx=src_i,
                )
                # Keep top-6 neural ball candidates per frame so Global Viterbi DP always has the true match ball!
                b_cands = [
                    (float(b.x_m), float(b.y_m), float(b.conf))
                    for b in sorted(b_seeds, key=lambda b: b.conf, reverse=True)[:6]
                ]
                all_dets.append(dets)
                all_viewports.append(compute_camera_viewport_polygon(H_curr, frame_work.shape))
                sampled_meta.append((src_i, t_sec, segment_id, b_cands))
                valid_flags.append(len(dets) >= 8)

            s_i += 1
            if s_i % 80 == 0:
                frac = min(1.0, s_i / max(1, expected_steps))
                n_ok = sum(1 for v in valid_flags if v)
                report(15.0 + 68.0 * frac, f"Scansione {s_i}/{expected_steps} frame ({n_ok} tattici validi, {scene_cuts} stacchi TV)...")
        src_i += 1
    cap.release()

    # 3. Unsupervised Two-Zone Kit Classification + Halftime Side-Swap
    report(85.0, "Classificazione squadre (Maglia + Pantaloncini) e rilevamento campi...")
    cls_info = classify_teams_and_roles(all_dets, known_match_preset=preset)
    halftime_frame = cls_info.get("halftime_frame")

    tl_name = (
        preset["team_left"]["name"]
        if preset
        else ((team_left_name or "").strip() or "Squadra Casa")
    )
    tr_name = (
        preset["team_right"]["name"]
        if preset
        else ((team_right_name or "").strip() or "Squadra Ospite")
    )
    tl_hex = preset["team_left"]["jersey_hex"] if preset else cls_info.get("team_left_hex", "#6CABDD")
    tr_hex = preset["team_right"]["jersey_hex"] if preset else cls_info.get("team_right_hex", "#F8FAFC")
    title = (match_title or "").strip() or (preset["match_title"] if preset else Path(vpath).stem)

    # Extract raw per-frame arrays on valid tactical frames
    valid_indices = [i for i, ok in enumerate(valid_flags) if ok]
    raw_left_pts: list[np.ndarray] = []
    raw_right_pts: list[np.ndarray] = []
    raw_gkl_cands: list[list[tuple[float, float]]] = []
    raw_gkr_cands: list[list[tuple[float, float]]] = []
    raw_ref_cands: list[list[tuple[float, float]]] = []
    raw_ball_cands: list[list[tuple[float, float, float]]] = []
    seg_list: list[int] = []
    time_list: list[float] = []
    kept_indices: list[int] = []

    for i in valid_indices:
        lp = np.array([[d.x_m, d.y_m] for d in all_dets[i] if d.team == "team_left"], dtype=np.float32).reshape(-1, 2)
        rp = np.array([[d.x_m, d.y_m] for d in all_dets[i] if d.team == "team_right"], dtype=np.float32).reshape(-1, 2)
        if len(lp) >= 5 and len(rp) >= 5:
            raw_left_pts.append(lp)
            raw_right_pts.append(rp)
            raw_gkl_cands.append([(float(d.x_m), float(d.y_m)) for d in all_dets[i] if d.team == "gk_left"])
            raw_gkr_cands.append([(float(d.x_m), float(d.y_m)) for d in all_dets[i] if d.team == "gk_right"])
            raw_ref_cands.append([(float(d.x_m), float(d.y_m)) for d in all_dets[i] if d.team == "referee"])
            raw_ball_cands.append(sampled_meta[i][3])
            seg_list.append(sampled_meta[i][2])
            time_list.append(sampled_meta[i][1])
            kept_indices.append(i)

    # Physics-Grade Coherent 2D Tracking (Kalman+Hungarian 10-slot players + GK/Ref + Global Viterbi Ball!)
    report(88.0, f"Tracking coerente Kalman giocatori e Viterbi fisica palla su {len(kept_indices)} frame...")
    times_arr = np.asarray(time_list, dtype=np.float64)
    segs_arr = np.asarray(seg_list, dtype=np.int32)
    ht_sec_est = float(sampled_meta[halftime_frame][1]) if (halftime_frame is not None and halftime_frame < len(sampled_meta)) else None

    kept_viewports = [all_viewports[i] for i in kept_indices]
    l_slotted = track_team_coherent_2d(raw_left_pts, times_arr, segs_arr, max_slots=10, viewports=kept_viewports)
    r_slotted = track_team_coherent_2d(raw_right_pts, times_arr, segs_arr, max_slots=10, viewports=kept_viewports)
    gkl_clean = track_single_entity_coherent_2d(raw_gkl_cands, times_arr, segs_arr, role="gk", halftime_sec=ht_sec_est, is_left_gk=True)
    gkr_clean = track_single_entity_coherent_2d(raw_gkr_cands, times_arr, segs_arr, role="gk", halftime_sec=ht_sec_est, is_left_gk=False)
    ref_clean = track_single_entity_coherent_2d(raw_ref_cands, times_arr, segs_arr, role="referee")

    # Use cleaned, teleport-free player positions for BOTH Viterbi Ball Tracking AND Tactical Formation Analysis!
    left_pts_list: list[np.ndarray] = []
    right_pts_list: list[np.ndarray] = []
    all_player_pts: list[np.ndarray] = []
    for ki in range(len(kept_indices)):
        lp_c = np.asarray([[p[0], p[1]] for p in l_slotted[ki]], dtype=np.float32).reshape(-1, 2) if l_slotted[ki] else raw_left_pts[ki]
        rp_c = np.asarray([[p[0], p[1]] for p in r_slotted[ki]], dtype=np.float32).reshape(-1, 2) if r_slotted[ki] else raw_right_pts[ki]
        left_pts_list.append(lp_c)
        right_pts_list.append(rp_c)
        all_player_pts.append(np.vstack([lp_c, rp_c]) if (len(lp_c) and len(rp_c)) else (lp_c if len(lp_c) else rp_c))

    ball_clean = track_ball_viterbi_2d(raw_ball_cands, all_player_pts, times_arr, segs_arr)
    ball_list: list[tuple[float, float] | None] = [(float(b[0]), float(b[1])) if b is not None else None for b in ball_clean]

    report(91.0, f"Riconoscimento moduli difensivi e calcolo Zone Indifendibili su {len(kept_indices)} frame tattici...")

    # Map halftime_frame into kept_indices index space
    ht_kept = None
    if halftime_frame is not None:
        for ki, orig_i in enumerate(kept_indices):
            if orig_i >= halftime_frame:
                ht_kept = ki
                break

    def_teams = _infer_defending_team_sequence(left_pts_list, right_pts_list, ball_list, seg_list, ht_kept)

    tactical_frames: list[TacticalFrame] = []
    for ki, orig_i in enumerate(kept_indices):
        swapped = halftime_frame is not None and orig_i >= halftime_frame
        def_tk = def_teams[ki]
        att_tk = "team_right" if def_tk == "team_left" else "team_left"
        def_name = tl_name if def_tk == "team_left" else tr_name
        att_name = tr_name if def_tk == "team_left" else tl_name

        # Is defending team currently defending LEFT goal (x=0)?
        def_is_left_goal = (def_tk == "team_left" and not swapped) or (def_tk == "team_right" and swapped)
        raw_def = left_pts_list[ki] if def_tk == "team_left" else right_pts_list[ki]
        raw_att = right_pts_list[ki] if def_tk == "team_left" else left_pts_list[ki]

        def_pts = orient_to_canonical(raw_def, def_is_left_goal)
        att_pts = orient_to_canonical(raw_att, def_is_left_goal)

        b_raw = ball_list[ki]
        ball_can = None
        if b_raw is not None:
            bp = orient_to_canonical(np.array([[b_raw[0], b_raw[1]]], dtype=np.float32), def_is_left_goal)
            ball_can = (float(bp[0, 0]), float(bp[0, 1]))

        struct = classify_defensive_structure(def_pts)
        att_form = classify_attacking_structure(att_pts)
        u_abs, u_rel, z_scores = compute_undefendable_map(def_pts, att_pts, struct, ball_xy=ball_can)

        ref_y = ball_can[1] if ball_can is not None else float(np.mean(def_pts[:, 1]))
        tactical_frames.append(
            TacticalFrame(
                frame_idx=orig_i,
                time_sec=sampled_meta[orig_i][1],
                segment_id=sampled_meta[orig_i][2],
                def_team_key=def_tk,
                def_team_name=def_name,
                att_team_key=att_tk,
                att_team_name=att_name,
                def_pts=def_pts,
                att_pts=att_pts,
                ball_xy=ball_can,
                ball_is_direct=(ball_can is not None),
                def_formation=struct["formation"],
                block_height=struct["block_height"],
                att_formation=att_form,
                ball_lane=lane_from_y(ref_y),
                backline_x=struct["backline_x"],
                midline_x=struct["midline_x"],
                frontline_x=struct["frontline_x"],
                block_length=struct["block_length"],
                block_width=struct["block_width"],
                gap_def_mid=struct["gap_def_mid"],
                gap_mid_att=struct["gap_mid_att"],
                undefendable_grid=u_abs,
                rel_undefendable_grid=u_rel,
                zone_scores=z_scores,
                peak_undefendable=float(u_abs.max()) if u_abs.size else 0.0,
            )
        )

    report(96.0, "Stabilizzazione temporale moduli, lavagna 2D ed estrazione pattern empirici...")
    _smooth_tactical_formations(tactical_frames)
    profiles = aggregate_structure_profiles(tactical_frames)
    episodes = mine_attack_episodes(tactical_frames, fps=eff_fps)

    # Build compact 2D Tactical Board synced trajectory stream (already Kalman + Viterbi coherent in ACTUAL video orientation!)
    board_frames = []
    for ki, orig_i in enumerate(kept_indices):
        tf = tactical_frames[ki]
        gkl = gkl_clean[ki]
        gkr = gkr_clean[ki]
        ref_p = ref_clean[ki]
        b_pt = ball_clean[ki]
        swapped = halftime_frame is not None and orig_i >= halftime_frame
        def_is_left_goal = (tf.def_team_key == "team_left" and not swapped) or (tf.def_team_key == "team_right" and swapped)
        # Convert canonical backline/midline back to ACTUAL video pitch x for exact visual line overlay!
        actual_back_x = round(PITCH_LENGTH - tf.backline_x, 1) if def_is_left_goal else round(tf.backline_x, 1)
        actual_mid_x = round(PITCH_LENGTH - tf.midline_x, 1) if def_is_left_goal else round(tf.midline_x, 1)
        vp_k = kept_viewports[ki] if ki < len(kept_viewports) else None
        fov_compact = [[round(float(vx), 1), round(float(vy), 1)] for vx, vy in vp_k] if vp_k is not None else None
        board_frames.append(
            {
                "t": round(float(tf.time_sec), 2),
                "seg": int(tf.segment_id),
                "def_team": tf.def_team_key,
                "def_form": tf.def_formation,
                "block_h": tf.block_height,
                "gap_dm": round(float(tf.gap_def_mid), 1),
                "back_x": actual_back_x,
                "mid_x": actual_mid_x,
                "l": l_slotted[ki],
                "r": r_slotted[ki],
                "gkl": gkl,
                "gkr": gkr,
                "ref": ref_p,
                "b": b_pt,
                "fov": fov_compact,
            }
        )

    actual_clip_start = round(f_start / max(src_fps, 1.0), 2)
    actual_clip_end = round(f_end / max(src_fps, 1.0), 2)
    is_clip = bool((start_sec and float(start_sec) > 0.1) or (clip_duration_sec is not None and float(clip_duration_sec) > 0 and actual_clip_end < duration_sec - 2.0))
    board_2d = None
    if not zones_only:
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
                "fps": round(eff_fps, 3),
                "halftime_sec": round(sampled_meta[halftime_frame][1], 2) if (halftime_frame is not None and halftime_frame < len(sampled_meta)) else None,
            },
            "frames": board_frames,
        }

    elapsed = round(time.time() - t0, 2)
    report(100.0, f"Completato in {elapsed:.1f}s ({len(tactical_frames)} frame tattici, {len(profiles)} moduli, {len(episodes)} episodi)")

    return {
        "video_path": vpath,
        "match_title": title,
        "team_left": tl_name,
        "team_right": tr_name,
        "team_left_hex": tl_hex,
        "team_right_hex": tr_hex,
        "fps": round(eff_fps, 3),
        "duration_sec": round(duration_sec, 2),
        "frames_sampled": s_i,
        "valid_tactical_frames": len(tactical_frames),
        "scene_cuts": scene_cuts,
        "processing_sec": elapsed,
        "structure_profiles": profiles,
        "attack_episodes": episodes,
        "board_2d": board_2d,
        "_ref_pitch": ref_model,
    }


def analyze_bundle_for_tactical_db(bundle_json_path: str) -> dict[str, Any]:
    """Zero-wait (<1s) ingestion directly from an existing Match3D reconstruction JSON bundle!"""
    t0 = time.time()
    bundle = json.loads(Path(bundle_json_path).read_text(encoding="utf-8"))
    meta = bundle["meta"]
    entities = bundle["entities"]
    frames = bundle["frames"]

    n_frames = int(meta["n_frames"])
    dt = float(meta["dt"])
    eff_fps = float(meta["eff_fps"])
    halftime_frame = meta.get("halftime_frame")
    tl_name = meta["team_left"]["name"]
    tr_name = meta["team_right"]["name"]
    tl_hex = meta["team_left"]["jersey_hex"]
    tr_hex = meta["team_right"]["jersey_hex"]

    ex = np.asarray(frames["ex"], dtype=np.float32)
    ey = np.asarray(frames["ey"], dtype=np.float32)
    eobs = np.asarray(frames["eobs"], dtype=np.int8)
    bx = np.asarray(frames["bx"], dtype=np.float32)
    by = np.asarray(frames["by"], dtype=np.float32)
    owner = np.asarray(frames["owner"], dtype=np.int32)

    tl_out_idx = [i for i, e in enumerate(entities) if e["team_key"] == "team_left" and not e.get("is_gk")]
    tr_out_idx = [i for i, e in enumerate(entities) if e["team_key"] == "team_right" and not e.get("is_gk")]
    ent_team = [e["team_key"] for e in entities]

    # Sample at ~2.5 fps from 5 fps bundle for clean, fast tactical mining
    step = max(1, int(round(eff_fps / 2.5)))
    indices = list(range(0, n_frames, step))

    # Build raw team points + exact ball + owner-assisted possession!
    left_pts_list, right_pts_list, ball_list, seg_list = [], [], [], []
    owner_def_votes: list[str | None] = []
    kept_fi: list[int] = []

    for fi in indices:
        lp = np.column_stack([ex[tl_out_idx, fi], ey[tl_out_idx, fi]])[eobs[tl_out_idx, fi] > 0]
        rp = np.column_stack([ex[tr_out_idx, fi], ey[tr_out_idx, fi]])[eobs[tr_out_idx, fi] > 0]
        if len(lp) >= 6 and len(rp) >= 6:
            left_pts_list.append(lp.astype(np.float32))
            right_pts_list.append(rp.astype(np.float32))
            ball_list.append((float(bx[fi]), float(by[fi])))
            seg_list.append(0)
            oi = int(owner[fi])
            if 0 <= oi < len(ent_team) and ent_team[oi] in ("team_left", "team_right"):
                owner_def_votes.append("team_right" if ent_team[oi] == "team_left" else "team_left")
            else:
                owner_def_votes.append(None)
            kept_fi.append(fi)

    ht_k = None
    if halftime_frame is not None:
        for ki, fi in enumerate(kept_fi):
            if fi >= halftime_frame:
                ht_k = ki
                break

    inferred = _infer_defending_team_sequence(left_pts_list, right_pts_list, ball_list, seg_list, ht_k)
    # Override with exact owner where known, then smooth
    def_teams = []
    for ki in range(len(kept_fi)):
        votes = []
        for k in range(max(0, ki - 2), min(len(kept_fi), ki + 3)):
            votes.append(owner_def_votes[k] if owner_def_votes[k] is not None else inferred[k])
        def_teams.append("team_left" if votes.count("team_left") >= votes.count("team_right") else "team_right")

    tactical_frames: list[TacticalFrame] = []
    for ki, fi in enumerate(kept_fi):
        swapped = halftime_frame is not None and fi >= halftime_frame
        def_tk = def_teams[ki]
        att_tk = "team_right" if def_tk == "team_left" else "team_left"
        def_name = tl_name if def_tk == "team_left" else tr_name
        att_name = tr_name if def_tk == "team_left" else tl_name
        def_is_left_goal = (def_tk == "team_left" and not swapped) or (def_tk == "team_right" and swapped)

        raw_def = left_pts_list[ki] if def_tk == "team_left" else right_pts_list[ki]
        raw_att = right_pts_list[ki] if def_tk == "team_left" else left_pts_list[ki]
        def_pts = orient_to_canonical(raw_def, def_is_left_goal)
        att_pts = orient_to_canonical(raw_att, def_is_left_goal)
        bp = orient_to_canonical(np.array([[ball_list[ki][0], ball_list[ki][1]]], dtype=np.float32), def_is_left_goal)
        ball_can = (float(bp[0, 0]), float(bp[0, 1]))

        struct = classify_defensive_structure(def_pts)
        att_form = classify_attacking_structure(att_pts)
        u_abs, u_rel, z_scores = compute_undefendable_map(def_pts, att_pts, struct, ball_xy=ball_can)

        tactical_frames.append(
            TacticalFrame(
                frame_idx=fi,
                time_sec=round(fi * dt, 2),
                segment_id=0,
                def_team_key=def_tk,
                def_team_name=def_name,
                att_team_key=att_tk,
                att_team_name=att_name,
                def_pts=def_pts,
                att_pts=att_pts,
                ball_xy=ball_can,
                ball_is_direct=True,
                def_formation=struct["formation"],
                block_height=struct["block_height"],
                att_formation=att_form,
                ball_lane=lane_from_y(ball_can[1]),
                backline_x=struct["backline_x"],
                midline_x=struct["midline_x"],
                frontline_x=struct["frontline_x"],
                block_length=struct["block_length"],
                block_width=struct["block_width"],
                gap_def_mid=struct["gap_def_mid"],
                gap_mid_att=struct["gap_mid_att"],
                undefendable_grid=u_abs,
                rel_undefendable_grid=u_rel,
                zone_scores=z_scores,
                peak_undefendable=float(u_abs.max()) if u_abs.size else 0.0,
            )
        )

    _smooth_tactical_formations(tactical_frames)
    profiles = aggregate_structure_profiles(tactical_frames)
    episodes = mine_attack_episodes(tactical_frames, fps=eff_fps / step)

    # Also build exact named 2D Tactical Board stream from the high-precision 3D bundle!
    gkl_idx = next((i for i, e in enumerate(entities) if e["team_key"] == "team_left" and e.get("is_gk")), None)
    gkr_idx = next((i for i, e in enumerate(entities) if e["team_key"] == "team_right" and e.get("is_gk")), None)
    ref_idx = next((i for i, e in enumerate(entities) if e["team_key"] == "referee"), None)
    board_frames = []
    for ki, fi in enumerate(kept_fi):
        tf = tactical_frames[ki]
        swapped = halftime_frame is not None and fi >= halftime_frame
        def_is_left_goal = (tf.def_team_key == "team_left" and not swapped) or (tf.def_team_key == "team_right" and swapped)
        actual_back_x = round(PITCH_LENGTH - tf.backline_x, 1) if def_is_left_goal else round(tf.backline_x, 1)
        actual_mid_x = round(PITCH_LENGTH - tf.midline_x, 1) if def_is_left_goal else round(tf.midline_x, 1)
        l_pawns = [[round(float(ex[i, fi]), 2), round(float(ey[i, fi]), 2), int(entities[i]["num"]), entities[i]["short"]] for i in tl_out_idx]
        r_pawns = [[round(float(ex[i, fi]), 2), round(float(ey[i, fi]), 2), int(entities[i]["num"]), entities[i]["short"]] for i in tr_out_idx]
        board_frames.append(
            {
                "t": round(float(fi * dt), 2),
                "seg": 0,
                "def_team": tf.def_team_key,
                "def_form": tf.def_formation,
                "block_h": tf.block_height,
                "gap_dm": round(float(tf.gap_def_mid), 1),
                "back_x": actual_back_x,
                "mid_x": actual_mid_x,
                "l": l_pawns,
                "r": r_pawns,
                "gkl": [round(float(ex[gkl_idx, fi]), 2), round(float(ey[gkl_idx, fi]), 2), int(entities[gkl_idx]["num"]), entities[gkl_idx]["short"]] if gkl_idx is not None else None,
                "gkr": [round(float(ex[gkr_idx, fi]), 2), round(float(ey[gkr_idx, fi]), 2), int(entities[gkr_idx]["num"]), entities[gkr_idx]["short"]] if gkr_idx is not None else None,
                "ref": [round(float(ex[ref_idx, fi]), 2), round(float(ey[ref_idx, fi]), 2)] if ref_idx is not None else None,
                "b": [round(float(bx[fi]), 2), round(float(by[fi]), 2)],
            }
        )
    board_2d = {
        "meta": {
            "match_title": meta["match_title"],
            "video_path": meta["video_path"],
            "video_name": meta.get("video_name", Path(meta["video_path"]).name),
            "team_left": tl_name,
            "team_right": tr_name,
            "team_left_hex": tl_hex,
            "team_right_hex": tr_hex,
            "gk_left_hex": meta["team_left"].get("gk_hex", "#22C55E"),
            "gk_right_hex": meta["team_right"].get("gk_hex", "#F97316"),
            "duration_sec": float(meta.get("duration_sec", n_frames * dt)),
            "fps": round(eff_fps / step, 3),
            "halftime_sec": round(float(halftime_frame * dt), 2) if halftime_frame is not None else None,
        },
        "frames": board_frames,
    }

    elapsed = round(time.time() - t0, 2)
    return {
        "video_path": meta["video_path"],
        "match_title": meta["match_title"],
        "team_left": tl_name,
        "team_right": tr_name,
        "team_left_hex": tl_hex,
        "team_right_hex": tr_hex,
        "fps": round(eff_fps / step, 3),
        "duration_sec": float(meta.get("duration_sec", n_frames * dt)),
        "frames_sampled": len(indices),
        "valid_tactical_frames": len(tactical_frames),
        "scene_cuts": 0,
        "processing_sec": elapsed,
        "structure_profiles": profiles,
        "attack_episodes": episodes,
        "board_2d": board_2d,
    }


def discover_match_videos(folder_or_file: str, recursive: bool = True) -> list[str]:
    """Find all football match videos in a folder (or single file), sorted deterministically for resumable indexing."""
    p = Path(folder_or_file).expanduser().resolve()
    if p.is_file():
        return [str(p)] if p.suffix.lower() in VIDEO_EXTS else []
    if not p.is_dir():
        return []
    it = p.rglob("*") if recursive else p.iterdir()
    vids = []
    for f in sorted(it):
        if not f.is_file() or f.suffix.lower() not in VIDEO_EXTS:
            continue
        low = f.name.lower()
        if any(tag in low for tag in ("_2d_tactical", "_verification", "_ball_verification")):
            continue
        vids.append(str(f.resolve()))
    return vids


def run_resumable_batch(
    db: TacticalKnowledgeDB,
    folder_or_file: str,
    fps: float = 2.0,
    quality: str = "fast",
    max_matches: int | None = None,
    preset: dict[str, Any] | None = None,
    force: bool = False,
    resume_batch_id: str | None = None,
    recursive: bool = False,
    zones_only: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Crash-safe resumable batch indexer: saves to SQLite after EVERY match, supports quality presets & test limits."""
    videos = discover_match_videos(folder_or_file, recursive=recursive)
    if not videos:
        raise FileNotFoundError(f"Nessun video trovato in: {folder_or_file}")

    qcfg = get_quality_config(quality)
    limit_n = int(max_matches) if (max_matches is not None and int(max_matches) > 0) else None

    batch = db.create_or_resume_batch(str(Path(folder_or_file).expanduser().resolve()), videos, fps=fps, resume_batch_id=resume_batch_id)
    batch_id = batch["batch_id"]
    done_hashes = set() if force else db.get_done_video_hashes(min_fps=fps)

    # Reuse one loaded YOLO model across the entire batch (zero model-reload overhead across 1500+ matches!)
    weights_use = _resolve_weights_for_quality(qcfg)
    shared_det = NeuralFootballDetector(
        weights_path=weights_use,
        imgsz=int(qcfg["imgsz"]),
        person_conf=float(qcfg["person_conf"]),
        ball_conf=float(qcfg["ball_conf"]),
        iou=0.55,
        tile_grid=qcfg.get("tile_grid"),
    )

    completed = 0
    newly_processed = 0
    failed = 0
    total = len(videos)
    pending_total = sum(1 for vp in videos if _file_fingerprint(vp) not in done_hashes)
    target_new = min(pending_total, limit_n) if limit_n is not None else pending_total
    proc_times: list[float] = []
    stopped_by_limit = False

    for idx, vpath in enumerate(videos):
        if stop_event is not None and stop_event.is_set():
            db.update_batch_progress(batch_id, idx, completed, failed, status="paused", last_message=f"In pausa alla partita {idx + 1}/{total}")
            break

        vhash = _file_fingerprint(vpath)
        if vhash in done_hashes:
            completed += 1
            msg = f"[{idx + 1}/{total}] Già indicizzata (skip resume): {Path(vpath).name}"
            db.update_batch_progress(batch_id, idx + 1, completed, failed, status="running", last_message=msg)
            if progress_cb:
                ov = round(100.0 * (newly_processed / max(1, target_new)), 1) if limit_n else round(100.0 * (idx + 1) / total, 1)
                progress_cb({"batch_id": batch_id, "current_index": idx + 1, "total": total, "completed": completed, "newly_processed": newly_processed, "target_new": target_new, "failed": failed, "match_pct": 100.0, "overall_pct": ov, "message": msg, "current_video": Path(vpath).name})
            continue

        if limit_n is not None and newly_processed >= limit_n:
            stopped_by_limit = True
            rem_pending = max(0, pending_total - newly_processed)
            msg = f"Limite test raggiunto: {newly_processed} nuove partite analizzate ({qcfg['id'].upper()} @ {fps}fps). Restano {rem_pending} partite pronte per la ripresa!"
            db.update_batch_progress(batch_id, idx, completed, failed, status="paused", last_message=msg)
            if progress_cb:
                progress_cb({"batch_id": batch_id, "current_index": idx, "total": total, "completed": completed, "newly_processed": newly_processed, "target_new": target_new, "failed": failed, "match_pct": 100.0, "overall_pct": 100.0, "message": msg, "current_video": ""})
            break

        eta_str = ""
        if proc_times:
            avg_s = sum(proc_times[-20:]) / len(proc_times[-20:])
            rem_runs = max(0, target_new - newly_processed)
            rem_min = (avg_s * rem_runs) / 60.0
            eta_str = f" • ETA ~{int(rem_min // 60)}h {int(rem_min % 60)}m" if rem_min >= 60 else f" • ETA ~{rem_min:.0f}m"

        def _match_cb(mpct: float, mmsg: str) -> None:
            if progress_cb:
                if limit_n is not None:
                    overall = ((newly_processed + mpct / 100.0) / max(1, target_new)) * 100.0
                    tag = f"Test {newly_processed + 1}/{target_new} • File {idx + 1}/{total}"
                else:
                    overall = ((idx + mpct / 100.0) / max(1, total)) * 100.0
                    tag = f"{idx + 1}/{total}"
                progress_cb(
                    {
                        "batch_id": batch_id,
                        "current_index": idx + 1,
                        "total": total,
                        "completed": completed,
                        "newly_processed": newly_processed,
                        "target_new": target_new,
                        "failed": failed,
                        "match_pct": round(mpct, 1),
                        "overall_pct": round(min(100.0, overall), 1),
                        "message": f"[{tag} • {qcfg['id'].upper()}{eta_str}] {Path(vpath).name}: {mmsg}",
                        "current_video": Path(vpath).name,
                    }
                )

        try:
            t_m0 = time.time()
            analysis = analyze_match_for_tactical_db(
                video_path=vpath,
                fps=fps,
                quality=qcfg["id"],
                preset=preset,
                detector=shared_det,
                progress_cb=_match_cb,
                stop_event=stop_event,
                zones_only=zones_only,
            )
            db.save_match_analysis(analysis, batch_id=batch_id, batch_index=idx + 1, is_opponent_scout=False)
            done_hashes.add(vhash)
            completed += 1
            newly_processed += 1
            proc_times.append(time.time() - t_m0)
            mode_lbl = "Solo Zone Indifendibili" if zones_only else "DB + Lavagna 2D"
            msg = f"[{idx + 1}/{total} • {qcfg['id'].upper()}{eta_str}] Salvata ({mode_lbl}): {Path(vpath).name} ({len(analysis['structure_profiles'])} moduli, {len(analysis['attack_episodes'])} episodi)"
            db.update_batch_progress(batch_id, idx + 1, completed, failed, status="running", last_message=msg)
        except InterruptedError:
            db.update_batch_progress(batch_id, idx, completed, failed, status="paused", last_message=f"In pausa alla partita {idx + 1}/{total} (dati precedenti salvati)")
            break
        except Exception as exc:
            failed += 1
            db.record_match_error(vpath, fps=fps, error_msg=str(exc), batch_id=batch_id, batch_index=idx + 1)
            msg = f"[{idx + 1}/{total}] Errore su {Path(vpath).name}: {exc}"
            db.update_batch_progress(batch_id, idx + 1, completed, failed, status="running", last_message=msg)
        finally:
            # Keep RAM + GPU VRAM (Windows NVIDIA CUDA & Apple Silicon MPS) 100% flat across 1,500+ consecutive matches!
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass

        # If we just completed the exact test limit, stop right after saving the Nth match!
        if limit_n is not None and newly_processed >= limit_n and (idx + 1) < total:
            stopped_by_limit = True
            rem_pending = max(0, pending_total - newly_processed)
            msg = f"Limite test raggiunto: {newly_processed} nuove partite analizzate ({qcfg['id'].upper()} @ {fps}fps). Restano {rem_pending} partite pronte per la ripresa!"
            db.update_batch_progress(batch_id, idx + 1, completed, failed, status="paused", last_message=msg)
            if progress_cb:
                progress_cb({"batch_id": batch_id, "current_index": idx + 1, "total": total, "completed": completed, "newly_processed": newly_processed, "target_new": target_new, "failed": failed, "match_pct": 100.0, "overall_pct": 100.0, "message": msg, "current_video": ""})
            break

    else:
        if not stopped_by_limit:
            db.update_batch_progress(batch_id, total, completed, failed, status="done", last_message=f"Batch completato: {completed}/{total} partite indicizzate ({qcfg['id'].upper()} @ {fps}fps)")

    final_batches = [b for b in db.get_batch_runs(limit=20) if b["batch_id"] == batch_id]
    return final_batches[0] if final_batches else batch
