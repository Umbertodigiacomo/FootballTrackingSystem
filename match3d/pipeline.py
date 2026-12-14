"""End-to-end local zero-API football match reconstruction pipeline (2D tracking + 3D trajectories + stats)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .analytics import assign_named_players, extract_match_events_and_stats
from .ball_tracker import track_ball_high_precision
from .detector_tracker import (
    MultiPlayerTracker,
    build_canonical_pitch_background,
    classify_teams_and_roles,
    detect_frame_entities,
)
from .neural_detector import NeuralFootballDetector, YoloBallSeed
from .pitch_calibration import (
    PitchHomographyTracker,
    build_reference_pitch_model,
    smooth_homography_sequence,
)
from .pitch_model import (
    PITCH_LENGTH,
    PITCH_WIDTH,
    UCL_2022_FINAL_PRESET,
    make_generic_preset,
    resize_frame_to_work,
    work_dimensions,
)


ProgressCallback = Callable[[str, float, str], None]


def reconstruct_match(
    video_path: str,
    output_json_path: str,
    target_fps: float = 5.0,
    preset: dict[str, Any] | None = None,
    video_start_sec: float = 0.0,
    reference_video_path: str | None = None,
    debug_dir: str | None = None,
    progress_cb: ProgressCallback | None = None,
    match_title: str | None = None,
    team_left_name: str | None = None,
    team_right_name: str | None = None,
) -> dict[str, Any]:
    """Run the full zero-API local CV reconstruction pipeline on a football match video.

    Works on both short clips/chunks and full 90+ minute matches.
    """
    t_start = time.time()
    vpath = str(Path(video_path).resolve())

    def report(stage: str, pct: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, float(np.clip(pct, 0.0, 100.0)), msg)

    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vpath}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width, height = work_dimensions(src_w, src_h)
    cap.release()

    duration_sec = total_src_frames / max(src_fps, 1.0)
    stride = max(1, int(round(src_fps / max(0.5, target_fps))))
    eff_fps = src_fps / stride
    dt = 1.0 / eff_fps

    # Stage 1: Automatic Panoramic / Full-Pitch Reference Calibration (0% -> 15%)
    report("calibration", 2.0, "Calibrating FIFA 105x68m pitch camera geometry...")
    ref_model = build_reference_pitch_model(vpath, reference_video_path=reference_video_path)
    report(
        "calibration",
        15.0,
        f"Pitch calibrated (score={ref_model.alignment_score:.3f}, cam={ref_model.camera_pos_3d.round(1).tolist()})",
    )

    # Stage 2: Per-Frame Homography Tracking Across Entire Video (15% -> 45%)
    expected_steps = max(1, total_src_frames // stride)
    ecc_every = 24 if expected_steps > 4000 else 10
    report("homography", 16.0, f"Tracking camera homography @ {eff_fps:.2f} fps ({expected_steps} frames)...")
    h_tracker = PitchHomographyTracker(ref_model, ecc_every=ecc_every)
    sampled_indices: list[int] = []
    H_raw: list[np.ndarray | None] = []
    align_scores: list[float] = []

    cap = cv2.VideoCapture(vpath)
    src_idx = 0
    while True:
        if not cap.grab():
            break
        if src_idx % stride == 0:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            frame = resize_frame_to_work(frame)
            H, sc, _, _ = h_tracker.update(frame)
            sampled_indices.append(src_idx)
            H_raw.append(H)
            align_scores.append(sc)
            if len(sampled_indices) % 100 == 0:
                frac = len(sampled_indices) / expected_steps
                report("homography", 15.0 + 30.0 * min(1.0, frac), f"Camera tracking {len(sampled_indices)}/{expected_steps} frames...")
        src_idx += 1
    cap.release()

    H_smooth = smooth_homography_sequence(H_raw, (height, width), window=9)
    n_samples = len(sampled_indices)
    valid_h_count = sum(1 for h in H_smooth if h is not None)

    # Check if offline local neural YOLO11 detector is available (much crisper than BG-sub, skips BG build!)
    use_neural = NeuralFootballDetector.is_available()
    neural_det: NeuralFootballDetector | None = None
    bg_pitch: np.ndarray | None = None
    M_pitch_to_bg: np.ndarray | None = None

    if use_neural:
        report("background", 47.0, f"Loading local offline YOLO11 detector ({valid_h_count}/{n_samples} calibrated frames)...")
        neural_det = NeuralFootballDetector(imgsz=1280, person_conf=0.18, ball_conf=0.16, iou=0.55)
        report("detection", 52.0, f"Detecting players & ball via local YOLO11 ({neural_det.device.upper()} @ 1280px)...")
    else:
        report("background", 46.0, f"Building player-free canonical pitch background ({valid_h_count}/{n_samples} calibrated frames)...")
        bg_pitch, M_pitch_to_bg = build_canonical_pitch_background(
            vpath,
            sampled_indices,
            H_smooth,
            scale=6.0,
            pad_m=2.0,
            max_bg_frames=36,
        )
        if debug_dir:
            Path(debug_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(debug_dir) / "canonical_bg_pitch.jpg"), bg_pitch)
        report("detection", 52.0, "Detecting players, goalkeepers, referee, and ball...")

    # Stage 4: Local Multi-Player & Ball Detection on Every Sampled Frame (52% -> 82%)
    all_dets = []
    all_ball_cands = []
    yolo_ball_seeds: list[YoloBallSeed] = []
    cap = cv2.VideoCapture(vpath)
    src_idx = 0
    s_ptr = 0
    prev_bgr = None
    prev_H = None
    debug_snap_slots = set(np.linspace(0, max(0, n_samples - 1), 6, dtype=int).tolist()) if debug_dir else set()
    debug_frames_cache: dict[int, np.ndarray] = {}

    while s_ptr < n_samples:
        if not cap.grab():
            break
        if src_idx == sampled_indices[s_ptr]:
            ok, frame_full = cap.retrieve()
            if not ok or frame_full is None:
                break
            frame_work = resize_frame_to_work(frame_full)
            H_curr = H_smooth[s_ptr]
            if H_curr is not None:
                if neural_det is not None:
                    dets, b_seeds = neural_det.detect_frame(
                        frame_full,
                        frame_work,
                        H_curr,
                        sample_idx=s_ptr,
                        src_frame_idx=src_idx,
                    )
                    bcands = []
                    if b_seeds:
                        yolo_ball_seeds.extend(b_seeds)
                else:
                    assert bg_pitch is not None and M_pitch_to_bg is not None
                    dets, bcands = detect_frame_entities(
                        frame_work,
                        H_curr,
                        bg_pitch,
                        M_pitch_to_bg,
                        prev_bgr=prev_bgr,
                        prev_H_img_to_pitch=prev_H,
                        detect_ball=False,
                    )
                    prev_bgr = frame_work.copy()
                    prev_H = H_curr
            else:
                dets, bcands = [], []
                prev_bgr = None
                prev_H = None

            all_dets.append(dets)
            all_ball_cands.append(bcands)
            if s_ptr in debug_snap_slots:
                debug_frames_cache[s_ptr] = frame_work.copy()

            s_ptr += 1
            if s_ptr % 60 == 0:
                frac = s_ptr / max(1, n_samples)
                report("detection", 52.0 + 30.0 * frac, f"Detected entities in {s_ptr}/{n_samples} frames...")
        src_idx += 1
    cap.release()

    # Stage 5: Unsupervised Team/GK/Referee Clustering & Halftime Side-Swap Detection (82% -> 87%)
    report("clustering", 82.0, "Classifying teams, goalkeepers, referee, and detecting half sides...")
    cls_info = classify_teams_and_roles(all_dets, known_match_preset=preset)
    halftime_frame = cls_info.get("halftime_frame")

    # Save visual detection overlays if debug_dir requested
    if debug_dir and debug_frames_cache:
        Path(debug_dir).mkdir(parents=True, exist_ok=True)
        color_map = {
            "team_left": (255, 255, 255),
            "team_right": (40, 40, 240),
            "gk_left": (130, 230, 120),
            "gk_right": (30, 30, 30),
            "referee": (250, 200, 50),
            "unknown": (180, 180, 180),
        }
        for s_idx, frm in debug_frames_cache.items():
            vis = frm.copy()
            for d in all_dets[s_idx]:
                col = color_map.get(d.team, (200, 200, 200))
                x1, y1 = int(d.u - d.w_px * 0.5), int(d.v_foot - d.h_px)
                x2, y2 = int(d.u + d.w_px * 0.5), int(d.v_foot)
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 1)
                cv2.circle(vis, (int(d.u), int(d.v_foot)), 2, col, -1)
            for bc in all_ball_cands[s_idx][:3]:
                cv2.circle(vis, (int(bc.u), int(bc.v)), 4, (0, 255, 255), 1)
            cv2.imwrite(str(Path(debug_dir) / f"det_s{s_idx:05d}.jpg"), vis)

    # Choose preset (explicitly supplied, or auto-generated from detected kit colors)
    if preset is None:
        active_preset = make_generic_preset(
            team_left_hex=cls_info["team_left_hex"],
            team_right_hex=cls_info["team_right_hex"],
            match_title=(match_title or "").strip() or Path(vpath).stem,
            team_left_name=(team_left_name or "").strip() or "Home Team",
            team_right_name=(team_right_name or "").strip() or "Away Team",
        )
    else:
        active_preset = preset

    # Stage 6: Per-Team ByteTrack Kalman+Hungarian Player Tracking & 3D Viterbi Ball Tracking (84% -> 94%)
    report("tracking", 84.0, "Running per-team ByteTrack Kalman+Hungarian player tracking...")
    mp_tracker = MultiPlayerTracker(dt=dt, max_missed_sec=2.2)
    for fi in range(n_samples):
        mp_tracker.step(fi, all_dets[fi])
    min_hits = max(4, min(8, int(round(eff_fps * 1.0))))
    raw_tracks = mp_tracker.finalize_tracks(n_frames=n_samples, min_hits=min_hits)

    report("ball_tracking", 86.0, "Running dedicated 3-frame motion + DoG + YOLO-seeded Viterbi 3D ball tracker...")
    bx, by, bz, bconf, ball_info = track_ball_high_precision(
        video_path=vpath,
        sampled_indices=sampled_indices,
        H_smooth=H_smooth,
        player_tracks=raw_tracks,
        camera_pos_3d=ref_model.camera_pos_3d,
        ball_fps=12.5,
        progress_cb=lambda frac: report("ball_tracking", 86.0 + 8.0 * frac, f"High-precision 3D ball tracking ({frac*100:.0f}%)..."),
        yolo_ball_seeds=yolo_ball_seeds,
    )
    report(
        "ball_tracking",
        94.0,
        f"Ball locked: {ball_info['selected_tracklets']} verified tracklets, {ball_info['direct_coverage_pct']}% direct detections, {ball_info['aerial_flights']} 3D aerial arcs",
    )

    # Stage 7: 22-Player Identity Assignment & Match Analytics (94% -> 98%)
    report("analytics", 94.0, "Assigning 11v11 player roles and computing per-player stats & passing networks...")
    entities = assign_named_players(
        raw_tracks,
        n_frames=n_samples,
        dt=dt,
        preset=active_preset,
        halftime_frame=halftime_frame,
    )
    kickoff_sec = float(active_preset.get("kickoff_video_sec", 0.0))
    analytics = extract_match_events_and_stats(
        entities,
        bx,
        by,
        bz,
        dt=dt,
        video_start_sec=video_start_sec,
        kickoff_video_sec=kickoff_sec,
        halftime_frame=halftime_frame,
    )

    # Stage 8: Serialize Compact Match3D Bundle (98% -> 100%)
    report("export", 98.0, "Writing 3D match reconstruction bundle...")
    entity_order = list(entities.keys())
    entity_meta = []
    # Quantize trajectories to 2 decimal places (1 cm precision!) for compact JSON & fast 3D WebGL loading
    traj_x = []
    traj_y = []
    traj_obs = []
    for uid in entity_order:
        e = entities[uid]
        entity_meta.append(
            {
                "id": e["id"],
                "team_key": e["team_key"],
                "team_name": e["team_name"],
                "team_short": e["team_short"],
                "num": e["num"],
                "name": e["name"],
                "short": e["short"],
                "role": e["role"],
                "is_gk": e["is_gk"],
                "jersey_hex": e["jersey_hex"],
                "shorts_hex": e["shorts_hex"],
                "accent_hex": e["accent_hex"],
            }
        )
        traj_x.append([round(float(v), 2) for v in e["xs"]])
        traj_y.append([round(float(v), 2) for v in e["ys"]])
        traj_obs.append([1 if b else 0 for b in e["observed"]])

    # Store broadcast camera approximate 3D look-at point per frame for optional "Broadcast Sync Cam"
    cam_look_x = []
    cam_look_y = []
    cx_px, cy_px = width * 0.5, height * 0.55
    last_lx, last_ly = PITCH_LENGTH * 0.5, PITCH_WIDTH * 0.5
    for H in H_smooth:
        if H is not None:
            p = H @ np.array([cx_px, cy_px, 1.0])
            if abs(p[2]) > 1e-6:
                last_lx = float(np.clip(p[0] / p[2], 0.0, PITCH_LENGTH))
                last_ly = float(np.clip(p[1] / p[2], 0.0, PITCH_WIDTH))
        cam_look_x.append(round(last_lx, 2))
        cam_look_y.append(round(last_ly, 2))

    owner_map = {uid: i for i, uid in enumerate(entity_order)}
    owner_indices = [owner_map[u] if u in owner_map else -1 for u in analytics["owner_uid_per_frame"]]

    elapsed = round(time.time() - t_start, 2)
    bundle = {
        "version": "1.0",
        "meta": {
            "match_title": active_preset["match_title"],
            "venue": active_preset.get("venue", ""),
            "date": active_preset.get("date", ""),
            "video_path": vpath,
            "video_name": Path(vpath).name,
            "video_start_sec": video_start_sec,
            "kickoff_video_sec": kickoff_sec,
            "src_fps": round(src_fps, 3),
            "eff_fps": round(eff_fps, 3),
            "dt": round(dt, 5),
            "n_frames": n_samples,
            "duration_sec": round(duration_sec, 2),
            "pitch_length": PITCH_LENGTH,
            "pitch_width": PITCH_WIDTH,
            "halftime_frame": halftime_frame,
            "calibrated_frames": valid_h_count,
            "mean_alignment_score": round(float(np.mean(align_scores)) if align_scores else 0.0, 4),
            "camera_pos_3d": [round(float(v), 2) for v in ref_model.camera_pos_3d],
            "detector_engine": f"yolo11s_{neural_det.device}" if neural_det is not None else "canonical_bg_sub",
            "yolo_ball_seeds": len(yolo_ball_seeds),
            "ball_tracking": ball_info,
            "processing_time_sec": elapsed,
            "detected_kit_colors": {
                "team_left_hex": cls_info["team_left_hex"],
                "team_right_hex": cls_info["team_right_hex"],
            },
            "team_left": {
                "name": active_preset["team_left"]["name"],
                "short": active_preset["team_left"]["short"],
                "jersey_hex": active_preset["team_left"]["jersey_hex"],
                "accent_hex": active_preset["team_left"]["accent_hex"],
                "gk_hex": active_preset["team_left"]["gk_hex"],
                "manager": active_preset["team_left"].get("manager", ""),
            },
            "team_right": {
                "name": active_preset["team_right"]["name"],
                "short": active_preset["team_right"]["short"],
                "jersey_hex": active_preset["team_right"]["jersey_hex"],
                "accent_hex": active_preset["team_right"]["accent_hex"],
                "gk_hex": active_preset["team_right"]["gk_hex"],
                "manager": active_preset["team_right"].get("manager", ""),
            },
        },
        "entities": entity_meta,
        "frames": {
            # Entity-major arrays for blazing-fast compact storage & zero-overhead JS indexing
            "ex": traj_x,
            "ey": traj_y,
            "eobs": traj_obs,
            "bx": [round(float(v), 2) for v in bx],
            "by": [round(float(v), 2) for v in by],
            "bz": [round(float(v), 2) for v in bz],
            "bconf": [round(float(v), 2) for v in bconf],
            "owner": owner_indices,
            "cam_lx": cam_look_x,
            "cam_ly": cam_look_y,
        },
        "analytics": {
            "duration_sec": analytics["duration_sec"],
            "ball_in_left_half_pct": analytics["ball_in_left_half_pct"],
            "ball_in_right_half_pct": analytics["ball_in_right_half_pct"],
            "teams": analytics["teams"],
            "players": analytics["players"],
            "pass_network": analytics["pass_network"],
            "events": analytics["events"],
        },
    }

    out_path = Path(output_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(bundle, f, separators=(",", ":"))

    report("done", 100.0, f"Reconstruction complete in {elapsed:.1f}s ({n_samples} frames, {len(analytics['events'])} events)")
    return bundle
