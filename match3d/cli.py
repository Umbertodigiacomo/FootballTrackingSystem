"""CLI entry point for Match3D Studio — local zero-API football match 3D reconstruction & server."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import uvicorn

from .ball_tracker_highfps import upgrade_board_with_highfps_ball
from .ball_tracker_50hz import (
    merge_50hz_ball_into_board,
    render_50hz_verification_artifacts,
    track_ball_50hz_clip,
)
from .build_omnipitch_dataset import build_omnipitch_dataset_from_full_match
from .omnipitch_inference import DEFAULT_OMNIPITCH_MODEL, run_omnipitch_benchmark
from .player_pose import enrich_board_with_kinematic_and_pose_orientation
from .self_train_dataset import export_self_training_ball_dataset
from .self_train_pose_dataset import export_self_training_pose_dataset
from .undefendable_dataset import export_undefendable_spaces_dataset
from .pipeline import reconstruct_match
from .pitch_model import get_match_preset
from .tactical_db import TacticalKnowledgeDB
from .tactical_scanner import analyze_match_for_tactical_db, run_resumable_batch
from .viz2d import generate_analytical_plots, render_2d_tactical_video


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="match3d",
        description="Zero-API Local Football Match 2D/3D Reconstructor & Interactive Multi-Viewpoint Studio",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Start the local Match3D Studio web server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--db", default=None, help="Optional custom Tactical SQLite DB path (e.g., on external HDD)")

    p_rec = sub.add_parser("reconstruct", help="Reconstruct any full match or clip video into a 3D match bundle")
    p_rec.add_argument("video", help="Path to input match video (.mp4/.mov/.mkv)")
    p_rec.add_argument("-o", "--output", help="Output JSON bundle path (defaults to reconstructions/<stem>.json)")
    p_rec.add_argument("--fps", type=float, default=3.0, help="Processing FPS (default: 3.0 for full matches, 5.0 for clips)")
    p_rec.add_argument("--preset", choices=["auto", "ucl_2022", "mci_tot_2022"], default="auto", help="Team roster preset")
    p_rec.add_argument("--start-sec", type=float, default=0.0, help="Video offset in full match seconds")
    p_rec.add_argument("--ref-video", default=None, help="Optional reference video for pitch calibration")
    p_rec.add_argument("--viz2d-dir", default=None, help="Optional directory to also export 2D plots, CSV stats, and 2D video")

    p_ti = sub.add_parser("tactical-index", help="Crash-safe resumable batch indexing of match videos into the Zone Indifendibili SQLite DB")
    p_ti.add_argument("target", help="Folder of match videos (e.g., external HDD with 1500 matches) or single video file")
    p_ti.add_argument("--fps", type=float, default=1.0, help="Sampling FPS: 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, or 5.0 (default: 1.0)")
    p_ti.add_argument("--quality", choices=["fast", "high", "patches", "ultra"], default="high", help="Detector & pitch tracking precision: fast (YOLO11n 1280px), high (YOLO11s 1280px), patches (3x2 SAHI 640px), ultra (3x2 SAHI 800px max precision)")
    p_ti.add_argument("--preset", choices=["auto", "ucl_2022", "mci_tot_2022"], default="auto", help="Optional team roster/color preset")
    p_ti.add_argument("--force", action="store_true", help="Re-index even if video already exists in DB at >= fps")
    p_ti.add_argument("--limit", type=int, default=None, help="Optional max number of NEW matches to process in this run (e.g., --limit 5 for quick testing before launching all 1500)")
    p_ti.add_argument("--db", default=None, help="Optional custom SQLite DB path (e.g., directly on the external HDD)")
    p_ti.add_argument("--recursive", action="store_true", help="Scan subfolders recursively")
    p_ti.add_argument("--zones-only", action="store_true", help="Mega-DB mode (1500+ matches): save ONLY Zone Indifendibili & Attack Patterns (skips heavy 2D board files)")
    p_ti.add_argument("--resume-batch", default=None, help="Optional batch_id to resume explicitly")

    p_ts = sub.add_parser("tactical-scout", help="Scout a new opponent video against your local Zone Indifendibili DB")
    p_ts.add_argument("video", help="Opponent match video path")
    p_ts.add_argument("--fps", type=float, default=2.0, help="Sampling FPS (default 2.0, up to 5.0)")
    p_ts.add_argument("--quality", choices=["fast", "high", "patches", "ultra"], default="ultra", help="Detector precision (default: ultra 3x2 SAHI 800px)")
    p_ts.add_argument("--db", default=None, help="Optional custom SQLite DB path")
    p_ts.add_argument("--preset", choices=["auto", "ucl_2022", "mci_tot_2022"], default="auto")
    p_ts.add_argument("--team-left", default=None, help="Optional Left team name (1st half)")
    p_ts.add_argument("--team-right", default=None, help="Optional Right team name (1st half)")
    p_ts.add_argument("-o", "--output", default=None, help="Optional JSON output path for scouting dossier")

    p_ub = sub.add_parser("upgrade-ball", help="Upgrade any indexed match's 2D Tactical Board with 12.5fps native-res motion+color Viterbi ball tracking")
    p_ub.add_argument("match_id", help="Match ID in Tactical DB (e.g., m_451ec895a3 or m_3fb819d00e)")
    p_ub.add_argument("--fps", type=float, default=12.5, help="Ball tracking FPS (default: 12.5)")
    p_ub.add_argument("--db", default=None, help="Optional custom Tactical SQLite DB path")

    p_ub50 = sub.add_parser("upgrade-ball-50hz", help="Upgrade a match or clip with Pro 50 Hz / 25 Hz Dedicated-Model Lock-On + Player Possession + 3D Aerial Physics")
    p_ub50.add_argument("match_id", help="Match ID in Tactical DB (e.g., m_451ec895a3)")
    p_ub50.add_argument("--start-sec", type=float, default=0.0, help="Start time in seconds (default: 0.0)")
    p_ub50.add_argument("--duration", type=float, default=None, help="Optional clip duration in seconds (omit for full video)")
    p_ub50.add_argument("--ball-hz", type=int, choices=[25, 50], default=50, help="Lock-On tracking frequency: 50 (Ultra native 50 Hz) or 25 (Pro 25 Hz, ~40%% faster)")
    p_ub50.add_argument("--export-hz", type=float, default=25.0, help="Board ball_hires export rate in Hz (default: 25.0)")
    p_ub50.add_argument("--verify-video", default=None, help="Optional output path for 50 fps verification MP4 with 5x zoom PiP")
    p_ub50.add_argument("--db", default=None, help="Optional custom Tactical SQLite DB path")

    p_ds = sub.add_parser(
        "export-ball-dataset",
        help="Self-Training Flywheel: auto-mine high-purity ball crops + Hard Negatives from diverse matches into a Colab-ready YOLO dataset (.zip)",
    )
    p_ds.add_argument("source", help="Folder of match videos (e.g., E:\\Partite) or single video file")
    p_ds.add_argument("-o", "--output", default="colab_training/ball_dataset", help="Output dataset folder (default: colab_training/ball_dataset)")
    p_ds.add_argument("--max-matches", type=int, default=35, help="Max diverse matches to sample across the archive (default: 35)")
    p_ds.add_argument("--clips-per-match", type=int, default=3, help="Short clips per match across 1st/2nd half (default: 3)")
    p_ds.add_argument("--clip-sec", type=float, default=25.0, help="Duration of each sampled clip in seconds (default: 25.0)")
    p_ds.add_argument("--ball-hz", type=int, choices=[25, 50], default=25, help="Tracking rate for auto-labeling (default: 25)")
    p_ds.add_argument("--max-crops", type=int, default=15000, help="Max total exported image crops (default: 15000)")
    p_ds.add_argument("--no-zip", action="store_true", help="Skip creating .zip archive")

    p_ud = sub.add_parser(
        "export-undefendable-dataset",
        help="Export the SQLite Tactical Knowledge Base (up to 1,500+ matches) into ML/BI Undefendable Spaces CSV + NPZ + ZIP",
    )
    p_ud.add_argument("-o", "--output", default="colab_training/undefendable_dataset", help="Output folder")
    p_ud.add_argument("--db", default=None, help="Optional custom Tactical SQLite DB path")
    p_ud.add_argument("--no-zip", action="store_true", help="Skip creating .zip archive")

    p_pd = sub.add_parser(
        "export-pose-dataset",
        help="Auto-mine 64x128 player crops with YOLO11-pose orientation + athletic posture labels for Colab training",
    )
    p_pd.add_argument("source", help="Folder of match videos or single video file")
    p_pd.add_argument("-o", "--output", default="colab_training/pose_dataset", help="Output folder")
    p_pd.add_argument("--max-matches", type=int, default=30, help="Max diverse matches to sample (default: 30)")
    p_pd.add_argument("--frames-per-match", type=int, default=18, help="Sampled frames per match (default: 18)")
    p_pd.add_argument("--no-zip", action="store_true", help="Skip creating .zip archive")

    p_ap = sub.add_parser(
        "analyze-pose",
        help="Compute Body Orientation (yaw + blind-side cones) & Athletic Posture KPIs for any indexed match's 2D Board",
    )
    p_ap.add_argument("match_id", help="Match ID in Tactical DB (e.g., m_451ec895a3)")
    p_ap.add_argument("--db", default=None, help="Optional custom Tactical SQLite DB path")

    p_ob = sub.add_parser(
        "build-omnipitch-dataset",
        help="Squeeze a full match into multi-scale 640x640 patches for End-to-End OmniPitch-YOLO11s-Pose (Players + 17-kpt Pose + Ball)",
    )
    p_ob.add_argument("video", help="Path to full match video (.webm/.mp4/.mkv)")
    p_ob.add_argument("-o", "--output", default="colab_training/omnipitch_dataset", help="Output dataset directory")
    p_ob.add_argument("--train-frames", type=int, default=175, help="Sampled timestamps across 0..78%% of match (default: 175)")
    p_ob.add_argument("--val-frames", type=int, default=32, help="Unseen validation timestamps across 80..95.5%% (default: 32)")

    p_ot = sub.add_parser(
        "test-omnipitch",
        help="Test the single End-to-End OmniPitch-YOLO11s-Pose model on ANY match video (outputs playable demo MP4 + 6-frame QA grid)",
    )
    p_ot.add_argument("video", help="Path to any match video (.mp4/.webm/.mkv)")
    p_ot.add_argument("--start-sec", type=float, default=0.0, help="Clip start time in seconds (default: 0.0)")
    p_ot.add_argument("--duration", type=float, default=12.0, help="Clip duration in seconds (default: 12.0)")
    p_ot.add_argument("--fps", type=float, default=25.0, help="Inference FPS (default: 25.0)")
    p_ot.add_argument("--weights", default=str(DEFAULT_OMNIPITCH_MODEL), help="Path to trained omnipitch_yolo11s_pose.pt")
    p_ot.add_argument("--out-video", default=None, help="Optional output playable demo MP4 path")
    p_ot.add_argument("--out-grid", default="tactical_db/screenshots/omnipitch_test_grid.jpg", help="Output 6-frame QA grid JPG path")
    p_ot.add_argument("--player-conf", type=float, default=0.26, help="Player detection confidence threshold")
    p_ot.add_argument("--ball-conf", type=float, default=0.16, help="Ball detection confidence threshold")

    args = parser.parse_args()

    if args.cmd == "serve":
        if args.db:
            os.environ["MATCH3D_TACTICAL_DB"] = str(Path(args.db).expanduser().resolve())
        print(f"Starting Match3D Studio (100% local, zero-API) at http://{args.host}:{args.port}")
        uvicorn.run("match3d.app:app", host=args.host, port=args.port, log_level="info")
    elif args.cmd == "reconstruct":
        vpath = Path(args.video).expanduser().resolve()
        out = Path(args.output) if args.output else Path(__file__).resolve().parent.parent / "reconstructions" / f"{vpath.stem}.json"
        preset = get_match_preset(args.preset)

        def cb(stage: str, pct: float, msg: str) -> None:
            print(f"[{pct:5.1f}%] ({stage}) {msg}", flush=True)

        bundle = reconstruct_match(
            video_path=str(vpath),
            output_json_path=str(out),
            target_fps=args.fps,
            preset=preset,
            video_start_sec=args.start_sec,
            reference_video_path=args.ref_video,
            progress_cb=cb,
        )
        print(f"Saved 3D reconstruction bundle: {out}")
        if args.viz2d_dir:
            plots = generate_analytical_plots(bundle, args.viz2d_dir)
            vid = render_2d_tactical_video(bundle, str(Path(args.viz2d_dir) / f"{vpath.stem}_2d_tactical.mp4"))
            print("Generated 2D assets:", plots, "video:", vid)
    elif args.cmd == "tactical-index":
        db = TacticalKnowledgeDB(db_path=args.db)

        def tcb(info: dict) -> None:
            print(f"[{info['overall_pct']:5.1f}%] ({info['current_index']}/{info['total']}) {info['message']}", flush=True)

        res = run_resumable_batch(
            db=db,
            folder_or_file=args.target,
            fps=args.fps,
            quality=args.quality,
            max_matches=args.limit,
            preset=get_match_preset(args.preset),
            force=args.force,
            resume_batch_id=args.resume_batch,
            recursive=args.recursive,
            zones_only=args.zones_only,
            progress_cb=tcb,
        )
        print("Batch result:", json.dumps(res, indent=2, default=str))
    elif args.cmd == "tactical-scout":
        db = TacticalKnowledgeDB(db_path=args.db)
        preset = get_match_preset(args.preset)

        def scb(pct: float, msg: str) -> None:
            print(f"[{pct:5.1f}%] {msg}", flush=True)

        an = analyze_match_for_tactical_db(
            video_path=args.video,
            fps=args.fps,
            quality=args.quality,
            preset=preset,
            team_left_name=args.team_left,
            team_right_name=args.team_right,
            progress_cb=scb,
        )
        dossier = db.match_opponent_against_db(an)
        db.save_match_analysis(an)
        out_p = Path(args.output) if args.output else Path(__file__).resolve().parent.parent / "tactical_db" / f"scout_{Path(args.video).stem}.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(dossier, indent=2), encoding="utf-8")
        print(f"Saved Opponent Scouting Dossier: {out_p}")
        for tk, tr in dossier["teams"].items():
            print(f"\n=== {tr['team_name']} (Primary: {tr['primary_formation']} — {tr['primary_block']}) ===")
            for st in tr["structures"][:3]:
                topz = st["vulnerable_zones"][0]["zone_name"] if st["vulnerable_zones"] else "-"
                print(f"  {st['def_formation']:11s} {st['block_height']:13s} ({st['pct_of_defending']:4.1f}%) | #1 Zona Indifendibile: {topz}")
    elif args.cmd == "upgrade-ball":
        db = TacticalKnowledgeDB(db_path=args.db)
        board = db.load_match_board(args.match_id)
        if board is None:
            raise SystemExit(f"Match board not found for match_id={args.match_id}")
        bp = db.boards_dir / f"{args.match_id}.json.gz"

        def bcb(pct: float, msg: str) -> None:
            print(f"[{pct:5.1f}%] {msg}", flush=True)

        res = upgrade_board_with_highfps_ball(bp, target_fps=args.fps, progress_cb=bcb)
        print("Upgraded 12.5fps ball track:", json.dumps(res, indent=2))
    elif args.cmd == "upgrade-ball-50hz":
        db = TacticalKnowledgeDB(db_path=args.db)
        board = db.load_match_board(args.match_id)
        if board is None:
            raise SystemExit(f"Match board not found for match_id={args.match_id}")
        bp = db.boards_dir / f"{args.match_id}.json.gz"
        vpath = board.get("meta", {}).get("video_path", "")
        dur = float(args.duration) if args.duration is not None else max(1.0, float(board.get("meta", {}).get("duration_sec", 60.0)) - args.start_sec)

        def b50cb(pct: float, msg: str) -> None:
            print(f"[{pct:5.1f}%] {msg}", flush=True)

        res = track_ball_50hz_clip(
            video_path=vpath,
            start_sec=args.start_sec,
            duration_sec=dur,
            board_path=bp,
            lockon_stride=(2 if args.ball_hz == 25 else 1),
            progress_cb=b50cb,
        )
        mg = merge_50hz_ball_into_board(bp, res, export_hz=args.export_hz)
        if args.verify_video:
            render_50hz_verification_artifacts(res, out_video_path=args.verify_video, out_grid_paths=[])
        print("Upgraded 50 Hz ball track:", json.dumps({"metrics": res["metrics"], "merged": mg}, indent=2))
    elif args.cmd == "export-ball-dataset":
        def dcb(pct: float, msg: str) -> None:
            print(f"[{pct:5.1f}%] {msg}", flush=True)

        stats = export_self_training_ball_dataset(
            source=args.source,
            output_dir=args.output,
            max_matches=args.max_matches,
            clips_per_match=args.clips_per_match,
            clip_sec=args.clip_sec,
            ball_hz=args.ball_hz,
            max_total_crops=args.max_crops,
            make_zip=(not args.no_zip),
            progress_cb=dcb,
        )
        print("Self-Training Dataset Exported:", json.dumps(stats, indent=2))
    elif args.cmd == "export-undefendable-dataset":
        res = export_undefendable_spaces_dataset(
            db_path=args.db,
            output_dir=args.output,
            make_zip=(not args.no_zip),
        )
        print("Undefendable Spaces Dataset Exported:", json.dumps({k: v for k, v in res.items() if k != "coach_matrix"}, indent=2))
    elif args.cmd == "export-pose-dataset":
        def pcb(pct: float, msg: str) -> None:
            print(f"[{pct:5.1f}%] {msg}", flush=True)

        res = export_self_training_pose_dataset(
            source=args.source,
            output_dir=args.output,
            max_matches=args.max_matches,
            frames_per_match=args.frames_per_match,
            make_zip=(not args.no_zip),
            progress_cb=pcb,
        )
        print("Player Pose Dataset Exported:", json.dumps(res, indent=2))
    elif args.cmd == "analyze-pose":
        db = TacticalKnowledgeDB(db_path=args.db)
        board = db.load_match_board(args.match_id)
        if board is None:
            raise SystemExit(f"Match board not found for match_id={args.match_id}")
        bp = db.boards_dir / f"{args.match_id}.json.gz"
        res = enrich_board_with_kinematic_and_pose_orientation(bp)
        print("Pose & Body Orientation Analysis:", json.dumps(res, indent=2))
    elif args.cmd == "build-omnipitch-dataset":
        def ocb(pct: float, msg: str) -> None:
            print(f"[{pct:5.1f}%] {msg}", flush=True)

        stats = build_omnipitch_dataset_from_full_match(
            video_path=args.video,
            output_dir=args.output,
            n_train_frames=args.train_frames,
            n_val_frames=args.val_frames,
            progress_cb=ocb,
        )
        print("OmniPitch Dataset Ready:", json.dumps(stats, indent=2))
    elif args.cmd == "test-omnipitch":
        def tcb(pct: float, msg: str) -> None:
            print(f"[{pct:5.1f}%] {msg}", flush=True)

        stats = run_omnipitch_benchmark(
            video_path=args.video,
            start_sec=args.start_sec,
            duration_sec=args.duration,
            target_fps=args.fps,
            weights_path=args.weights,
            output_video=args.out_video,
            output_grid=args.out_grid,
            player_conf=args.player_conf,
            ball_conf=args.ball_conf,
            progress_cb=tcb,
        )
        print("OmniPitch End-to-End Test Result:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
