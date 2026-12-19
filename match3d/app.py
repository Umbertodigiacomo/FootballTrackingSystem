"""Local zero-API FastAPI backend for Match3D Studio (Homepage Upload Hub + 3D Multi-Viewpoint Engine)."""

from __future__ import annotations

import csv
import io
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .ball_tracker_50hz import merge_50hz_ball_into_board, track_ball_50hz_clip
from .omnipitch_inference import DEFAULT_OMNIPITCH_MODEL, run_omnipitch_benchmark
from .pipeline import reconstruct_match
from .pitch_model import get_match_preset
from .player_pose import enrich_board_with_kinematic_and_pose_orientation
from .tactical_db import TacticalKnowledgeDB
from .tactical_insights import build_tactical_insights
from .tactical_scanner import (
    FPS_PRESETS,
    QUALITY_PRESETS,
    analyze_bundle_for_tactical_db,
    analyze_match_for_tactical_db,
    discover_match_videos,
    run_resumable_batch,
)
from .tactivision_engine import analyze_match_tactivision
from .undefendable_dataset import export_undefendable_spaces_dataset

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent / "web"
RECON_DIR = BASE_DIR / "reconstructions"
UPLOAD_DIR = BASE_DIR / "uploads"
RECON_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Match3D Studio — Zero-API Local Football 3D Reconstructor", version="2.0.0")
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()

TACTICAL_DB = TacticalKnowledgeDB(db_path=os.environ.get("MATCH3D_TACTICAL_DB") or None)
TACTICAL_JOBS: dict[str, dict[str, Any]] = {}
TACTICAL_STOP_EVENTS: dict[str, threading.Event] = {}
TACTICAL_LOCK = threading.Lock()


class ReconstructRequest(BaseModel):
    video_path: str
    output_name: str | None = None
    target_fps: float = 3.0
    preset: str = "auto"  # "auto" | "ucl_2022" | "mci_tot_2022"
    match_title: str | None = None
    team_left_name: str | None = None
    team_right_name: str | None = None
    video_start_sec: float = 0.0
    reference_video_path: str | None = None


def _run_job(job_id: str, req: ReconstructRequest) -> None:
    def cb(stage: str, pct: float, msg: str) -> None:
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["stage"] = stage
                JOBS[job_id]["pct"] = round(pct, 1)
                JOBS[job_id]["message"] = msg
                JOBS[job_id]["updated_at"] = time.time()

    try:
        vpath = Path(req.video_path).expanduser().resolve()
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")

        base_name = (req.output_name or req.match_title or vpath.stem).strip()
        safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in base_name).strip("_") or f"match_{job_id}"
        out_name = f"{safe_stem}.json"
        out_path = RECON_DIR / out_name
        preset_obj = get_match_preset(req.preset)

        # Auto-detect chunk offset if matching chunks_manifest.json
        start_sec = req.video_start_sec
        manifest_file = BASE_DIR / "chunks" / "chunks_manifest.json"
        if start_sec == 0.0 and manifest_file.exists():
            try:
                m = json.loads(manifest_file.read_text())
                for c in m.get("chunks", []):
                    if Path(c["path"]).resolve() == vpath:
                        start_sec = float(c["start_sec"])
                        break
            except Exception:
                pass

        reconstruct_match(
            video_path=str(vpath),
            output_json_path=str(out_path),
            target_fps=float(req.target_fps),
            preset=preset_obj,
            video_start_sec=start_sec,
            reference_video_path=req.reference_video_path,
            progress_cb=cb,
            match_title=req.match_title,
            team_left_name=req.team_left_name,
            team_right_name=req.team_right_name,
        )
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["stage"] = "done"
            JOBS[job_id]["pct"] = 100.0
            JOBS[job_id]["bundle_name"] = out_name
            JOBS[job_id]["finished_at"] = time.time()
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["stage"] = "error"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["message"] = f"Error: {exc}"
            JOBS[job_id]["finished_at"] = time.time()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/reconstructions")
def list_reconstructions() -> list[dict[str, Any]]:
    items = []
    for p in sorted(RECON_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            meta = data.get("meta", {})
            an = data.get("analytics", {})
            tl = meta.get("team_left", {})
            tr = meta.get("team_right", {})
            bt = meta.get("ball_tracking", {})
            items.append(
                {
                    "name": p.name,
                    "title": meta.get("match_title", p.stem),
                    "video_name": meta.get("video_name", ""),
                    "duration_sec": meta.get("duration_sec", 0),
                    "n_frames": meta.get("n_frames", 0),
                    "eff_fps": meta.get("eff_fps", 5),
                    "size_mb": round(p.stat().st_size / 1_000_000, 2),
                    "team_left": tl.get("name", "Home"),
                    "team_right": tr.get("name", "Away"),
                    "team_left_short": tl.get("short", "HMA"),
                    "team_right_short": tr.get("short", "AWB"),
                    "team_left_hex": tl.get("jersey_hex", "#F4F6FA"),
                    "team_right_hex": tr.get("jersey_hex", "#DC2626"),
                    "poss_left": an.get("teams", {}).get("team_left", {}).get("possession_pct", 50.0),
                    "poss_right": an.get("teams", {}).get("team_right", {}).get("possession_pct", 50.0),
                    "events_count": len(an.get("events", [])),
                    "ball_coverage_pct": bt.get("direct_coverage_pct"),
                    "aerial_flights": bt.get("aerial_flights"),
                    "updated_at": p.stat().st_mtime,
                }
            )
        except Exception:
            continue
    return items


@app.get("/api/reconstructions/{name}")
def get_reconstruction(name: str) -> FileResponse:
    safe = Path(name).name
    target = RECON_DIR / safe
    if not target.exists() or target.suffix != ".json":
        raise HTTPException(status_code=404, detail="Reconstruction bundle not found")
    return FileResponse(str(target), media_type="application/json")


@app.get("/api/reconstructions/{name}/stats.csv")
def download_stats_csv(name: str) -> Response:
    """Export all 22 player statistics from any reconstructed bundle as a downloadable CSV."""
    safe = Path(name).name
    target = RECON_DIR / safe
    if not target.exists() or target.suffix != ".json":
        raise HTTPException(status_code=404, detail="Reconstruction bundle not found")
    data = json.loads(target.read_text(encoding="utf-8"))
    players = data.get("analytics", {}).get("players", [])
    cols = [
        "team_short", "num", "name", "role", "observed_sec", "observed_pct",
        "distance_observed_m", "distance_total_m", "pace_m_per_min",
        "avg_speed_kmh", "max_speed_kmh", "high_speed_dist_m", "sprints",
        "touches", "possession_sec", "passes_attempted", "passes_completed",
        "pass_accuracy_pct", "progressive_passes", "box_entry_passes",
        "carries", "carry_distance_m", "shots", "shots_on_target",
        "saves", "recoveries", "avg_x", "avg_y", "att_third_pct",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for p in sorted(players, key=lambda x: (0 if x.get("team_key") == "team_left" else 1, x.get("num", 0))):
        w.writerow({c: p.get(c, "") for c in cols})
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{target.stem}_player_stats.csv"'},
    )


@app.get("/api/videos")
def list_local_videos() -> list[dict[str, Any]]:
    """Discover local football match videos inside the workspace for 1-click reconstruction."""
    exts = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
    vids = []
    for folder in [BASE_DIR, BASE_DIR / "chunks", UPLOAD_DIR]:
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                if p.name.endswith("_2d_tactical.mp4") or p.name.endswith("_ball_verification.mp4"):
                    continue
                vids.append(
                    {
                        "name": p.name,
                        "rel": str(p.relative_to(BASE_DIR)),
                        "path": str(p.resolve()),
                        "size_mb": round(p.stat().st_size / 1_000_000, 2),
                        "is_full_match": p.stat().st_size > 80_000_000,
                    }
                )
    return vids


@app.post("/api/reconstruct")
def start_reconstruction(req: ReconstructRequest) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "stage": "queued",
            "pct": 0.0,
            "message": "Starting local zero-API reconstruction...",
            "video_path": req.video_path,
            "match_title": req.match_title or Path(req.video_path).stem,
            "created_at": time.time(),
            "updated_at": time.time(),
            "bundle_name": None,
            "error": None,
        }
    t = threading.Thread(target=_run_job, args=(job_id, req), daemon=True)
    t.start()
    return JOBS[job_id]


@app.post("/api/upload-and-reconstruct")
async def upload_and_reconstruct(
    file: UploadFile = File(...),
    target_fps: float = Form(3.0),
    preset: str = Form("auto"),
    match_title: str = Form(""),
    team_left_name: str = Form(""),
    team_right_name: str = Form(""),
) -> dict[str, Any]:
    """Stream any uploaded match video (even multi-GB full matches) cleanly to disk and launch local 3D reconstruction."""
    orig_name = Path(file.filename or f"match_{uuid.uuid4().hex[:6]}.mp4").name
    safe_name = "".join(c if (c.isalnum() or c in ".-_ ") else "_" for c in orig_name).strip()
    dest = UPLOAD_DIR / safe_name
    # Avoid overwriting a different match with same name by appending short tag if exists
    if dest.exists():
        dest = UPLOAD_DIR / f"{dest.stem}_{uuid.uuid4().hex[:4]}{dest.suffix}"

    # Stream in 1 MB chunks to keep RAM flat even for multi-GB full matches
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    await file.close()

    req = ReconstructRequest(
        video_path=str(dest),
        output_name=(match_title.strip() or dest.stem),
        target_fps=float(target_fps),
        preset=preset,
        match_title=match_title.strip() or dest.stem,
        team_left_name=team_left_name.strip() or None,
        team_right_name=team_right_name.strip() or None,
    )
    return start_reconstruction(req)


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    with JOBS_LOCK:
        return sorted(JOBS.values(), key=lambda j: j["created_at"], reverse=True)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        if job_id not in JOBS:
            raise HTTPException(status_code=404, detail="Job not found")
        return JOBS[job_id]


@app.get("/api/video-stream")
def stream_video(request: Request, path: str = Query(...)):
    """Stream local match video with HTTP Range support for synced PiP scrubbing."""
    target = Path(path).expanduser().resolve()
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Video not found")
    # Allow streaming videos inside workspace OR referenced by a saved reconstruction bundle OR Tactical DB
    allowed = False
    try:
        target.relative_to(BASE_DIR.resolve())
        allowed = True
    except ValueError:
        for p in RECON_DIR.glob("*.json"):
            try:
                if Path(json.loads(p.read_text()).get("meta", {}).get("video_path", "")).resolve() == target:
                    allowed = True
                    break
            except Exception:
                continue
        if not allowed:
            try:
                if TACTICAL_DB.is_video_path_indexed(str(target)):
                    allowed = True
            except Exception:
                pass
    if not allowed:
        raise HTTPException(status_code=403, detail="Video path not authorized")

    mime_map = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
    }
    media_type = mime_map.get(target.suffix.lower(), "video/mp4")

    file_size = target.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(str(target), media_type=media_type)

    byte_range = range_header.replace("bytes=", "").split("-")
    start = int(byte_range[0]) if byte_range[0] else 0
    end = int(byte_range[1]) if len(byte_range) > 1 and byte_range[1] else min(start + 2 * 1024 * 1024 - 1, file_size - 1)
    end = min(end, file_size - 1)
    chunk_len = end - start + 1

    def iter_bytes():
        with open(target, "rb") as f:
            f.seek(start)
            remaining = chunk_len
            while remaining > 0:
                buf = f.read(min(65536, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
        "Content-Type": media_type,
    }
    return StreamingResponse(iter_bytes(), status_code=206, headers=headers)


# ==============================================================================
# TACTICAL INTELLIGENCE & 'ZONE INDIFENDIBILI' ENDPOINTS (100% LOCAL, ZERO API)
# ==============================================================================

class TacticalBatchRequest(BaseModel):
    folder_or_file: str
    fps: float = 0.5
    quality: str = "fast"
    max_matches: int | None = None
    recursive: bool = True
    zones_only: bool = True
    resume_batch_id: str | None = None


class ExtractBoard2DRequest(BaseModel):
    video_path: str
    quality: str = "high"              # "fast" | "high" | "patches" | "ultra"
    fps: float = 2.0                   # Player tracking FPS: 1.0 .. 5.0
    ball_mode: str = "25hz"            # "base" | "25hz" (Man City-Tottenham Pro) | "50hz" (Ultra)
    preset: str = "auto"
    start_sec: float = 0.0
    duration_sec: float | None = None  # None = full match; e.g., 240.0 = 4 min quick test
    match_title: str | None = None
    team_left_name: str | None = None
    team_right_name: str | None = None


class TacticalScoutRequest(BaseModel):
    video_path: str
    fps: float = 2.0
    quality: str = "ultra"
    preset: str = "auto"
    match_title: str | None = None
    team_left_name: str | None = None
    team_right_name: str | None = None
    target_team_key: str = "auto"  # "auto" | "team_left" | "team_right"
    save_to_db: bool = True


_HW_CACHE: dict[str, Any] | None = None


def _detect_local_hardware() -> dict[str, Any]:
    global _HW_CACHE
    if _HW_CACHE is not None:
        return _HW_CACHE
    import platform

    info = {"os": platform.system(), "device": "cpu", "label": f"CPU ({platform.system()})"}
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            info = {"os": platform.system(), "device": "cuda", "label": f"GPU NVIDIA CUDA ({gpu_name})"}
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info = {"os": platform.system(), "device": "mps", "label": "Apple Silicon GPU (MPS)"}
    except Exception:
        pass
    _HW_CACHE = info
    return info


@app.get("/api/tactical/summary")
def tactical_summary() -> dict[str, Any]:
    summ = TACTICAL_DB.get_summary()
    with TACTICAL_LOCK:
        active_jobs = sorted(TACTICAL_JOBS.values(), key=lambda j: j["created_at"], reverse=True)[:8]
    summ["fps_presets"] = FPS_PRESETS
    summ["quality_presets"] = QUALITY_PRESETS
    summ["default_videos_dir"] = str((BASE_DIR / "chunks").resolve())
    summ["db_path"] = str(TACTICAL_DB.db_path)
    summ["hardware"] = _detect_local_hardware()
    summ["active_jobs"] = active_jobs
    return summ


@app.get("/api/tactical/playbook/{formation}")
def tactical_playbook(formation: str, block_height: str = Query("ALL")) -> dict[str, Any]:
    return TACTICAL_DB.get_structure_playbook(formation, block_height=block_height, limit_episodes=24)


@app.post("/api/tactical/ingest-bundles")
def tactical_ingest_bundles() -> dict[str, Any]:
    """Instantly index all existing Match3D 3D reconstruction bundles (<1s each) into the Tactical DB."""
    ingested = []
    for p in sorted(RECON_DIR.glob("*.json")):
        try:
            an = analyze_bundle_for_tactical_db(str(p))
            mid = TACTICAL_DB.save_match_analysis(an, is_opponent_scout=False)
            ingested.append(
                {
                    "bundle": p.name,
                    "match_id": mid,
                    "frames": an["valid_tactical_frames"],
                    "profiles": len(an["structure_profiles"]),
                    "episodes": len(an["attack_episodes"]),
                }
            )
        except Exception as exc:
            ingested.append({"bundle": p.name, "error": str(exc)})
    return {"ingested": ingested, "summary": TACTICAL_DB.get_summary()}


@app.get("/api/tactical/preview-folder")
def tactical_preview_folder(path: str = Query(...), recursive: bool = Query(False)) -> dict[str, Any]:
    vids = discover_match_videos(path, recursive=recursive)
    done_hashes = TACTICAL_DB.get_done_video_hashes(min_fps=0.0)
    from .tactical_db import _file_fingerprint

    items = []
    for i, vp in enumerate(vids):
        p = Path(vp)
        items.append(
            {
                "index": i + 1,
                "name": p.name,
                "path": vp,
                "size_mb": round(p.stat().st_size / 1_000_000, 1) if p.exists() else 0.0,
                "already_indexed": _file_fingerprint(vp) in done_hashes,
            }
        )
    return {"folder": path, "total": len(items), "already_done": sum(1 for x in items if x["already_indexed"]), "videos": items[:100]}


@app.post("/api/tactical/batch/start")
def tactical_batch_start(req: TacticalBatchRequest) -> dict[str, Any]:
    job_id = f"tb_{uuid.uuid4().hex[:8]}"
    stop_ev = threading.Event()
    with TACTICAL_LOCK:
        TACTICAL_STOP_EVENTS[job_id] = stop_ev
        TACTICAL_JOBS[job_id] = {
            "job_id": job_id,
            "kind": "batch",
            "status": "running",
            "folder_or_file": req.folder_or_file,
            "fps": req.fps,
            "current_index": 0,
            "total": 0,
            "completed": 0,
            "failed": 0,
            "match_pct": 0.0,
            "overall_pct": 0.0,
            "current_video": "",
            "message": "Avvio indicizzazione batch resumable...",
            "created_at": time.time(),
            "updated_at": time.time(),
            "error": None,
        }

    def _worker() -> None:
        def cb(info: dict[str, Any]) -> None:
            with TACTICAL_LOCK:
                if job_id in TACTICAL_JOBS:
                    TACTICAL_JOBS[job_id].update(info)
                    TACTICAL_JOBS[job_id]["updated_at"] = time.time()

        try:
            res = run_resumable_batch(
                db=TACTICAL_DB,
                folder_or_file=req.folder_or_file,
                fps=float(req.fps),
                quality=req.quality,
                max_matches=req.max_matches,
                resume_batch_id=req.resume_batch_id,
                recursive=req.recursive,
                zones_only=bool(req.zones_only),
                progress_cb=cb,
                stop_event=stop_ev,
            )
            with TACTICAL_LOCK:
                TACTICAL_JOBS[job_id]["status"] = res.get("status", "done")
                TACTICAL_JOBS[job_id]["batch_id"] = res.get("batch_id")
                TACTICAL_JOBS[job_id]["overall_pct"] = 100.0 if res.get("status") == "done" else TACTICAL_JOBS[job_id]["overall_pct"]
                TACTICAL_JOBS[job_id]["message"] = res.get("last_message", "Completato")
                TACTICAL_JOBS[job_id]["updated_at"] = time.time()
        except Exception as exc:
            with TACTICAL_LOCK:
                TACTICAL_JOBS[job_id]["status"] = "error"
                TACTICAL_JOBS[job_id]["error"] = str(exc)
                TACTICAL_JOBS[job_id]["message"] = f"Errore: {exc}"
                TACTICAL_JOBS[job_id]["updated_at"] = time.time()

    threading.Thread(target=_worker, daemon=True).start()
    return TACTICAL_JOBS[job_id]


@app.post("/api/tactical/batch/{job_id}/pause")
def tactical_batch_pause(job_id: str) -> dict[str, Any]:
    with TACTICAL_LOCK:
        ev = TACTICAL_STOP_EVENTS.get(job_id)
        if ev is None:
            raise HTTPException(status_code=404, detail="Batch job not found")
        ev.set()
        if job_id in TACTICAL_JOBS:
            TACTICAL_JOBS[job_id]["message"] = "Pausa richiesta — salvataggio stato corrente..."
    return {"ok": True, "job_id": job_id}


def _launch_scout_job(req: TacticalScoutRequest) -> dict[str, Any]:
    job_id = f"ts_{uuid.uuid4().hex[:8]}"
    with TACTICAL_LOCK:
        TACTICAL_JOBS[job_id] = {
            "job_id": job_id,
            "kind": "scout",
            "status": "running",
            "video_path": req.video_path,
            "fps": req.fps,
            "overall_pct": 0.0,
            "message": "Avvio scouting tattico avversario...",
            "result": None,
            "error": None,
            "created_at": time.time(),
            "updated_at": time.time(),
        }

    def _worker() -> None:
        def cb(pct: float, msg: str) -> None:
            with TACTICAL_LOCK:
                if job_id in TACTICAL_JOBS:
                    TACTICAL_JOBS[job_id]["overall_pct"] = round(pct, 1)
                    TACTICAL_JOBS[job_id]["message"] = msg
                    TACTICAL_JOBS[job_id]["updated_at"] = time.time()

        try:
            preset_obj = get_match_preset(req.preset)
            analysis = analyze_match_for_tactical_db(
                video_path=req.video_path,
                fps=float(req.fps),
                quality=req.quality,
                preset=preset_obj,
                match_title=req.match_title,
                team_left_name=req.team_left_name,
                team_right_name=req.team_right_name,
                progress_cb=cb,
            )
            dossier = TACTICAL_DB.match_opponent_against_db(analysis, target_team_key=req.target_team_key)
            if req.save_to_db:
                TACTICAL_DB.save_match_analysis(analysis, is_opponent_scout=False)
            with TACTICAL_LOCK:
                TACTICAL_JOBS[job_id]["status"] = "done"
                TACTICAL_JOBS[job_id]["overall_pct"] = 100.0
                TACTICAL_JOBS[job_id]["message"] = "Scouting avversario completato!"
                TACTICAL_JOBS[job_id]["result"] = dossier
                TACTICAL_JOBS[job_id]["updated_at"] = time.time()
        except Exception as exc:
            with TACTICAL_LOCK:
                TACTICAL_JOBS[job_id]["status"] = "error"
                TACTICAL_JOBS[job_id]["error"] = str(exc)
                TACTICAL_JOBS[job_id]["message"] = f"Errore scouting: {exc}"
                TACTICAL_JOBS[job_id]["updated_at"] = time.time()

    threading.Thread(target=_worker, daemon=True).start()
    return TACTICAL_JOBS[job_id]


@app.post("/api/tactical/scout")
def tactical_scout_local(req: TacticalScoutRequest) -> dict[str, Any]:
    return _launch_scout_job(req)


@app.post("/api/tactical/scout-upload")
async def tactical_scout_upload(
    file: UploadFile = File(...),
    fps: float = Form(2.0),
    quality: str = Form("ultra"),
    preset: str = Form("auto"),
    match_title: str = Form(""),
    team_left_name: str = Form(""),
    team_right_name: str = Form(""),
    target_team_key: str = Form("auto"),
    save_to_db: bool = Form(True),
) -> dict[str, Any]:
    """Stream uploaded opponent video to disk and launch Tactical Undefendable-Spaces Scouting."""
    orig_name = Path(file.filename or f"opponent_{uuid.uuid4().hex[:6]}.mp4").name
    safe_name = "".join(c if (c.isalnum() or c in ".-_ ") else "_" for c in orig_name).strip()
    dest = UPLOAD_DIR / safe_name
    if dest.exists():
        dest = UPLOAD_DIR / f"{dest.stem}_{uuid.uuid4().hex[:4]}{dest.suffix}"
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    await file.close()
    req = TacticalScoutRequest(
        video_path=str(dest),
        fps=float(fps),
        quality=quality,
        preset=preset,
        match_title=match_title.strip() or dest.stem,
        team_left_name=team_left_name.strip() or None,
        team_right_name=team_right_name.strip() or None,
        target_team_key=target_team_key,
        save_to_db=bool(save_to_db),
    )
    return _launch_scout_job(req)


@app.get("/api/tactical/jobs/{job_id}")
def tactical_get_job(job_id: str) -> dict[str, Any]:
    with TACTICAL_LOCK:
        if job_id not in TACTICAL_JOBS:
            raise HTTPException(status_code=404, detail="Tactical job not found")
        return TACTICAL_JOBS[job_id]


# ==============================================================================
# SYNCED VIDEO + INTERACTIVE 2D TACTICAL BOARD & COACH BOOKMARKS API
# ==============================================================================

class BoardBookmarkRequest(BaseModel):
    time_sec: float
    title: str = ""
    notes: str = ""
    pawns: list[dict[str, Any]] = []
    drawings: list[dict[str, Any]] = []


@app.get("/api/tactical/matches")
def tactical_search_matches(
    q: str = Query(""),
    limit: int = Query(80, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    """Fast paginated search across 1,500+ indexed matches in the Tactical DB."""
    return TACTICAL_DB.search_matches(query=q, limit=limit, offset=offset)


@app.get("/api/tactical/board/{match_id}")
def tactical_get_board(match_id: str) -> dict[str, Any]:
    """Load the compact 2D Tactical Board synced trajectory stream + episodes + coach bookmarks + live insights & set-pieces."""
    board = TACTICAL_DB.load_match_board(match_id)
    if board is None:
        raise HTTPException(status_code=404, detail="Lavagna 2D non trovata per questa partita (estrai la Lavagna 2D per questa partita)")
    board["insights"] = build_tactical_insights(board)
    return board


@app.get("/api/tactical/board-from-bundle/{bundle_name}")
def tactical_board_from_bundle(bundle_name: str) -> dict[str, Any]:
    """Open any 3D Match3D reconstruction bundle directly in the Synced Video + 2D Interactive Tactical Board."""
    safe = Path(bundle_name).name
    target = RECON_DIR / safe
    if not target.exists() or target.suffix != ".json":
        raise HTTPException(status_code=404, detail="Bundle not found")
    # Fast path: if this bundle's video already has a saved 2D board in SQLite, load it directly!
    try:
        with open(target, "r", encoding="utf-8") as f:
            bmeta = json.load(f).get("meta", {})
        vpath = bmeta.get("video_path", "")
        if vpath:
            existing = TACTICAL_DB.find_match_by_video_path(vpath)
            if existing and existing.get("board_path") and Path(existing["board_path"]).exists():
                board = TACTICAL_DB.load_match_board(existing["match_id"])
                if board is not None:
                    board["insights"] = build_tactical_insights(board)
                    return board
    except Exception:
        pass
    an = analyze_bundle_for_tactical_db(str(target))
    mid = TACTICAL_DB.save_match_analysis(an, is_opponent_scout=False)
    board = TACTICAL_DB.load_match_board(mid)
    if board is None:
        raise HTTPException(status_code=500, detail="Could not build 2D board")
    board["insights"] = build_tactical_insights(board)
    return board


def _launch_extract_board2d_job(req: ExtractBoard2DRequest) -> dict[str, Any]:
    """Single-match 2D Tactical Board extractor: Player Tracking + Pro 25/50Hz Ball Tracking (City-Tottenham model) + Set-Pieces & Live Tactics (NO posture)."""
    vpath = Path(req.video_path).expanduser().resolve()
    if not vpath.exists():
        raise HTTPException(status_code=404, detail=f"Video non trovato: {vpath}")

    job_id = f"b2d_{uuid.uuid4().hex[:8]}"
    stop_ev = threading.Event()
    use_pro_ball = (req.ball_mode or "25hz").strip().lower() in ("25hz", "50hz")
    ball_hz = 50 if (req.ball_mode or "").strip().lower() == "50hz" else 25

    with TACTICAL_LOCK:
        TACTICAL_STOP_EVENTS[job_id] = stop_ev
        TACTICAL_JOBS[job_id] = {
            "job_id": job_id,
            "kind": "board2d",
            "status": "running",
            "video_path": str(vpath),
            "quality": req.quality,
            "fps": req.fps,
            "ball_mode": req.ball_mode,
            "overall_pct": 0.0,
            "message": f"Avvio estrazione Lavagna 2D ({req.quality.upper()} @ {req.fps}fps + Palla {req.ball_mode.upper()})...",
            "result": None,
            "error": None,
            "created_at": time.time(),
            "updated_at": time.time(),
        }

    def _worker() -> None:
        def set_prog(pct: float, msg: str) -> None:
            with TACTICAL_LOCK:
                if job_id in TACTICAL_JOBS:
                    TACTICAL_JOBS[job_id]["overall_pct"] = round(float(pct), 1)
                    TACTICAL_JOBS[job_id]["message"] = msg
                    TACTICAL_JOBS[job_id]["updated_at"] = time.time()

        try:
            preset_obj = get_match_preset(req.preset)
            p1_weight = 52.0 if use_pro_ball else 96.0
            an = analyze_match_tactivision(
                video_path=str(vpath),
                track_fps=None,  # Auto: 10 fps on Mac MPS / 25 fps on NVIDIA CUDA RTX
                export_board_fps=5.0,
                preset=preset_obj,
                match_title=req.match_title,
                team_left_name=req.team_left_name,
                team_right_name=req.team_right_name,
                start_sec=float(req.start_sec or 0.0),
                clip_duration_sec=float(req.duration_sec) if (req.duration_sec and float(req.duration_sec) > 0) else None,
                progress_cb=lambda p, m: set_prog((p / 100.0) * p1_weight, f"[1/2 TactiVision DINOv2+ByteTrack] {m}"),
                stop_event=stop_ev,
            )
            if stop_ev.is_set():
                raise InterruptedError("Estrazione fermata dall'utente.")
            if int(an.get("valid_tactical_frames", 0)) == 0:
                raise RuntimeError(
                    "Nessun frame di campo largo riconosciuto nella finestra scelta "
                    "(verifica che il secondo di inizio corrisponda a gioco vivo e non a pre-partita/intervallo)."
                )

            cached_ref_pitch = an.pop("_ref_pitch", None)
            cached_h_cache = an.pop("_homography_cache", None)
            match_id = TACTICAL_DB.save_match_analysis(an, is_opponent_scout=False)
            bp = TACTICAL_DB.boards_dir / f"{match_id}.json.gz"
            ball_metrics = None

            if use_pro_ball and bp.exists():
                import cv2 as _cv2
                _c = _cv2.VideoCapture(str(vpath))
                _src_fps = float(_c.get(_cv2.CAP_PROP_FPS) or 25.0)
                _c.release()
                _stride = max(1, int(round(_src_fps / float(ball_hz))))
                clip_dur = (
                    float(req.duration_sec)
                    if (req.duration_sec and float(req.duration_sec) > 0)
                    else max(1.0, float(an.get("duration_sec", 60.0)) - float(req.start_sec or 0.0))
                )
                set_prog(p1_weight + 1.0, f"[2/2 Pallone {ball_hz}Hz Pro — ProBall 3-Frame + Viterbi] Avvio tracking...")
                b_res = track_ball_50hz_clip(
                    video_path=str(vpath),
                    start_sec=float(req.start_sec or 0.0),
                    duration_sec=clip_dur,
                    board_path=bp,
                    lockon_stride=_stride,
                    progress_cb=lambda p, m: set_prog(p1_weight + (p / 100.0) * (96.0 - p1_weight), f"[2/2 Pallone {ball_hz}Hz] {m}"),
                    stop_event=stop_ev,
                    ref_pitch=cached_ref_pitch,
                    shared_homographies=cached_h_cache,
                )
                if stop_ev.is_set():
                    raise InterruptedError("Estrazione fermata dall'utente.")
                merge_50hz_ball_into_board(bp, b_res, export_hz=25.0)
                ball_metrics = b_res.get("metrics")

            set_prog(98.0, "Calcolo Suggerimenti Tattici Live & Focus Palle Inattive...")
            bd_final = TACTICAL_DB.load_match_board(match_id) or {}
            ins = build_tactical_insights(bd_final)
            with TACTICAL_LOCK:
                TACTICAL_JOBS[job_id]["status"] = "done"
                TACTICAL_JOBS[job_id]["overall_pct"] = 100.0
                TACTICAL_JOBS[job_id]["message"] = "Lavagna 2D + Palla Pro + Palle Inattive pronte!"
                TACTICAL_JOBS[job_id]["result"] = {
                    "match_id": match_id,
                    "match_title": an.get("match_title"),
                    "valid_frames": an.get("valid_tactical_frames", 0),
                    "episodes": len(an.get("attack_episodes", [])),
                    "set_pieces_count": len(ins.get("set_pieces", [])),
                    "set_piece_counts": ins.get("summary", {}).get("set_piece_counts", {}),
                    "ball_mode": req.ball_mode,
                    "ball_metrics": ball_metrics,
                }
                TACTICAL_JOBS[job_id]["updated_at"] = time.time()
        except InterruptedError as exc:
            with TACTICAL_LOCK:
                TACTICAL_JOBS[job_id]["status"] = "cancelled"
                TACTICAL_JOBS[job_id]["message"] = str(exc)
                TACTICAL_JOBS[job_id]["updated_at"] = time.time()
        except Exception as exc:
            with TACTICAL_LOCK:
                TACTICAL_JOBS[job_id]["status"] = "error"
                TACTICAL_JOBS[job_id]["error"] = str(exc)
                TACTICAL_JOBS[job_id]["message"] = f"Errore estrazione Lavagna 2D: {exc}"
                TACTICAL_JOBS[job_id]["updated_at"] = time.time()

    threading.Thread(target=_worker, daemon=True).start()
    return TACTICAL_JOBS[job_id]


@app.post("/api/tactical/extract-board2d")
def tactical_extract_board2d(req: ExtractBoard2DRequest) -> dict[str, Any]:
    return _launch_extract_board2d_job(req)


@app.post("/api/tactical/extract-board2d-upload")
async def tactical_extract_board2d_upload(
    file: UploadFile = File(...),
    quality: str = Form("high"),
    fps: float = Form(2.0),
    ball_mode: str = Form("25hz"),
    preset: str = Form("auto"),
    start_sec: float = Form(0.0),
    duration_sec: float = Form(0.0),
    match_title: str = Form(""),
    team_left_name: str = Form(""),
    team_right_name: str = Form(""),
) -> dict[str, Any]:
    orig_name = Path(file.filename or f"match_{uuid.uuid4().hex[:6]}.mp4").name
    safe_name = "".join(c if (c.isalnum() or c in ".-_ ") else "_" for c in orig_name).strip()
    dest = UPLOAD_DIR / safe_name
    if dest.exists():
        dest = UPLOAD_DIR / f"{dest.stem}_{uuid.uuid4().hex[:4]}{dest.suffix}"
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    await file.close()
    return _launch_extract_board2d_job(
        ExtractBoard2DRequest(
            video_path=str(dest),
            quality=quality,
            fps=float(fps),
            ball_mode=ball_mode,
            preset=preset,
            start_sec=float(start_sec or 0.0),
            duration_sec=float(duration_sec) if (duration_sec and float(duration_sec) > 0) else None,
            match_title=match_title.strip() or dest.stem,
            team_left_name=team_left_name.strip() or None,
            team_right_name=team_right_name.strip() or None,
        )
    )


@app.post("/api/tactical/board/{match_id}/bookmarks")
def tactical_save_bookmark(match_id: str, req: BoardBookmarkRequest) -> dict[str, Any]:
    """Persist a coach's paused tactical board situation (moved pawns + drawings) into SQLite."""
    return TACTICAL_DB.save_board_bookmark(
        match_id=match_id,
        time_sec=req.time_sec,
        title=req.title,
        notes=req.notes,
        pawns=req.pawns,
        drawings=req.drawings,
    )


@app.delete("/api/tactical/bookmarks/{bookmark_id}")
def tactical_delete_bookmark(bookmark_id: str) -> dict[str, Any]:
    ok = TACTICAL_DB.delete_board_bookmark(bookmark_id)
    return {"deleted": ok, "bookmark_id": bookmark_id}


@app.get("/api/tactical/coach-dashboard")
def tactical_coach_dashboard(match_id: str | None = Query(None)) -> dict[str, Any]:
    """Executive Coach Dashboard: Formation x Undefendable-Zone Vulnerability Matrix +
    Player Body Orientation, Blind-Side Exposure & Athletic Posture Analytics."""
    import sqlite3

    con = sqlite3.connect(str(TACTICAL_DB.db_path))
    con.row_factory = sqlite3.Row
    matches = [
        dict(r)
        for r in con.execute(
            "SELECT match_id, match_title, video_name, team_left, team_right, duration_sec, board_path FROM matches WHERE status='done' ORDER BY created_at DESC"
        )
    ]
    episodes = [
        dict(r)
        for r in con.execute(
            "SELECT def_formation, block_height, zone_id, zone_name, severity, breakthrough_type FROM attack_episodes"
        )
    ]
    con.close()

    matrix: dict[str, dict[str, Any]] = {}
    for ep in episodes:
        fm = str(ep.get("def_formation") or "OTHER")
        blk = str(ep.get("block_height") or "")
        key = f"{fm} • {blk}" if blk else fm
        m = matrix.setdefault(key, {"key": key, "formation": fm, "block": blk, "episodes": 0, "sev_sum": 0.0, "zones": {}})
        m["episodes"] += 1
        m["sev_sum"] += float(ep.get("severity") or 0.0)
        zlbl = str(ep.get("zone_name") or ep.get("zone_id") or "Altra Zona")
        m["zones"][zlbl] = m["zones"].get(zlbl, 0) + 1

    matrix_rows = []
    for v in sorted(matrix.values(), key=lambda x: -x["episodes"])[:12]:
        top_z = sorted(v["zones"].items(), key=lambda kv: -kv[1])[:3]
        matrix_rows.append(
            {
                "structure": v["key"],
                "formation": v["formation"],
                "block": v["block"],
                "episodes": v["episodes"],
                "avg_severity": round(v["sev_sum"] / max(1, v["episodes"]), 2),
                "top_zones": [
                    {"zone": zn, "count": cnt, "pct": round(100.0 * cnt / max(1, v["episodes"]), 1)}
                    for zn, cnt in top_z
                ],
            }
        )

    sel_mid = match_id
    if not sel_mid:
        for m in matches:
            if m.get("board_path") and Path(m["board_path"]).exists():
                sel_mid = m["match_id"]
                break

    pose_summary = None
    sel_match_info = None
    if sel_mid:
        for m in matches:
            if m["match_id"] == sel_mid:
                sel_match_info = m
                break
        bp = TACTICAL_DB.boards_dir / f"{sel_mid}.json.gz"
        if bp.exists():
            bd = TACTICAL_DB.load_match_board(sel_mid)
            if bd is not None:
                if not bd.get("pose_summary"):
                    pose_summary = enrich_board_with_kinematic_and_pose_orientation(bp)
                else:
                    pose_summary = bd["pose_summary"]

    return {
        "matches_count": len(matches),
        "episodes_count": len(episodes),
        "matches": [
            {"match_id": m["match_id"], "title": m.get("match_title") or m.get("video_name")}
            for m in matches[:100]
        ],
        "selected_match_id": sel_mid,
        "selected_match": sel_match_info,
        "vulnerability_matrix": matrix_rows,
        "pose_summary": pose_summary,
    }


@app.post("/api/tactical/export-undefendable-dataset")
def tactical_export_undefendable_dataset() -> dict[str, Any]:
    """One-click export of the SQLite Tactical Knowledge Base to ML CSV/NPZ/ZIP for Colab."""
    out_dir = BASE_DIR / "colab_training" / "undefendable_dataset"
    res = export_undefendable_spaces_dataset(db_path=TACTICAL_DB.db_path, output_dir=out_dir, make_zip=True)
    return {k: v for k, v in res.items() if k != "coach_matrix"}


# ==============================================================================
# OMNIPITCH END-TO-END SINGLE-MODEL LIVE TEST API
# ==============================================================================

OMNIPITCH_OUT_DIR = BASE_DIR / "tactical_db" / "screenshots"


class OmniPitchTestRequest(BaseModel):
    video_path: str
    start_sec: float = 60.0
    duration_sec: float = 12.0
    fps: float = 25.0
    player_conf: float = 0.26
    ball_conf: float = 0.16


@app.get("/api/omnipitch/status")
def omnipitch_status() -> dict[str, Any]:
    wp = DEFAULT_OMNIPITCH_MODEL
    if not wp.exists():
        for cand in (
            BASE_DIR / "match3d" / "models" / "omnipitch_yolo11_pose.pt",
            BASE_DIR / "match3d" / "models" / "omnipitch_yolo11s_pose.pt",
        ):
            if cand.exists():
                wp = cand
                break
    return {
        "ready": wp.exists(),
        "weights_name": wp.name if wp.exists() else None,
        "weights_mb": round(wp.stat().st_size / (1024 * 1024), 2) if wp.exists() else 0.0,
    }


def _launch_omnipitch_job(req: OmniPitchTestRequest) -> dict[str, Any]:
    vpath = Path(req.video_path).expanduser().resolve()
    if not vpath.exists():
        raise HTTPException(status_code=404, detail=f"Video non trovato: {vpath}")
    OMNIPITCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    job_id = f"op_{uuid.uuid4().hex[:8]}"
    vid_name = f"omnipitch_{job_id}.mp4"
    grid_name = f"omnipitch_{job_id}_grid.jpg"
    out_vid = OMNIPITCH_OUT_DIR / vid_name
    out_grid = OMNIPITCH_OUT_DIR / grid_name

    with TACTICAL_LOCK:
        TACTICAL_JOBS[job_id] = {
            "job_id": job_id,
            "kind": "omnipitch",
            "status": "running",
            "video_path": str(vpath),
            "overall_pct": 0.0,
            "message": f"Avvio OmniPitch End-to-End su {vpath.name}...",
            "result": None,
            "error": None,
            "created_at": time.time(),
            "updated_at": time.time(),
        }

    def _worker() -> None:
        def cb(pct: float, msg: str) -> None:
            with TACTICAL_LOCK:
                if job_id in TACTICAL_JOBS:
                    TACTICAL_JOBS[job_id]["overall_pct"] = round(pct, 1)
                    TACTICAL_JOBS[job_id]["message"] = msg
                    TACTICAL_JOBS[job_id]["updated_at"] = time.time()

        def is_cancelled() -> bool:
            with TACTICAL_LOCK:
                return bool(TACTICAL_JOBS.get(job_id, {}).get("cancel_requested", False))

        try:
            res = run_omnipitch_benchmark(
                video_path=vpath,
                start_sec=float(req.start_sec),
                duration_sec=float(req.duration_sec),
                target_fps=float(req.fps),
                output_video=out_vid,
                output_grid=out_grid,
                banner_title=f"OmniPitch E2E ({vpath.stem[:24]})",
                player_conf=float(req.player_conf),
                ball_conf=float(req.ball_conf),
                progress_cb=cb,
                cancel_cb=is_cancelled,
            )
            if res.get("cancelled"):
                with TACTICAL_LOCK:
                    TACTICAL_JOBS[job_id]["status"] = "cancelled"
                    TACTICAL_JOBS[job_id]["message"] = f"Analisi fermata dall'utente ({res.get('frames_processed', 0)} frame elaborati)."
                    TACTICAL_JOBS[job_id]["updated_at"] = time.time()
                return
            res["video_url"] = f"/api/omnipitch/media/{vid_name}"
            res["grid_url"] = f"/api/omnipitch/media/{grid_name}"
            with TACTICAL_LOCK:
                TACTICAL_JOBS[job_id]["status"] = "done"
                TACTICAL_JOBS[job_id]["overall_pct"] = 100.0
                TACTICAL_JOBS[job_id]["message"] = "Test OmniPitch End-to-End completato!"
                TACTICAL_JOBS[job_id]["result"] = res
                TACTICAL_JOBS[job_id]["updated_at"] = time.time()
        except Exception as exc:
            with TACTICAL_LOCK:
                TACTICAL_JOBS[job_id]["status"] = "error"
                TACTICAL_JOBS[job_id]["error"] = str(exc)
                TACTICAL_JOBS[job_id]["message"] = f"Errore OmniPitch: {exc}"
                TACTICAL_JOBS[job_id]["updated_at"] = time.time()

    threading.Thread(target=_worker, daemon=True).start()
    return TACTICAL_JOBS[job_id]


@app.post("/api/omnipitch/test")
def omnipitch_test_local(req: OmniPitchTestRequest) -> dict[str, Any]:
    return _launch_omnipitch_job(req)


@app.post("/api/omnipitch/upload")
async def omnipitch_test_upload(
    file: UploadFile = File(...),
    start_sec: float = Form(60.0),
    duration_sec: float = Form(12.0),
    fps: float = Form(25.0),
) -> dict[str, Any]:
    orig_name = Path(file.filename or f"match_{uuid.uuid4().hex[:6]}.mp4").name
    safe_name = "".join(c if (c.isalnum() or c in ".-_ ") else "_" for c in orig_name).strip()
    dest = UPLOAD_DIR / safe_name
    if dest.exists():
        dest = UPLOAD_DIR / f"{dest.stem}_{uuid.uuid4().hex[:4]}{dest.suffix}"
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    await file.close()
    return _launch_omnipitch_job(
        OmniPitchTestRequest(
            video_path=str(dest),
            start_sec=float(start_sec),
            duration_sec=float(duration_sec),
            fps=float(fps),
        )
    )


@app.post("/api/tactical/jobs/{job_id}/cancel")
def tactical_cancel_job(job_id: str) -> dict[str, Any]:
    with TACTICAL_LOCK:
        if job_id not in TACTICAL_JOBS:
            raise HTTPException(status_code=404, detail="Job not found")
        TACTICAL_JOBS[job_id]["cancel_requested"] = True
        TACTICAL_JOBS[job_id]["message"] = "Arresto in corso..."
        TACTICAL_JOBS[job_id]["updated_at"] = time.time()
        ev = TACTICAL_STOP_EVENTS.get(job_id)
        if ev is not None:
            ev.set()
        return TACTICAL_JOBS[job_id]


@app.get("/api/omnipitch/media/{filename}")
def omnipitch_media(filename: str):
    safe = Path(filename).name
    target = (OMNIPITCH_OUT_DIR / safe).resolve()
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Media non trovato")
    media_type = "video/mp4" if target.suffix.lower() == ".mp4" else "image/jpeg"
    return FileResponse(str(target), media_type=media_type)
