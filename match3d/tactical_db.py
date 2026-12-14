"""Local zero-API SQLite Tactical Knowledge Base for 'Zone Indifendibili' (Undefendable Spaces) & Resumable Batch Indexing.

Persists after EVERY match so long multi-match folder scans can be paused, resumed, or queried live
without ever losing processed tactical intelligence.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "tactical_db" / "tactical_knowledge.sqlite"


def _file_fingerprint(video_path: str) -> str:
    """Fast, stable fingerprint of a match video (path stem + size + first/last 64KB)."""
    p = Path(video_path).resolve()
    h = hashlib.sha1()
    h.update(p.name.encode("utf-8", errors="ignore"))
    if p.exists():
        sz = p.stat().st_size
        h.update(str(sz).encode("ascii"))
        try:
            with open(p, "rb") as f:
                h.update(f.read(65536))
                if sz > 131072:
                    f.seek(sz - 65536)
                    h.update(f.read(65536))
        except OSError:
            pass
    return h.hexdigest()[:20]


class TacticalKnowledgeDB:
    """Thread-safe local SQLite store for tactical structures, undefendable maps, attack episodes, and batch cursors."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.boards_dir = self.db_path.parent / "boards"
        self.boards_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS batch_runs (
                    batch_id TEXT PRIMARY KEY,
                    folder_path TEXT NOT NULL,
                    fps REAL NOT NULL,
                    total_videos INTEGER NOT NULL,
                    current_index INTEGER NOT NULL DEFAULT 0,
                    completed_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'running',
                    video_list_json TEXT NOT NULL,
                    last_message TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS matches (
                    match_id TEXT PRIMARY KEY,
                    video_hash TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    match_title TEXT NOT NULL,
                    team_left TEXT NOT NULL,
                    team_right TEXT NOT NULL,
                    team_left_hex TEXT DEFAULT '#6CABDD',
                    team_right_hex TEXT DEFAULT '#F8FAFC',
                    fps REAL NOT NULL,
                    duration_sec REAL DEFAULT 0.0,
                    frames_sampled INTEGER DEFAULT 0,
                    valid_tactical_frames INTEGER DEFAULT 0,
                    scene_cuts INTEGER DEFAULT 0,
                    processing_sec REAL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'done',
                    error_msg TEXT DEFAULT '',
                    batch_id TEXT DEFAULT NULL,
                    batch_index INTEGER DEFAULT NULL,
                    is_opponent_scout INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    finished_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_matches_hash ON matches(video_hash);
                CREATE INDEX IF NOT EXISTS idx_matches_batch ON matches(batch_id, batch_index);

                CREATE TABLE IF NOT EXISTS structure_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id TEXT NOT NULL,
                    def_team TEXT NOT NULL,
                    def_team_key TEXT NOT NULL,
                    def_formation TEXT NOT NULL,
                    block_height TEXT NOT NULL,
                    frames_count INTEGER NOT NULL,
                    pct_of_defending REAL NOT NULL,
                    avg_backline_x REAL NOT NULL,
                    avg_midline_x REAL NOT NULL,
                    avg_frontline_x REAL NOT NULL,
                    avg_block_length REAL NOT NULL,
                    avg_block_width REAL NOT NULL,
                    avg_gap_def_mid REAL NOT NULL,
                    avg_gap_mid_att REAL NOT NULL,
                    avg_undefendable_peak REAL NOT NULL,
                    undefendable_grid_json TEXT NOT NULL,
                    rel_undefendable_grid_json TEXT NOT NULL,
                    avg_def_shape_json TEXT NOT NULL,
                    top_zones_json TEXT NOT NULL,
                    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_struct_form ON structure_profiles(def_formation, block_height);
                CREATE INDEX IF NOT EXISTS idx_struct_match ON structure_profiles(match_id);

                CREATE TABLE IF NOT EXISTS attack_episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    def_team TEXT NOT NULL,
                    att_team TEXT NOT NULL,
                    def_formation TEXT NOT NULL,
                    block_height TEXT NOT NULL,
                    att_formation TEXT NOT NULL,
                    ball_lane TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    breakthrough_type TEXT NOT NULL,
                    severity REAL NOT NULL,
                    undefendable_score REAL NOT NULL,
                    origin_x REAL NOT NULL,
                    origin_y REAL NOT NULL,
                    target_x REAL NOT NULL,
                    target_y REAL NOT NULL,
                    t_start REAL NOT NULL,
                    t_end REAL NOT NULL,
                    description TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_ep_form ON attack_episodes(def_formation, block_height);
                CREATE INDEX IF NOT EXISTS idx_ep_zone ON attack_episodes(zone_id);
                CREATE INDEX IF NOT EXISTS idx_ep_match ON attack_episodes(match_id);

                CREATE TABLE IF NOT EXISTS saved_boards (
                    bookmark_id TEXT PRIMARY KEY,
                    match_id TEXT NOT NULL,
                    time_sec REAL NOT NULL,
                    title TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    pawns_json TEXT NOT NULL,
                    drawings_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sb_match ON saved_boards(match_id);
                """
            )
            # Safe migration: add board_path column to matches if upgrading existing DB
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(matches)").fetchall()}
            if "board_path" not in cols:
                conn.execute("ALTER TABLE matches ADD COLUMN board_path TEXT DEFAULT ''")

    # ------------------------------------------------------------------
    # Resumable Batch Cursor Management
    # ------------------------------------------------------------------
    def create_or_resume_batch(
        self,
        folder_path: str,
        video_paths: list[str],
        fps: float,
        resume_batch_id: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            if resume_batch_id:
                row = conn.execute("SELECT * FROM batch_runs WHERE batch_id = ?", (resume_batch_id,)).fetchone()
                if row:
                    conn.execute(
                        "UPDATE batch_runs SET status = 'running', updated_at = ? WHERE batch_id = ?",
                        (now, resume_batch_id),
                    )
                    return dict(row)

            # Check if an unfinished batch already exists for the exact same folder & fps
            existing = conn.execute(
                "SELECT * FROM batch_runs WHERE folder_path = ? AND status IN ('paused', 'running', 'interrupted') ORDER BY updated_at DESC LIMIT 1",
                (folder_path,),
            ).fetchone()
            if existing:
                b_id = existing["batch_id"]
                conn.execute(
                    "UPDATE batch_runs SET status = 'running', fps = ?, video_list_json = ?, total_videos = ?, updated_at = ? WHERE batch_id = ?",
                    (fps, json.dumps(video_paths), len(video_paths), now, b_id),
                )
                row = conn.execute("SELECT * FROM batch_runs WHERE batch_id = ?", (b_id,)).fetchone()
                return dict(row)

            b_id = f"batch_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO batch_runs (batch_id, folder_path, fps, total_videos, current_index, completed_count, failed_count, status, video_list_json, last_message, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, 0, 0, 'running', ?, 'Batch initialized', ?, ?)
                """,
                (b_id, folder_path, float(fps), len(video_paths), json.dumps(video_paths), now, now),
            )
            row = conn.execute("SELECT * FROM batch_runs WHERE batch_id = ?", (b_id,)).fetchone()
            return dict(row)

    def update_batch_progress(
        self,
        batch_id: str,
        current_index: int,
        completed_count: int,
        failed_count: int,
        status: str = "running",
        last_message: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE batch_runs
                SET current_index = ?, completed_count = ?, failed_count = ?, status = ?, last_message = ?, updated_at = ?
                WHERE batch_id = ?
                """,
                (current_index, completed_count, failed_count, status, last_message, time.time(), batch_id),
            )

    def get_batch_runs(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM batch_runs ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["video_list"] = json.loads(d.pop("video_list_json", "[]"))
                out.append(d)
            return out

    def get_done_video_hashes(self, min_fps: float = 0.0) -> set[str]:
        """Return fingerprints of videos already successfully indexed (at >= min_fps) for instant crash-safe resume."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT video_hash FROM matches WHERE status = 'done' AND is_opponent_scout = 0 AND fps >= ?",
                (min_fps - 1e-3,),
            ).fetchall()
            return {r["video_hash"] for r in rows}

    # ------------------------------------------------------------------
    # Save / Replace a Full Match Analysis Atomically
    # ------------------------------------------------------------------
    def save_match_analysis(
        self,
        analysis: dict[str, Any],
        batch_id: str | None = None,
        batch_index: int | None = None,
        is_opponent_scout: bool = False,
    ) -> str:
        """Persist one match's tactical profiles and mined attack episodes atomically into SQLite."""
        vpath = str(Path(analysis["video_path"]).resolve())
        vhash = _file_fingerprint(vpath)
        now = time.time()

        with self._connect() as conn:
            # Replace any prior non-scout entry for the same video hash, reusing its match_id
            # so coach saved_boards bookmarks are preserved and no orphan .json.gz files pile up.
            reused_match_id: str | None = None
            if not is_opponent_scout:
                prev = conn.execute(
                    "SELECT match_id, board_path FROM matches WHERE video_hash = ? AND is_opponent_scout = 0",
                    (vhash,),
                ).fetchall()
                for pr in prev:
                    if reused_match_id is None:
                        reused_match_id = pr["match_id"]
                    else:
                        old_bp = pr["board_path"]
                        if old_bp and Path(old_bp).exists():
                            try:
                                Path(old_bp).unlink()
                            except OSError:
                                pass
                    conn.execute("DELETE FROM attack_episodes WHERE match_id = ?", (pr["match_id"],))
                    conn.execute("DELETE FROM structure_profiles WHERE match_id = ?", (pr["match_id"],))
                    conn.execute("DELETE FROM matches WHERE match_id = ?", (pr["match_id"],))

            match_id = analysis.get("match_id") or reused_match_id or f"m_{uuid.uuid4().hex[:10]}"
            board_path_str = ""
            if analysis.get("board_2d"):
                bp = self.boards_dir / f"{match_id}.json.gz"
                with gzip.open(bp, "wt", encoding="utf-8", compresslevel=5) as gz:
                    json.dump(analysis["board_2d"], gz, separators=(",", ":"))
                board_path_str = str(bp)

            conn.execute(
                """
                INSERT INTO matches (
                    match_id, video_hash, video_path, video_name, match_title,
                    team_left, team_right, team_left_hex, team_right_hex,
                    fps, duration_sec, frames_sampled, valid_tactical_frames, scene_cuts,
                    processing_sec, status, error_msg, batch_id, batch_index, is_opponent_scout,
                    board_path, created_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'done', '', ?, ?, ?, ?, ?, ?)
                """,
                (
                    match_id,
                    vhash,
                    vpath,
                    Path(vpath).name,
                    analysis.get("match_title", Path(vpath).stem),
                    analysis.get("team_left", "Home Team"),
                    analysis.get("team_right", "Away Team"),
                    analysis.get("team_left_hex", "#6CABDD"),
                    analysis.get("team_right_hex", "#F8FAFC"),
                    float(analysis.get("fps", 1.0)),
                    float(analysis.get("duration_sec", 0.0)),
                    int(analysis.get("frames_sampled", 0)),
                    int(analysis.get("valid_tactical_frames", 0)),
                    int(analysis.get("scene_cuts", 0)),
                    float(analysis.get("processing_sec", 0.0)),
                    batch_id,
                    batch_index,
                    1 if is_opponent_scout else 0,
                    board_path_str,
                    now,
                    now,
                ),
            )

            for prof in analysis.get("structure_profiles", []):
                conn.execute(
                    """
                    INSERT INTO structure_profiles (
                        match_id, def_team, def_team_key, def_formation, block_height,
                        frames_count, pct_of_defending,
                        avg_backline_x, avg_midline_x, avg_frontline_x,
                        avg_block_length, avg_block_width, avg_gap_def_mid, avg_gap_mid_att,
                        avg_undefendable_peak, undefendable_grid_json, rel_undefendable_grid_json,
                        avg_def_shape_json, top_zones_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        match_id,
                        prof["def_team"],
                        prof["def_team_key"],
                        prof["def_formation"],
                        prof["block_height"],
                        int(prof["frames_count"]),
                        float(prof["pct_of_defending"]),
                        float(prof["avg_backline_x"]),
                        float(prof["avg_midline_x"]),
                        float(prof["avg_frontline_x"]),
                        float(prof["avg_block_length"]),
                        float(prof["avg_block_width"]),
                        float(prof["avg_gap_def_mid"]),
                        float(prof["avg_gap_mid_att"]),
                        float(prof["avg_undefendable_peak"]),
                        json.dumps(prof["undefendable_grid"]),
                        json.dumps(prof["rel_undefendable_grid"]),
                        json.dumps(prof["avg_def_shape"]),
                        json.dumps(prof["top_zones"]),
                    ),
                )

            for ep in analysis.get("attack_episodes", []):
                conn.execute(
                    """
                    INSERT INTO attack_episodes (
                        match_id, video_path, def_team, att_team,
                        def_formation, block_height, att_formation, ball_lane,
                        zone_id, zone_name, breakthrough_type, severity, undefendable_score,
                        origin_x, origin_y, target_x, target_y, t_start, t_end,
                        description, snapshot_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        match_id,
                        vpath,
                        ep["def_team"],
                        ep["att_team"],
                        ep["def_formation"],
                        ep["block_height"],
                        ep["att_formation"],
                        ep["ball_lane"],
                        ep["zone_id"],
                        ep["zone_name"],
                        ep["breakthrough_type"],
                        float(ep["severity"]),
                        float(ep["undefendable_score"]),
                        float(ep["origin_x"]),
                        float(ep["origin_y"]),
                        float(ep["target_x"]),
                        float(ep["target_y"]),
                        float(ep["t_start"]),
                        float(ep["t_end"]),
                        ep["description"],
                        json.dumps(ep["snapshot"]),
                    ),
                )
        return match_id

    def record_match_error(
        self,
        video_path: str,
        fps: float,
        error_msg: str,
        batch_id: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        vpath = str(Path(video_path).resolve())
        vhash = _file_fingerprint(vpath)
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO matches (
                    match_id, video_hash, video_path, video_name, match_title,
                    team_left, team_right, fps, status, error_msg, batch_id, batch_index,
                    created_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, 'Home', 'Away', ?, 'error', ?, ?, ?, ?, ?)
                """,
                (
                    f"err_{uuid.uuid4().hex[:10]}",
                    vhash,
                    vpath,
                    Path(vpath).name,
                    Path(vpath).stem,
                    float(fps),
                    error_msg[:500],
                    batch_id,
                    batch_index,
                    now,
                    now,
                ),
            )

    # ------------------------------------------------------------------
    # Knowledge Base Queries & Playbook Aggregation
    # ------------------------------------------------------------------
    def get_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            m_row = conn.execute(
                """
                SELECT COUNT(*) AS n_matches,
                       COALESCE(SUM(valid_tactical_frames), 0) AS n_frames,
                       COALESCE(SUM(duration_sec), 0.0) AS total_sec
                FROM matches WHERE status = 'done' AND is_opponent_scout = 0
                """
            ).fetchone()
            ep_row = conn.execute(
                """
                SELECT COUNT(*) AS n_episodes
                FROM attack_episodes ae
                JOIN matches m ON m.match_id = ae.match_id
                WHERE m.status = 'done' AND m.is_opponent_scout = 0
                """
            ).fetchone()
            f_rows = conn.execute(
                """
                SELECT sp.def_formation, sp.block_height,
                       SUM(sp.frames_count) AS total_frames,
                       COUNT(DISTINCT sp.match_id) AS n_matches,
                       AVG(sp.avg_backline_x) AS avg_backline_x,
                       AVG(sp.avg_gap_def_mid) AS avg_gap_def_mid,
                       AVG(sp.avg_block_width) AS avg_block_width,
                       AVG(sp.avg_undefendable_peak) AS avg_peak
                FROM structure_profiles sp
                JOIN matches m ON m.match_id = sp.match_id
                WHERE m.status = 'done' AND m.is_opponent_scout = 0
                GROUP BY sp.def_formation, sp.block_height
                ORDER BY total_frames DESC
                """
            ).fetchall()

            # Count episodes per (def_formation, block_height)
            ep_counts = {}
            for r in conn.execute(
                """
                SELECT ae.def_formation, ae.block_height, COUNT(*) AS cnt
                FROM attack_episodes ae
                JOIN matches m ON m.match_id = ae.match_id
                WHERE m.status = 'done' AND m.is_opponent_scout = 0
                GROUP BY ae.def_formation, ae.block_height
                """
            ).fetchall():
                ep_counts[(r["def_formation"], r["block_height"])] = int(r["cnt"])

            structures = []
            for r in f_rows:
                key = (r["def_formation"], r["block_height"])
                structures.append(
                    {
                        "def_formation": r["def_formation"],
                        "block_height": r["block_height"],
                        "total_frames": int(r["total_frames"]),
                        "n_matches": int(r["n_matches"]),
                        "n_episodes": ep_counts.get(key, 0),
                        "avg_backline_x": round(float(r["avg_backline_x"]), 1),
                        "avg_gap_def_mid": round(float(r["avg_gap_def_mid"]), 1),
                        "avg_block_width": round(float(r["avg_block_width"]), 1),
                        "avg_undefendable_peak": round(float(r["avg_peak"]), 3),
                    }
                )

            matches = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM matches ORDER BY finished_at DESC LIMIT 120"
                ).fetchall()
            ]
            batches = self.get_batch_runs(limit=10)

            return {
                "n_matches": int(m_row["n_matches"]),
                "n_tactical_frames": int(m_row["n_frames"]),
                "total_minutes_indexed": round(float(m_row["total_sec"]) / 60.0, 1),
                "n_episodes": int(ep_row["n_episodes"]),
                "n_structures": len(structures),
                "structures": structures,
                "matches": matches,
                "batches": batches,
            }

    # ------------------------------------------------------------------
    # 2D Synced Tactical Board & Coach Saved Situations (for 1500+ matches!)
    # ------------------------------------------------------------------
    def find_match_by_video_path(self, video_path: str) -> dict[str, Any] | None:
        """Look up an already-indexed non-scout match by video fingerprint."""
        vpath = str(Path(video_path).resolve())
        vhash = _file_fingerprint(vpath)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM matches WHERE video_hash = ? AND is_opponent_scout = 0 ORDER BY finished_at DESC LIMIT 1",
                (vhash,),
            ).fetchone()
            return dict(row) if row else None

    def is_video_path_indexed(self, video_path: str) -> bool:
        """O(1) check whether a video path exists anywhere in the Tactical DB (supports 1,500+ external HDD matches)."""
        target = str(Path(video_path).expanduser().resolve())
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM matches WHERE video_path = ? OR video_path = ? LIMIT 1",
                (target, video_path),
            ).fetchone()
            return row is not None

    def search_matches(self, query: str = "", limit: int = 80, offset: int = 0) -> dict[str, Any]:
        """Paginated search across up to thousands of indexed matches."""
        q = f"%{query.strip()}%"
        with self._connect() as conn:
            if query.strip():
                total = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM matches WHERE match_title LIKE ? OR video_name LIKE ? OR team_left LIKE ? OR team_right LIKE ?",
                        (q, q, q, q),
                    ).fetchone()[0]
                )
                rows = conn.execute(
                    """
                    SELECT * FROM matches
                    WHERE match_title LIKE ? OR video_name LIKE ? OR team_left LIKE ? OR team_right LIKE ?
                    ORDER BY finished_at DESC LIMIT ? OFFSET ?
                    """,
                    (q, q, q, q, limit, offset),
                ).fetchall()
            else:
                total = int(conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0])
                rows = conn.execute(
                    "SELECT * FROM matches ORDER BY finished_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            return {"total": total, "matches": [dict(r) for r in rows]}

    def load_match_board(self, match_id: str) -> dict[str, Any] | None:
        """Load the compact gzipped 2D Tactical Board trajectory stream for a single match."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM matches WHERE match_id = ?", (match_id,)).fetchone()
            if not row:
                return None
            bp_str = row["board_path"] or ""
            bp = Path(bp_str) if bp_str else (self.boards_dir / f"{match_id}.json.gz")
            if not bp.exists():
                return None
            with gzip.open(bp, "rt", encoding="utf-8") as gz:
                board = json.load(gz)
            # Attach saved coach bookmarks & match episodes for instant timeline markers
            eps = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, t_start, t_end, zone_name, breakthrough_type, def_formation, block_height, severity, description FROM attack_episodes WHERE match_id = ? ORDER BY t_start ASC",
                    (match_id,),
                ).fetchall()
            ]
            bms = self.list_board_bookmarks(match_id)
            board["match_id"] = match_id
            board["episodes"] = eps
            board["bookmarks"] = bms
            return board

    def save_board_bookmark(
        self,
        match_id: str,
        time_sec: float,
        title: str,
        notes: str,
        pawns: list[dict[str, Any]],
        drawings: list[dict[str, Any]],
    ) -> dict[str, Any]:
        bid = f"bm_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO saved_boards (bookmark_id, match_id, time_sec, title, notes, pawns_json, drawings_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (bid, match_id, float(time_sec), title.strip() or f"Situazione {time_sec:.1f}s", notes.strip(), json.dumps(pawns), json.dumps(drawings), now),
            )
            row = conn.execute("SELECT * FROM saved_boards WHERE bookmark_id = ?", (bid,)).fetchone()
            d = dict(row)
            d["pawns"] = json.loads(d.pop("pawns_json"))
            d["drawings"] = json.loads(d.pop("drawings_json"))
            return d

    def list_board_bookmarks(self, match_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM saved_boards WHERE match_id = ? ORDER BY time_sec ASC, created_at DESC",
                (match_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["pawns"] = json.loads(d.pop("pawns_json", "[]"))
                d["drawings"] = json.loads(d.pop("drawings_json", "[]"))
                out.append(d)
            return out

    def delete_board_bookmark(self, bookmark_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM saved_boards WHERE bookmark_id = ?", (bookmark_id,))
            return cur.rowcount > 0

    def get_structure_playbook(
        self,
        def_formation: str,
        block_height: str | None = None,
        limit_episodes: int = 24,
    ) -> dict[str, Any]:
        """Return aggregated Undefendable Spaces heatmap + empirical attacking blueprints for a formation (e.g. 4-4-2)."""
        with self._connect() as conn:
            params: list[Any] = [def_formation]
            where_bh = ""
            if block_height and block_height != "ALL":
                where_bh = " AND sp.block_height = ?"
                params.append(block_height)

            profs = conn.execute(
                f"""
                SELECT sp.*, m.match_title, m.video_name
                FROM structure_profiles sp
                JOIN matches m ON m.match_id = sp.match_id
                WHERE m.status = 'done' AND m.is_opponent_scout = 0
                  AND sp.def_formation = ? {where_bh}
                """,
                params,
            ).fetchall()

            if not profs:
                return {"found": False, "def_formation": def_formation, "block_height": block_height or "ALL"}

            total_w = 0.0
            abs_grid_acc = None
            rel_grid_acc = None
            zone_scores: dict[str, list[float]] = {}
            zone_names: dict[str, str] = {}
            shape_pts_acc: list[np.ndarray] = []
            metrics = {k: 0.0 for k in ("backline_x", "midline_x", "frontline_x", "block_length", "block_width", "gap_def_mid", "gap_mid_att")}

            for pr in profs:
                w = float(max(1, pr["frames_count"]))
                total_w += w
                ag = np.asarray(json.loads(pr["undefendable_grid_json"]), dtype=np.float64)
                rg = np.asarray(json.loads(pr["rel_undefendable_grid_json"]), dtype=np.float64)
                abs_grid_acc = ag * w if abs_grid_acc is None else (abs_grid_acc + ag * w)
                rel_grid_acc = rg * w if rel_grid_acc is None else (rel_grid_acc + rg * w)

                for k_m, col in [
                    ("backline_x", "avg_backline_x"),
                    ("midline_x", "avg_midline_x"),
                    ("frontline_x", "avg_frontline_x"),
                    ("block_length", "avg_block_length"),
                    ("block_width", "avg_block_width"),
                    ("gap_def_mid", "avg_gap_def_mid"),
                    ("gap_mid_att", "avg_gap_mid_att"),
                ]:
                    metrics[k_m] += float(pr[col]) * w

                for z in json.loads(pr["top_zones_json"]):
                    zid = z["zone_id"]
                    zone_names[zid] = z["zone_name"]
                    zone_scores.setdefault(zid, []).append(float(z["score"]) * w)

                shp = json.loads(pr["avg_def_shape_json"])
                if shp and len(shp) == 10:
                    shape_pts_acc.append(np.asarray(shp, dtype=np.float64))

            abs_grid = (abs_grid_acc / max(1.0, total_w)).round(4).tolist()
            rel_grid = (rel_grid_acc / max(1.0, total_w)).round(4).tolist()
            for k_m in metrics:
                metrics[k_m] = round(metrics[k_m] / max(1.0, total_w), 1)
            avg_def_shape = (
                np.mean(np.stack(shape_pts_acc, axis=0), axis=0).round(2).tolist()
                if shape_pts_acc
                else []
            )

            # Query empirical attacking episodes against this structure!
            ep_params: list[Any] = [def_formation]
            ep_bh = ""
            if block_height and block_height != "ALL":
                ep_bh = " AND ae.block_height = ?"
                ep_params.append(block_height)

            ep_rows = conn.execute(
                f"""
                SELECT ae.*, m.match_title, m.video_name
                FROM attack_episodes ae
                JOIN matches m ON m.match_id = ae.match_id
                WHERE m.status = 'done' AND m.is_opponent_scout = 0
                  AND ae.def_formation = ? {ep_bh}
                ORDER BY ae.severity DESC
                LIMIT ?
                """,
                ep_params + [limit_episodes],
            ).fetchall()

            # Aggregate attacking blueprints by (zone_id, att_formation, breakthrough_type)
            all_ep_rows = conn.execute(
                f"""
                SELECT ae.zone_id, ae.zone_name, ae.att_formation, ae.breakthrough_type,
                       COUNT(*) AS cnt, AVG(ae.severity) AS avg_sev,
                       AVG(ae.origin_x) AS ox, AVG(ae.origin_y) AS oy,
                       AVG(ae.target_x) AS tx, AVG(ae.target_y) AS ty
                FROM attack_episodes ae
                JOIN matches m ON m.match_id = ae.match_id
                WHERE m.status = 'done' AND m.is_opponent_scout = 0
                  AND ae.def_formation = ? {ep_bh}
                GROUP BY ae.zone_id, ae.att_formation, ae.breakthrough_type
                ORDER BY cnt DESC, avg_sev DESC
                LIMIT 10
                """,
                ep_params,
            ).fetchall()

            ep_by_zone: dict[str, int] = {}
            for er in all_ep_rows:
                ep_by_zone[er["zone_id"]] = ep_by_zone.get(er["zone_id"], 0) + int(er["cnt"])

            # Combine geometric undefendability + empirical breakthrough count per zone!
            total_eps = max(1, sum(ep_by_zone.values()))
            ranked_zones = []
            for zid, wlist in zone_scores.items():
                geo_sc = sum(wlist) / max(1.0, total_w)
                emp_cnt = ep_by_zone.get(zid, 0)
                emp_share = emp_cnt / total_eps
                combined = 0.55 * geo_sc + 0.45 * min(1.0, emp_share * 2.5)
                ranked_zones.append(
                    {
                        "zone_id": zid,
                        "zone_name": zone_names[zid],
                        "geometric_score": round(geo_sc, 3),
                        "empirical_episodes": emp_cnt,
                        "empirical_pct": round(100.0 * emp_cnt / total_eps, 1) if sum(ep_by_zone.values()) > 0 else 0.0,
                        "undefendability_index": round(100.0 * combined, 1),
                    }
                )
            ranked_zones.sort(key=lambda z: z["undefendability_index"], reverse=True)

            blueprints = []
            for er in all_ep_rows:
                blueprints.append(
                    {
                        "zone_id": er["zone_id"],
                        "zone_name": er["zone_name"],
                        "att_formation": er["att_formation"],
                        "breakthrough_type": er["breakthrough_type"],
                        "count": int(er["cnt"]),
                        "avg_severity": round(float(er["avg_sev"]), 2),
                        "avg_vector": {
                            "x1": round(float(er["ox"]), 1),
                            "y1": round(float(er["oy"]), 1),
                            "x2": round(float(er["tx"]), 1),
                            "y2": round(float(er["ty"]), 1),
                        },
                    }
                )

            episodes = []
            for r in ep_rows:
                d = dict(r)
                d["snapshot"] = json.loads(d.pop("snapshot_json", "{}"))
                episodes.append(d)

            return {
                "found": True,
                "def_formation": def_formation,
                "block_height": block_height or "ALL",
                "total_frames": int(round(total_w)),
                "n_matches": len({pr["match_id"] for pr in profs}),
                "n_episodes": int(sum(ep_by_zone.values())),
                "metrics": metrics,
                "undefendable_grid": abs_grid,
                "rel_undefendable_grid": rel_grid,
                "avg_def_shape": avg_def_shape,
                "ranked_zones": ranked_zones[:8],
                "attack_blueprints": blueprints,
                "episodes": episodes,
            }

    def match_opponent_against_db(
        self,
        opponent_analysis: dict[str, Any],
        target_team_key: str = "auto",
    ) -> dict[str, Any]:
        """Cross-reference a newly scanned opponent match against the entire local Tactical Knowledge Base."""
        profiles = opponent_analysis.get("structure_profiles", [])
        if target_team_key in ("team_left", "team_right"):
            opp_profs = [p for p in profiles if p["def_team_key"] == target_team_key]
            if not opp_profs:
                opp_profs = profiles
        else:
            opp_profs = profiles

        # Group opponent's profiles by defending team so user can inspect BOTH teams or a specific opponent!
        by_team: dict[str, list[dict[str, Any]]] = {}
        for p in opp_profs:
            by_team.setdefault(p["def_team_key"], []).append(p)

        team_reports: dict[str, Any] = {}
        for tk, t_profs in by_team.items():
            t_profs = sorted(t_profs, key=lambda x: x["frames_count"], reverse=True)
            team_name = t_profs[0]["def_team"]
            total_def_frames = sum(int(p["frames_count"]) for p in t_profs)

            # Aggregate team's overall opponent undefendable map weighted by frame share
            overall_grid = None
            enriched_structures = []
            recommended_blueprints: list[dict[str, Any]] = []
            db_example_clips: list[dict[str, Any]] = []

            for p in t_profs:
                w = float(max(1, p["frames_count"]))
                g = np.asarray(p["undefendable_grid"], dtype=np.float64)
                overall_grid = g * w if overall_grid is None else (overall_grid + g * w)

                # Query DB playbook for this EXACT defensive structure & block height!
                pb = self.get_structure_playbook(p["def_formation"], p["block_height"], limit_episodes=6)
                if not pb.get("found"):
                    pb = self.get_structure_playbook(p["def_formation"], None, limit_episodes=6)

                # Blend opponent's OWN geometric weaknesses with DB empirical success patterns!
                opp_zone_map = {z["zone_id"]: z for z in p["top_zones"]}
                db_zone_map = {z["zone_id"]: z for z in pb.get("ranked_zones", [])} if pb.get("found") else {}
                all_zids = set(opp_zone_map.keys()) | set(db_zone_map.keys())
                blended_zones = []
                for zid in all_zids:
                    oz = opp_zone_map.get(zid)
                    dz = db_zone_map.get(zid)
                    opp_sc = float(oz["score"]) if oz else 0.0
                    db_sc = float(dz["undefendability_index"]) / 100.0 if dz else opp_sc
                    name = (oz or dz)["zone_name"]
                    # Emphasize opponent's real measured gap (65%) reinforced by DB empirical proof (35%)
                    vuln = 0.65 * opp_sc + 0.35 * db_sc
                    blended_zones.append(
                        {
                            "zone_id": zid,
                            "zone_name": name,
                            "opponent_gap_score": round(100.0 * opp_sc, 1),
                            "db_empirical_episodes": int(dz["empirical_episodes"]) if dz else 0,
                            "vulnerability_index": round(100.0 * vuln, 1),
                        }
                    )
                blended_zones.sort(key=lambda z: z["vulnerability_index"], reverse=True)

                enriched_structures.append(
                    {
                        "def_formation": p["def_formation"],
                        "block_height": p["block_height"],
                        "frames_count": int(p["frames_count"]),
                        "pct_of_defending": round(100.0 * p["frames_count"] / max(1, total_def_frames), 1),
                        "avg_backline_x": p["avg_backline_x"],
                        "avg_block_length": p["avg_block_length"],
                        "avg_block_width": p["avg_block_width"],
                        "avg_gap_def_mid": p["avg_gap_def_mid"],
                        "undefendable_grid": p["undefendable_grid"],
                        "avg_def_shape": p["avg_def_shape"],
                        "vulnerable_zones": blended_zones[:6],
                        "db_matches_backing": pb.get("n_matches", 0) if pb.get("found") else 0,
                        "db_episodes_backing": pb.get("n_episodes", 0) if pb.get("found") else 0,
                    }
                )

                if pb.get("found"):
                    share_mult = p["frames_count"] / max(1, total_def_frames)
                    for bp in pb.get("attack_blueprints", [])[:4]:
                        recommended_blueprints.append(
                            {
                                **bp,
                                "against_formation": p["def_formation"],
                                "against_block": p["block_height"],
                                "relevance_score": round(share_mult * bp["count"] * bp["avg_severity"], 2),
                            }
                        )
                    for ep in pb.get("episodes", [])[:4]:
                        db_example_clips.append(ep)

            recommended_blueprints.sort(key=lambda x: x["relevance_score"], reverse=True)

            # Opponent's OWN conceded breakthroughs observed directly in the uploaded video
            opp_conceded = [
                ep for ep in opponent_analysis.get("attack_episodes", [])
                if ep["def_team"] == team_name
            ]
            opp_conceded.sort(key=lambda x: x["severity"], reverse=True)

            team_reports[tk] = {
                "team_key": tk,
                "team_name": team_name,
                "total_defending_frames": total_def_frames,
                "primary_formation": enriched_structures[0]["def_formation"] if enriched_structures else "N/A",
                "primary_block": enriched_structures[0]["block_height"] if enriched_structures else "N/A",
                "overall_undefendable_grid": (overall_grid / max(1.0, total_def_frames)).round(4).tolist() if overall_grid is not None else [],
                "structures": enriched_structures,
                "recommended_blueprints": recommended_blueprints[:10],
                "opponent_conceded_episodes": opp_conceded[:12],
                "db_reference_episodes": db_example_clips[:12],
            }

        return {
            "match_title": opponent_analysis.get("match_title", ""),
            "video_path": opponent_analysis.get("video_path", ""),
            "video_name": Path(opponent_analysis.get("video_path", "")).name,
            "fps": opponent_analysis.get("fps", 1.0),
            "duration_sec": opponent_analysis.get("duration_sec", 0.0),
            "valid_tactical_frames": opponent_analysis.get("valid_tactical_frames", 0),
            "processing_sec": opponent_analysis.get("processing_sec", 0.0),
            "teams": team_reports,
        }
