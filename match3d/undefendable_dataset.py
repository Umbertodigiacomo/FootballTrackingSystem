"""Undefendable Spaces ML & Coach Analytics Dataset Exporter (100% Local, Zero API).

Exports the indexed Tactical SQLite Knowledge Base (`tactical_knowledge.sqlite`, from 5 to 1,500+
matches) into clean, ML-ready & BI-ready files:
  - `structures_profiles.csv`   : Every defending team's tactical structure metrics & top vulnerable zone
  - `breakthrough_episodes.csv` : Every breakthrough episode with 26+ engineered spatial features & labels
  - `breakthrough_ml.npz`       : Ready-to-train NumPy arrays (X_train, y_train, X_val, y_val, meta)
                                  split strictly BY MATCH (zero leakage!) for Colab / PyTorch / GBDT training
  - `coach_summary.json`        : Formation x Block Height x Undefendable Corridor vulnerability matrix
  - `undefendable_dataset.zip`  : Portable archive ready to upload to Google Colab / VS Code
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .pitch_model import PITCH_LENGTH, PITCH_WIDTH
from .tactical_db import DEFAULT_DB_PATH

FORMATION_VOCAB = [
    "4-4-2", "4-3-3", "4-2-3-1", "4-1-4-1", "4-4-1-1", "4-5-1",
    "5-3-2", "5-4-1", "5-2-3", "3-5-2", "3-4-3", "3-4-2-1", "3-4-1-2", "OTHER",
]
BLOCK_VOCAB = ["Blocco Basso", "Blocco Medio", "Blocco Alto", "OTHER"]
LANE_VOCAB = ["FL", "HSL", "C", "HSR", "FR", "OTHER"]


def _idx_in(vocab: list[str], val: str) -> int:
    v = (val or "").strip()
    if v in vocab:
        return vocab.index(v)
    return len(vocab) - 1


def _extract_snapshot_features(snap: dict[str, Any], ox: float, oy: float) -> dict[str, float]:
    """Compute geometric & tactical pinning features from an episode's 22-player snapshot."""
    defs = snap.get("def_players") or snap.get("defenders") or []
    atts = snap.get("att_players") or snap.get("attackers") or []

    def _xy_list(arr: list[Any]) -> np.ndarray:
        pts = []
        for p in arr:
            if isinstance(p, dict) and "x" in p and "y" in p:
                pts.append([float(p["x"]), float(p["y"])])
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append([float(p[0]), float(p[1])])
        return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)

    d_xy = _xy_list(defs)
    a_xy = _xy_list(atts)

    if len(d_xy) >= 4:
        dxs = np.sort(d_xy[:, 0])
        dys = np.sort(d_xy[:, 1])
        med_x = float(np.median(dxs))
        def_is_right = med_x >= PITCH_LENGTH * 0.5
        back_x = float(np.percentile(dxs, 85 if def_is_right else 15))
        front_x = float(np.percentile(dxs, 15 if def_is_right else 85))
        mid_x = 0.5 * (back_x + front_x)
        block_len = abs(back_x - front_x)
        block_wid = float(dys[-1] - dys[0])
        # Nearest defender distance to ball origin
        d_to_ball = np.hypot(d_xy[:, 0] - ox, d_xy[:, 1] - oy)
        nearest_def_m = float(np.min(d_to_ball))
        defs_within_10m = float(np.sum(d_to_ball <= 10.0))
        # Lateral tilt of defensive block (mean y - 34m): >0 means shifted bottom, <0 shifted top
        def_tilt_y = float(np.mean(d_xy[:, 1]) - PITCH_WIDTH * 0.5)
        # Compactness: mean pairwise distance of defending outfielders
        diffs = d_xy[:, None, :] - d_xy[None, :, :]
        compactness_m = float(np.mean(np.hypot(diffs[..., 0], diffs[..., 1])))
        # Depth behind backline available to attack
        space_behind_m = float((PITCH_LENGTH - back_x) if def_is_right else back_x)
    else:
        def_is_right = ox < PITCH_LENGTH * 0.5
        back_x, mid_x, front_x = (80.0, 62.0, 48.0) if def_is_right else (25.0, 43.0, 57.0)
        block_len, block_wid = 30.0, 42.0
        nearest_def_m, defs_within_10m = 8.0, 2.0
        def_tilt_y, compactness_m, space_behind_m = 0.0, 22.0, 25.0

    # Pinning & overload features
    pinned_defs = 0.0
    att_between_lines = 0.0
    weak_side_atts = 0.0
    if len(d_xy) >= 2 and len(a_xy) >= 2:
        # Defenders pinned by >= 1 attacker within 8.5m
        d_a = np.hypot(d_xy[:, None, 0] - a_xy[None, :, 0], d_xy[:, None, 1] - a_xy[None, :, 1])
        pinned_defs = float(np.sum(np.min(d_a, axis=1) <= 8.5))
        lo_x, hi_x = min(back_x, mid_x), max(back_x, mid_x)
        att_between_lines = float(np.sum((a_xy[:, 0] >= lo_x) & (a_xy[:, 0] <= hi_x)))
        # Attackers on the opposite lateral half from the ball (weak-side threat!)
        ball_top = oy < PITCH_WIDTH * 0.5
        weak_side_atts = float(np.sum(a_xy[:, 1] >= PITCH_WIDTH * 0.55 if ball_top else a_xy[:, 1] <= PITCH_WIDTH * 0.45))

    # Normalize ball origin into attacking-left-to-right frame so all matches share 1 canonical geometry!
    norm_ox = ox if def_is_right else (PITCH_LENGTH - ox)
    norm_oy = oy if def_is_right else (PITCH_WIDTH - oy)
    norm_back_x = back_x if def_is_right else (PITCH_LENGTH - back_x)
    norm_front_x = front_x if def_is_right else (PITCH_LENGTH - front_x)
    norm_tilt_y = def_tilt_y if def_is_right else -def_tilt_y

    return {
        "norm_ox": round(norm_ox, 2),
        "norm_oy": round(norm_oy, 2),
        "norm_back_x": round(norm_back_x, 2),
        "norm_front_x": round(norm_front_x, 2),
        "block_len_m": round(block_len, 2),
        "block_wid_m": round(block_wid, 2),
        "space_behind_m": round(space_behind_m, 2),
        "nearest_def_m": round(nearest_def_m, 2),
        "defs_within_10m": round(defs_within_10m, 1),
        "norm_tilt_y": round(norm_tilt_y, 2),
        "compactness_m": round(compactness_m, 2),
        "pinned_defs": round(pinned_defs, 1),
        "att_between_lines": round(att_between_lines, 1),
        "weak_side_atts": round(weak_side_atts, 1),
        "n_def": float(len(d_xy)),
        "n_att": float(len(a_xy)),
    }


def export_undefendable_spaces_dataset(
    db_path: str | Path | None = None,
    output_dir: str | Path = "colab_training/undefendable_dataset",
    val_ratio: float = 0.20,
    make_zip: bool = True,
) -> dict[str, Any]:
    """Export the full Tactical Knowledge SQLite DB into ML + BI Undefendable Spaces datasets."""
    t0 = time.monotonic()
    db_p = Path(db_path).expanduser().resolve() if db_path else DEFAULT_DB_PATH
    if not db_p.exists():
        raise FileNotFoundError(f"Database tattico SQLite non trovato: {db_p}")

    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(str(db_p))
    con.row_factory = sqlite3.Row

    matches = [dict(r) for r in con.execute("SELECT * FROM matches WHERE status='done' ORDER BY created_at")]
    profiles = [dict(r) for r in con.execute("SELECT * FROM structure_profiles")]
    episodes = [dict(r) for r in con.execute("SELECT * FROM attack_episodes ORDER BY match_id, t_start")]
    con.close()

    # 1. Export structure_profiles.csv
    prof_csv = out_root / "structures_profiles.csv"
    prof_fields = [
        "match_id", "def_team", "def_formation", "block_height", "frames_count",
        "pct_of_defending", "avg_backline_x", "avg_midline_x", "avg_frontline_x",
        "avg_block_length", "avg_block_width", "avg_gap_def_mid", "avg_gap_mid_att",
        "avg_undefendable_peak", "top_zone_id", "top_zone_name", "top_zone_score",
    ]
    with prof_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=prof_fields)
        w.writeheader()
        for r in profiles:
            top_z = []
            try:
                top_z = json.loads(r.get("top_zones_json") or "[]")
            except Exception:
                top_z = []
            z0 = top_z[0] if top_z else {}
            w.writerow(
                {
                    **{k: r.get(k) for k in prof_fields[:14]},
                    "top_zone_id": z0.get("zone_id", ""),
                    "top_zone_name": z0.get("zone_name", ""),
                    "top_zone_score": round(float(z0.get("score", 0.0)), 3) if z0 else 0.0,
                }
            )

    # 2. Export breakthrough_episodes.csv + ML feature arrays (match-level train/val split!)
    match_ids = sorted({str(e["match_id"]) for e in episodes})
    n_val_m = max(1, int(round(len(match_ids) * val_ratio))) if len(match_ids) >= 2 else 0
    val_match_set = set(match_ids[-n_val_m:]) if n_val_m > 0 else set()

    zone_vocab = sorted({str(e.get("zone_id") or "OTHER") for e in episodes})
    zone_to_idx = {z: i for i, z in enumerate(zone_vocab)}
    btype_vocab = sorted({str(e.get("breakthrough_type") or "OTHER") for e in episodes})

    ep_csv = out_root / "breakthrough_episodes.csv"
    ep_jsonl = out_root / "breakthrough_episodes.jsonl"
    feat_names = [
        "def_formation_id", "block_height_id", "att_formation_id", "ball_lane_id",
        "norm_ox", "norm_oy", "norm_back_x", "norm_front_x",
        "block_len_m", "block_wid_m", "space_behind_m", "nearest_def_m",
        "defs_within_10m", "norm_tilt_y", "compactness_m",
        "pinned_defs", "att_between_lines", "weak_side_atts", "n_def", "n_att",
    ]
    csv_cols = [
        "split", "match_id", "def_team", "att_team", "def_formation", "block_height",
        "att_formation", "ball_lane", "zone_id", "zone_name", "breakthrough_type",
        "severity", "undefendable_score", "origin_x", "origin_y", "target_x", "target_y",
        "t_start", "t_end",
    ] + feat_names[4:]

    X_train, y_train, reg_train = [], [], []
    X_val, y_val, reg_val = [], [], []
    coach_matrix: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"episodes": 0, "avg_severity": 0.0, "zones": defaultdict(int), "types": defaultdict(int)}
    )

    with ep_csv.open("w", newline="", encoding="utf-8") as fcsv, ep_jsonl.open("w", encoding="utf-8") as fjl:
        w = csv.DictWriter(fcsv, fieldnames=csv_cols)
        w.writeheader()
        for idx, ep in enumerate(episodes):
            mid = str(ep["match_id"])
            if len(match_ids) >= 2:
                split = "val" if mid in val_match_set else "train"
            else:
                split = "val" if idx >= int(len(episodes) * (1.0 - val_ratio)) else "train"

            ox = float(ep.get("origin_x") or 52.5)
            oy = float(ep.get("origin_y") or 34.0)
            tx = float(ep.get("target_x") or ox)
            ty = float(ep.get("target_y") or oy)
            try:
                snap = json.loads(ep.get("snapshot_json") or "{}")
            except Exception:
                snap = {}
            sf = _extract_snapshot_features(snap, ox, oy)

            x_vec = [
                float(_idx_in(FORMATION_VOCAB, str(ep.get("def_formation") or ""))),
                float(_idx_in(BLOCK_VOCAB, str(ep.get("block_height") or ""))),
                float(_idx_in(FORMATION_VOCAB, str(ep.get("att_formation") or ""))),
                float(_idx_in(LANE_VOCAB, str(ep.get("ball_lane") or ""))),
                sf["norm_ox"], sf["norm_oy"], sf["norm_back_x"], sf["norm_front_x"],
                sf["block_len_m"], sf["block_wid_m"], sf["space_behind_m"], sf["nearest_def_m"],
                sf["defs_within_10m"], sf["norm_tilt_y"], sf["compactness_m"],
                sf["pinned_defs"], sf["att_between_lines"], sf["weak_side_atts"], sf["n_def"], sf["n_att"],
            ]
            z_id = str(ep.get("zone_id") or "OTHER")
            y_cls = zone_to_idx[z_id]
            sev = float(ep.get("severity") or 0.0)
            reg_vec = [tx, ty, sev, float(ep.get("undefendable_score") or 0.0)]

            if split == "train":
                X_train.append(x_vec)
                y_train.append(y_cls)
                reg_train.append(reg_vec)
            else:
                X_val.append(x_vec)
                y_val.append(y_cls)
                reg_val.append(reg_vec)

            row_out = {
                "split": split,
                "match_id": mid,
                "def_team": ep.get("def_team", ""),
                "att_team": ep.get("att_team", ""),
                "def_formation": ep.get("def_formation", ""),
                "block_height": ep.get("block_height", ""),
                "att_formation": ep.get("att_formation", ""),
                "ball_lane": ep.get("ball_lane", ""),
                "zone_id": z_id,
                "zone_name": ep.get("zone_name", ""),
                "breakthrough_type": ep.get("breakthrough_type", ""),
                "severity": round(sev, 3),
                "undefendable_score": round(float(ep.get("undefendable_score") or 0.0), 3),
                "origin_x": round(ox, 2),
                "origin_y": round(oy, 2),
                "target_x": round(tx, 2),
                "target_y": round(ty, 2),
                "t_start": round(float(ep.get("t_start") or 0.0), 2),
                "t_end": round(float(ep.get("t_end") or 0.0), 2),
                **sf,
            }
            w.writerow(row_out)
            fjl.write(json.dumps(row_out, ensure_ascii=False) + "\n")

            key = f"{ep.get('def_formation', 'OTHER')} | {ep.get('block_height', 'OTHER')}"
            cm = coach_matrix[key]
            cm["episodes"] += 1
            cm["avg_severity"] += sev
            cm["zones"][f"{z_id} ({ep.get('zone_name', '')})"] += 1
            cm["types"][str(ep.get("breakthrough_type") or "OTHER")] += 1

    # Save ML-ready NPZ archive
    npz_path = out_root / "breakthrough_ml.npz"
    np.savez_compressed(
        npz_path,
        X_train=np.asarray(X_train, dtype=np.float32),
        y_train=np.asarray(y_train, dtype=np.int64),
        reg_train=np.asarray(reg_train, dtype=np.float32),
        X_val=np.asarray(X_val, dtype=np.float32),
        y_val=np.asarray(y_val, dtype=np.int64),
        reg_val=np.asarray(reg_val, dtype=np.float32),
        feature_names=np.asarray(feat_names),
        zone_vocab=np.asarray(zone_vocab),
        btype_vocab=np.asarray(btype_vocab),
        formation_vocab=np.asarray(FORMATION_VOCAB),
        block_vocab=np.asarray(BLOCK_VOCAB),
        lane_vocab=np.asarray(LANE_VOCAB),
    )

    # Save aggregated Coach Summary JSON
    summary_clean = {}
    for k, v in sorted(coach_matrix.items(), key=lambda kv: -kv[1]["episodes"]):
        n_ep = max(1, v["episodes"])
        summary_clean[k] = {
            "episodes": v["episodes"],
            "avg_severity": round(v["avg_severity"] / n_ep, 3),
            "top_undefendable_zones": sorted(v["zones"].items(), key=lambda kv: -kv[1])[:6],
            "breakthrough_types": sorted(v["types"].items(), key=lambda kv: -kv[1]),
        }

    manifest = {
        "db_path": str(db_p),
        "matches_done": len(matches),
        "structure_profiles": len(profiles),
        "breakthrough_episodes": len(episodes),
        "train_episodes": len(X_train),
        "val_episodes": len(X_val),
        "num_features": len(feat_names),
        "feature_names": feat_names,
        "zone_vocab": zone_vocab,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "coach_matrix": summary_clean,
    }
    (out_root / "coach_summary.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path: Optional[Path] = None
    if make_zip:
        zip_path = out_root.parent / f"{out_root.name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
            for p in sorted(out_root.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(out_root)))
        manifest["zip_path"] = str(zip_path)
        manifest["zip_mb"] = round(zip_path.stat().st_size / (1024 * 1024), 2)

    return manifest
