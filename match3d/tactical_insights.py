"""100% Local Zero-API Tactical Commentary, Live Coach Suggestions & Set-Piece ('Palle Inattive') Engine.

Uses ONLY 2D player positions and ball trajectories (ZERO posture models required!) to generate:
  1. `set_pieces`: Auto-detected & tactically analyzed Palle Inattive (Corner, Punizioni,
     Rimesse dal Fondo / Costruzione dal Basso, Rimesse Laterali, Rigori, Calci d'Inizio)
     with box numbers (attackers vs defenders), rest-defense count, open target zones
     (1° Palo, 2° Palo, Limite Area, Profondità), and click-to-jump timestamps!
  2. `live_cues`: Time-synced tactical commentary windows explaining WHAT IS HAPPENING right now
     at any timestamp `t` on the 2D Tactical Board (formation, block height, line gaps, block width,
     weak-side space, depth behind backline, ball-zone overload, or active set-piece!).
  3. `summary`: Match-level executive coaching takeaways (top recurring vulnerabilities & set-piece stats).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Optional

import numpy as np

from .pitch_model import PITCH_LENGTH, PITCH_WIDTH


def _ball_xy_at(ball_hires: list[list[float]], bh_t: np.ndarray, frames_ball: Optional[list[float]], t: float) -> Optional[tuple[float, float, float]]:
    """Return (x, y, z) of the ball nearest to time `t` from 25/50 Hz stream or frame fallback."""
    if len(bh_t) > 0:
        idx = int(np.searchsorted(bh_t, t))
        best_i = None
        best_dt = 1e9
        for cand in (idx - 1, idx):
            if 0 <= cand < len(bh_t):
                dt = abs(float(bh_t[cand]) - t)
                if dt < best_dt:
                    best_dt = dt
                    best_i = cand
        if best_i is not None and best_dt <= 1.2:
            pt = ball_hires[best_i]
            return (float(pt[1]), float(pt[2]), float(pt[3]) if len(pt) > 3 else 0.0)
    if frames_ball and len(frames_ball) >= 2:
        return (float(frames_ball[0]), float(frames_ball[1]), 0.0)
    return None


def _nearest_frame(frames: list[dict[str, Any]], f_times: np.ndarray, t: float) -> Optional[dict[str, Any]]:
    if not frames:
        return None
    idx = int(np.searchsorted(f_times, t))
    idx = max(0, min(len(frames) - 1, idx))
    if idx > 0 and abs(float(f_times[idx - 1]) - t) < abs(float(f_times[idx]) - t):
        idx -= 1
    return frames[idx]


def _players_xy(fr: dict[str, Any], side: str) -> list[tuple[float, float]]:
    pts = [(float(p[0]), float(p[1])) for p in fr.get(side, []) if len(p) >= 2]
    gk = fr.get("gkl" if side == "l" else "gkr")
    if gk and len(gk) >= 2:
        pts.append((float(gk[0]), float(gk[1])))
    return pts


def _outfield_xy(fr: dict[str, Any], side: str) -> list[tuple[float, float]]:
    return [(float(p[0]), float(p[1])) for p in fr.get(side, []) if len(p) >= 2]


def _detect_stationary_dead_balls(
    frames: list[dict[str, Any]],
    ball_hires: list[list[float]],
    existing_restarts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Complement `ball_restarts` with geometric dead-ball freezes (corners/free-kicks/goal-kicks
    where the ball remained visible on screen rather than leaving the frame)."""
    events: list[dict[str, Any]] = []
    for r in existing_restarts or []:
        t0 = float(r.get("t0", 0.0))
        t1 = float(r.get("t1", t0))
        xy = r.get("enter_xy") or r.get("exit_xy")
        if xy is None or len(xy) < 2:
            continue
        events.append({
            "t0": t0,
            "t1": t1,
            "duration_s": max(0.5, round(t1 - t0, 2)),
            "raw_type": str(r.get("type", "RESTART")),
            "xy": (float(xy[0]), float(xy[1])),
            "source": "ball_restart",
        })

    # Scan ball stream at ~2 Hz for stationary dead-ball pauses (>= 2.4s inside radius 2.0m)
    pts: list[tuple[float, float, float]] = []
    if ball_hires and len(ball_hires) >= 20:
        step = max(1, int(round(len(ball_hires) / max(1.0, (ball_hires[-1][0] - ball_hires[0][0]) * 2.5))))
        for p in ball_hires[::step]:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    else:
        for fr in frames:
            b = fr.get("b")
            if b and len(b) >= 2:
                pts.append((float(fr["t"]), float(b[0]), float(b[1])))

    i = 0
    n = len(pts)
    while i < n:
        t0, x0, y0 = pts[i]
        j = i + 1
        while j < n:
            tj, xj, yj = pts[j]
            if tj - pts[j - 1][0] > 3.5:
                break
            if math.hypot(xj - x0, yj - y0) > 2.2:
                break
            j += 1
        dur = pts[j - 1][0] - t0
        if dur >= 2.6:
            tk = pts[j - 1][0]
            # Avoid duplicating an already-recorded restart within +-5s
            if not any(abs(ev["t1"] - tk) <= 5.5 or abs(ev["t0"] - t0) <= 5.5 for ev in events):
                mx = float(np.median([p[1] for p in pts[i:j]]))
                my = float(np.median([p[2] for p in pts[i:j]]))
                events.append({
                    "t0": round(t0, 2),
                    "t1": round(tk, 2),
                    "duration_s": round(dur, 2),
                    "raw_type": "STATIC_FREEZE",
                    "xy": (mx, my),
                    "source": "ball_freeze",
                })
        i = max(i + 1, j)

    events.sort(key=lambda e: e["t1"])
    # Merge events closer than 4.5 seconds
    merged: list[dict[str, Any]] = []
    for ev in events:
        if merged and abs(ev["t1"] - merged[-1]["t1"]) <= 4.5:
            # Prefer explicit restart over static freeze
            if ev["source"] == "ball_restart" and merged[-1]["source"] != "ball_restart":
                merged[-1] = ev
            continue
        merged.append(ev)
    return merged


def analyze_set_pieces(board: dict[str, Any]) -> list[dict[str, Any]]:
    """Classify and tactically analyze EVERY set-piece ('Palla Inattiva') in a 2D Tactical Board."""
    frames = board.get("frames", [])
    if not frames:
        return []
    meta = board.get("meta", {})
    t_left = meta.get("team_left") or "Squadra SX"
    t_right = meta.get("team_right") or "Squadra DX"
    ball_hires = board.get("ball_hires") or []
    ball_restarts = board.get("ball_restarts") or []
    f_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)

    raw_events = _detect_stationary_dead_balls(frames, ball_hires, ball_restarts)
    analyzed: list[dict[str, Any]] = []

    for idx, ev in enumerate(raw_events):
        bx, by = ev["xy"]
        t0, t1 = float(ev["t0"]), float(ev["t1"])
        # Sample players right before the restart kick (t1 - 0.5s)
        fr = _nearest_frame(frames, f_times, max(0.0, t1 - 0.4))
        if fr is None:
            continue

        l_pts = _outfield_xy(fr, "l")
        r_pts = _outfield_xy(fr, "r")
        l_all = _players_xy(fr, "l")
        r_all = _players_xy(fr, "r")

        # Determine which team takes the set piece (closest player to ball, or attacking direction)
        d_l = min((math.hypot(px - bx, py - by) for px, py in l_all), default=99.0)
        d_r = min((math.hypot(px - bx, py - by) for px, py in r_all), default=99.0)
        def_key = fr.get("def_team", "team_right")
        # If one team is clearly right next to the ball (<6m), that team is kicking
        if abs(d_l - d_r) >= 1.5 and min(d_l, d_r) <= 10.0:
            att_side = "l" if d_l < d_r else "r"
        else:
            att_side = "l" if def_key == "team_right" else "r"
        def_side = "r" if att_side == "l" else "l"
        att_name = t_left if att_side == "l" else t_right
        def_name = t_right if att_side == "l" else t_left
        att_pts = l_pts if att_side == "l" else r_pts
        def_pts = r_pts if att_side == "l" else l_pts

        # Which goal is the ball closest to?
        near_left_goal = bx < 52.5
        goal_x = 0.0 if near_left_goal else PITCH_LENGTH

        # Count players in the nearest penalty box (16.5m x 40.3m)
        def _in_box(pts: list[tuple[float, float]], left_box: bool) -> list[tuple[float, float]]:
            if left_box:
                return [(x, y) for x, y in pts if x <= 17.5 and 13.5 <= y <= 54.5]
            return [(x, y) for x, y in pts if x >= 87.5 and 13.5 <= y <= 54.5]

        box_att = _in_box(att_pts, near_left_goal)
        box_def = _in_box(def_pts, near_left_goal)
        # Edge of box (17.5..25.5m from goal)
        edge_att = [p for p in att_pts if (17.5 < p[0] <= 26.0 if near_left_goal else 79.0 <= p[0] < 87.5) and 14.0 <= p[1] <= 54.0]
        edge_def = [p for p in def_pts if (17.5 < p[0] <= 26.0 if near_left_goal else 79.0 <= p[0] < 87.5) and 14.0 <= p[1] <= 54.0]
        # Rest defense: attacking team players staying >35m away from target goal to stop counter
        rest_def = [p for p in att_pts if abs(p[0] - goal_x) >= 38.0]

        # Classify exact Set-Piece type!
        raw_t = ev["raw_type"].upper()
        on_touchline = (by <= 4.5 or by >= PITCH_WIDTH - 4.5)
        in_corner = (bx <= 8.0 or bx >= PITCH_LENGTH - 8.0) and (by <= 11.5 or by >= PITCH_WIDTH - 11.5)
        in_six_yard = (bx <= 11.0 or bx >= PITCH_LENGTH - 11.0) and (20.0 <= by <= 48.0)
        at_center = (48.5 <= bx <= 56.5) and (29.5 <= by <= 38.5)
        at_pen_spot = ((abs(bx - 11.0) <= 2.5 or abs(bx - 94.0) <= 2.5) and abs(by - 34.0) <= 3.0)

        sp_type = "FREE_KICK"
        icon = "🎯"
        label_it = "Punizione"
        side_lbl = "SX" if by < 24.0 else ("DX" if by > 44.0 else "CENTRO")
        marking_style = "—"
        headline = ""
        advice: list[str] = []
        highlight_zone: Optional[dict[str, Any]] = None

        if in_corner or (raw_t == "CORNER") or (on_touchline and (bx <= 9.0 or bx >= 96.0) and len(box_def) >= 5):
            sp_type = "CORNER"
            icon = "🚩"
            label_it = f"Calcio d'Angolo ({side_lbl})"
            # Near post vs Far post vs Edge of box breakdown
            near_post_y = 24.0 if by < 34.0 else 44.0
            far_post_y = 44.0 if by < 34.0 else 24.0
            np_def = sum(1 for x, y in box_def if abs(y - near_post_y) <= 8.5 and abs(x - goal_x) <= 10.0)
            fp_def = sum(1 for x, y in box_def if abs(y - far_post_y) <= 9.0 and abs(x - goal_x) <= 12.5)
            six_def = sum(1 for x, y in box_def if abs(x - goal_x) <= 7.0 and 24.0 <= y <= 44.0)
            marking_style = "Zona / Mista (6-yard)" if six_def >= 3 else ("Marcatura a Uomo" if len(box_def) >= 4 else "Mista")
            headline = f"{att_name} batte da {side_lbl} · {len(box_att)} att vs {len(box_def)} dif in area ({marking_style})"
            if fp_def <= 1 and len(box_def) >= 4:
                advice.append(f"🔥 2° Palo scoperto ({fp_def} difensori sul secondo palo contro {np_def} sul primo): attacca la traiettoria lunga a uscire!")
                highlight_zone = {"x": 8.0 if near_left_goal else 97.0, "y": far_post_y, "rx": 5.5, "ry": 6.5, "label": "2° PALO LIBERO"}
            elif len(edge_def) == 0 and len(box_def) >= 5:
                advice.append("🔥 Limite dell'area sguarnito (0 difensori tra 17–24m): schema rasoterra a rimorchio sul dischetto/limite!")
                highlight_zone = {"x": 20.5 if near_left_goal else 84.5, "y": 34.0, "rx": 5.5, "ry": 9.0, "label": "LIMITE AREA LIBERO"}
            else:
                advice.append(f"🎯 Densità difensiva alta ({len(box_def)} in area): valuta blocco/velo sul 1° palo o corner corto per muovere la linea.")
                highlight_zone = {"x": 9.0 if near_left_goal else 96.0, "y": near_post_y, "rx": 5.0, "ry": 6.0, "label": "ZONA 1° PALO"}
            if len(rest_def) <= 2:
                advice.append(f"⚠️ Copertura preventiva ridotta ({len(rest_def)} uomini dietro): alto rischio contropiede avversario su respinta!")
            else:
                advice.append(f"🛡️ Copertura preventiva solida ({len(rest_def)} giocatori a protezione delle transizioni).")

        elif raw_t == "GOAL_KICK" or (in_six_yard and len(box_att) <= 3):
            sp_type = "GOAL_KICK"
            icon = "🧤"
            label_it = "Rimessa dal Fondo / Costruzione"
            # Opponent pressing players inside kicking team's defensive third
            opp_press = sum(1 for x, y in def_pts if abs(x - goal_x) <= 34.0)
            own_build = sum(1 for x, y in att_pts if abs(x - goal_x) <= 34.0)
            left_free = sum(1 for x, y in att_pts if abs(x - goal_x) <= 38.0 and y < 26.0) - sum(1 for x, y in def_pts if abs(x - goal_x) <= 38.0 and y < 26.0)
            right_free = sum(1 for x, y in att_pts if abs(x - goal_x) <= 38.0 and y > 42.0) - sum(1 for x, y in def_pts if abs(x - goal_x) <= 38.0 and y > 42.0)
            marking_style = "Pressing Alto" if opp_press >= 4 else ("Blocco Medio" if opp_press >= 2 else "Attesa Bassa")
            headline = f"Costruzione {att_name} ({own_build} giocatori bassi) vs {marking_style} {def_name} ({opp_press} pressanti)"
            if opp_press >= 4:
                advice.append(f"⚡ {def_name} porta {opp_press} uomini in pressing alto: attira la pressione e cerca l'uomo libero alle spalle del 1° pressing o lancio sull'esterno alto!")
                highlight_zone = {"x": 38.0 if near_left_goal else 67.0, "y": 34.0, "rx": 9.0, "ry": 14.0, "label": "SPAZIO DIETRO PRESSING"}
            else:
                best_flank = "SX" if left_free >= right_free else "DX"
                fy = 15.0 if best_flank == "SX" else 53.0
                advice.append(f"✅ Uscita pulita da dietro disponibile: superiorità sul corridoio {best_flank} — conduzione centrale per fissare il primo attaccante.")
                highlight_zone = {"x": 28.0 if near_left_goal else 77.0, "y": fy, "rx": 8.0, "ry": 8.5, "label": f"USCITA LIBERA {best_flank}"}

        elif raw_t == "THROW_IN" or (on_touchline and not in_corner):
            sp_type = "THROW_IN"
            icon = "🤾"
            zone_x_lbl = "Difensiva" if (bx < 32.0 or bx > 73.0) else "Centrocampo"
            if (att_side == "l" and bx >= 70.0) or (att_side == "r" and bx <= 35.0):
                zone_x_lbl = "Offensiva"
            label_it = f"Rimessa Laterale ({zone_x_lbl} {side_lbl})"
            near_att = sum(1 for x, y in att_pts if math.hypot(x - bx, y - by) <= 18.0)
            near_def = sum(1 for x, y in def_pts if math.hypot(x - bx, y - by) <= 18.0)
            weak_y = 54.0 if by < 34.0 else 14.0
            far_def = sum(1 for x, y in def_pts if abs(y - weak_y) <= 16.0)
            marking_style = f"Densità {near_att}v{near_def} in zona palla"
            headline = f"{att_name} batte da {side_lbl} ({zone_x_lbl}) · {near_att} vs {near_def} nei 18m"
            if far_def <= 2 and near_def >= 3:
                avv_lbl = "1 avversario" if far_def == 1 else f"{far_def} avversari"
                advice.append(f"↔️ Densità tutta sul lato palla ({near_def} difensori): solo {avv_lbl} sul lato debole — scarico corto e cambio gioco immediato!")
                highlight_zone = {"x": float(np.clip(bx + (10 if att_side == "l" else -10), 15, 90)), "y": weak_y, "rx": 9.0, "ry": 9.0, "label": "LATO DEBOLE APERTO"}
            elif near_att > near_def:
                advice.append(f"⚡ Superiorità numerica locale ({near_att}v{near_def}): gioca sullo scarico corto e attacca il mezzo spazio lungo linea.")
                highlight_zone = {"x": float(np.clip(bx + (12 if att_side == "l" else -12), 12, 93)), "y": 19.0 if by < 34.0 else 49.0, "rx": 7.0, "ry": 6.5, "label": "MEZZO SPAZIO"}
            else:
                advice.append(f"🛡️ Marcatura stretta ({near_att}v{near_def}): serve movimento a incrociare (corto-lungo) o appoggio al portiere/centrale per ripulire il possesso.")
                highlight_zone = {"x": float(np.clip(bx, 12, 93)), "y": float(np.clip(by, 8, 60)), "rx": 7.0, "ry": 6.0, "label": "ZONA PRESSIONE"}

        elif at_pen_spot and len(box_def) <= 2:
            sp_type = "PENALTY"
            icon = "⚽"
            label_it = "Calcio di Rigore"
            headline = f"Rigore per {att_name} — area libera, focus ribattuta al limite"
            advice.append("⚡ Posizionamento aggressivo sul limite dell'area per la ribattuta immediata.")
            highlight_zone = {"x": bx, "y": by, "rx": 5.0, "ry": 5.0, "label": "DISCHETTO"}

        elif at_center and t1 <= 10.0:
            sp_type = "KICK_OFF"
            icon = "⚽"
            label_it = "Calcio d'Inizio"
            headline = f"Ripresa da centrocampo — struttura iniziale {fr.get('def_form', '—')}"
            advice.append("📐 Osserva lo scaglionamento iniziale e la prima pressione sulla linea dei difensori centrali.")

        else:
            # Free Kick (Attacking third vs Midfield vs Defensive)
            in_att_third = (att_side == "l" and bx >= 68.0) or (att_side == "r" and bx <= 37.0)
            sp_type = "FREE_KICK"
            icon = "🎯"
            label_it = f"Punizione {'Trequarti / Area' if in_att_third else 'Manovrata'} ({side_lbl})"
            def_xs = sorted([p[0] for p in def_pts])
            if def_xs:
                line_x = def_xs[min(2, len(def_xs) - 1)] if near_left_goal else def_xs[max(0, len(def_xs) - 3)]
                depth_behind = abs(line_x - goal_x)
            else:
                depth_behind = 16.0
            marking_style = f"Linea a {depth_behind:.0f}m · {len(box_def)} in area"
            headline = f"Punizione {att_name} a {abs(bx - goal_x):.0f}m dalla porta · {len(box_att)} att vs {len(box_def)} dif"
            if in_att_third and depth_behind >= 17.0:
                advice.append(f"🔥 Linea difensiva alta ({depth_behind:.0f}m dalla porta): palla tagliata a rientrare alle spalle dei centrali sul 2° palo!")
                highlight_zone = {"x": 10.0 if near_left_goal else 95.0, "y": 34.0, "rx": 6.0, "ry": 12.0, "label": "PROFONDITÀ DIETRO LINEA"}
            elif in_att_third:
                advice.append(f"🎯 Difesa schiacciata in area ({len(box_def)} uomini): libera il tiratore sul limite o cerca combinazione corta per spostare la barriera.")
                highlight_zone = {"x": 20.0 if near_left_goal else 85.0, "y": 34.0, "rx": 6.0, "ry": 9.0, "label": "ZONA LIMITE"}
            else:
                advice.append("⚡ Ripresa veloce in zona centrale: guarda subito il taglio tra terzino e centrale sul lato opposto prima che il blocco si ricompatti.")
                highlight_zone = {"x": float(np.clip(bx + (18 if att_side == "l" else -18), 14, 91)), "y": 20.0 if by > 34.0 else 48.0, "rx": 8.0, "ry": 8.0, "label": "CAMBIO GIOCO RAPIDO"}

        analyzed.append({
            "id": f"sp_{idx+1}",
            "type": sp_type,
            "icon": icon,
            "label_it": label_it,
            "side": side_lbl,
            "t_start": round(t0, 2),
            "t_kick": round(t1, 2),
            "t_jump": round(max(0.0, t1 - 2.0), 2),
            "duration_s": round(float(ev["duration_s"]), 1),
            "ball_xy": [round(bx, 1), round(by, 1)],
            "attacking_team": att_name,
            "defending_team": def_name,
            "box_att": len(box_att),
            "box_def": len(box_def),
            "rest_def": len(rest_def),
            "marking_style": marking_style,
            "headline": headline,
            "advice": advice,
            "highlight_zone": highlight_zone,
        })

    return analyzed


def build_tactical_insights(board: dict[str, Any]) -> dict[str, Any]:
    """Compute time-synced Live Tactical Suggestions + Set-Piece ('Palle Inattive') Analysis
    for any 2D Tactical Board (pure Player + Ball geometry, ZERO posture needed!)."""
    frames = board.get("frames", [])
    meta = board.get("meta", {})
    if not frames:
        return {"set_pieces": [], "live_cues": [], "summary": {}}

    t_left = meta.get("team_left") or "Squadra SX"
    t_right = meta.get("team_right") or "Squadra DX"
    ball_hires = board.get("ball_hires") or []
    bh_t = np.array([float(p[0]) for p in ball_hires], dtype=np.float64) if ball_hires else np.zeros(0)

    set_pieces = analyze_set_pieces(board)

    # Build smooth 2.5-second live tactical commentary windows across the entire board!
    live_cues: list[dict[str, Any]] = []
    t_min = float(frames[0]["t"])
    t_max = float(frames[-1]["t"])
    f_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
    win_sec = 2.5

    vuln_counter: Counter[str] = Counter()
    form_counter: Counter[str] = Counter()

    cur_t = t_min
    while cur_t <= t_max + 0.01:
        t_end = min(t_max + 0.5, cur_t + win_sec)
        t_mid = 0.5 * (cur_t + t_end)
        fr = _nearest_frame(frames, f_times, t_mid)
        if fr is None:
            cur_t += win_sec
            continue

        # Check if we are currently inside a Set-Piece window!
        active_sp = next((sp for sp in set_pieces if (sp["t_start"] - 1.5) <= t_mid <= (sp["t_kick"] + 2.8)), None)
        if active_sp is not None:
            live_cues.append({
                "t0": round(cur_t, 2),
                "t1": round(t_end, 2),
                "phase": f"{active_sp['icon']} Palla Inattiva · {active_sp['label_it']}",
                "phase_kind": "set_piece",
                "headline": active_sp["headline"],
                "bullets": active_sp["advice"],
                "metrics": {
                    "def_form": fr.get("def_form") or "Palla Ferma",
                    "block_h": active_sp["marking_style"],
                    "gap_dm": fr.get("gap_dm"),
                    "block_width": None,
                    "depth_behind": None,
                },
                "set_piece_id": active_sp["id"],
            })
            cur_t += win_sec
            continue

        def_key = fr.get("def_team", "team_right")
        def_side = "r" if def_key == "team_right" else "l"
        att_side = "l" if def_side == "r" else "r"
        def_name = t_right if def_side == "r" else t_left
        att_name = t_left if def_side == "r" else t_right
        def_form = fr.get("def_form") or "4-4-2"
        block_h = fr.get("block_h") or "Blocco Medio"
        gap_dm = float(fr.get("gap_dm") or 0.0)
        form_counter[f"{def_name}: {def_form} ({block_h})"] += 1

        def_pts = _outfield_xy(fr, def_side)
        att_pts = _outfield_xy(fr, att_side)
        b_xyz = _ball_xy_at(ball_hires, bh_t, fr.get("b"), t_mid)
        bx, by, bz = b_xyz if b_xyz is not None else (52.5, 34.0, 0.0)

        # Geometric compactness & depth metrics
        if len(def_pts) >= 4:
            ys = [p[1] for p in def_pts]
            xs = sorted([p[0] for p in def_pts])
            block_width = float(np.percentile(ys, 92) - np.percentile(ys, 8))
            back_x = float(fr.get("back_x") or (xs[-2] if def_side == "r" else xs[1]))
            depth_behind = (PITCH_LENGTH - back_x) if def_side == "r" else back_x
            # Space on weak side (opposite to ball)
            weak_y_top = by > 34.0
            weak_space = (min(ys) if weak_y_top else (PITCH_WIDTH - max(ys)))
        else:
            block_width = 40.0
            depth_behind = 22.0
            weak_space = 10.0

        # Local numerical balance near ball (within 16m)
        att_near = sum(1 for x, y in att_pts if math.hypot(x - bx, y - by) <= 16.0)
        def_near = sum(1 for x, y in def_pts if math.hypot(x - bx, y - by) <= 16.0)

        # Determine pitch phase from ball position in attacking direction
        att_prog = bx if att_side == "l" else (PITCH_LENGTH - bx)
        if bz >= 2.2:
            phase = "✈️ Palla Aerea / Lancio Lungo"
            phase_kind = "aerial"
        elif att_prog >= 70.0:
            phase = "🔥 Rifinitura / Ultimo Terzo"
            phase_kind = "attack"
        elif att_prog <= 34.0:
            phase = "🧱 Costruzione dal Basso"
            phase_kind = "buildup"
        else:
            phase = "⚙️ Sviluppo / Consolidamento"
            phase_kind = "midfield"

        ball_lane = "Fascia SX" if by < 15.0 else ("Mezzo Spazio SX" if by < 26.0 else ("Corridoio Centrale" if by < 42.0 else ("Mezzo Spazio DX" if by < 53.0 else "Fascia DX")))
        headline = f"{att_name} in {ball_lane} contro {def_name} in {def_form} ({block_h})"

        bullets: list[str] = []
        if gap_dm >= 11.2:
            bullets.append(f"🔥 Spazio tra le linee APERTO (gap Dif–Cen = {gap_dm:.1f}m): verticalizza rasoterra nei mezzi spazi sul trequartista tra le linee!")
            vuln_counter["Spazio tra le linee (Gap Dif–Cen > 11m)"] += 1
        elif gap_dm > 0 and gap_dm <= 7.5 and att_prog >= 55.0:
            bullets.append(f"🔒 Blocco molto corto tra i reparti (gap {gap_dm:.1f}m): difficile filtrare dentro — muovi la linea in ampiezza prima di imbucare.")

        if block_width <= 36.0 and weak_space >= 13.0:
            opp_side = "SX" if by > 34.0 else "DX"
            bullets.append(f"↔️ Blocco stretto ({block_width:.0f}m): {weak_space:.0f}m liberi sul lato debole {opp_side} — ideale per cambio gioco rapido sull'esterno!")
            vuln_counter["Lato Debole scoperto (blocco stretto)"] += 1

        if depth_behind >= 31.0:
            bullets.append(f"🚀 Linea difensiva alta ({depth_behind:.0f}m di profondità alle spalle): attacca lo spazio con taglio diretto alle spalle del difensore esterno!")
            vuln_counter["Profondità alle spalle della linea alta"] += 1

        if att_near >= def_near + 2 and att_near >= 3:
            bullets.append(f"⚡ Superiorità numerica in zona palla ({att_near}v{def_near}): sfrutta l'uomo libero con scarico rapido o triangolazione.")
        elif def_near >= att_near + 2 and def_near >= 3:
            bullets.append(f"🛡️ Forte densità difensiva di {def_name} in zona palla ({def_near}v{att_near}): evita il dribbling nel traffico, gioca fuori pressione.")

        if not bullets:
            bullets.append(f"📐 Struttura {def_form} equilibrata ({block_h}, ampiezza {block_width:.0f}m): cerca fissaggio su un corridoio per aprire il mezzo spazio opposto.")

        live_cues.append({
            "t0": round(cur_t, 2),
            "t1": round(t_end, 2),
            "phase": phase,
            "phase_kind": phase_kind,
            "headline": headline,
            "bullets": bullets[:3],
            "metrics": {
                "def_form": def_form,
                "block_h": block_h,
                "gap_dm": round(gap_dm, 1) if gap_dm > 0 else None,
                "block_width": round(block_width, 1),
                "depth_behind": round(depth_behind, 1),
                "ball_zone": ball_lane,
                "overload": f"{att_near}v{def_near}",
            },
            "set_piece_id": None,
        })
        cur_t += win_sec

    sp_counts = Counter(sp["type"] for sp in set_pieces)
    summary = {
        "total_set_pieces": len(set_pieces),
        "set_piece_counts": dict(sp_counts),
        "top_vulnerabilities": [{"label": k, "windows": v} for k, v in vuln_counter.most_common(3)],
        "dominant_structures": [{"label": k, "windows": v} for k, v in form_counter.most_common(3)],
    }
    return {
        "set_pieces": set_pieces,
        "live_cues": live_cues,
        "summary": summary,
    }
