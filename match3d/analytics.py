"""Player identity assignment (11v11 + referee), tactical event extraction, and comprehensive per-player statistics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

from .pitch_model import PITCH_LENGTH, PITCH_WIDTH


def _team_slots_for_frame(preset_team: dict[str, Any], defending_left: bool) -> list[dict[str, Any]]:
    """Return player slot descriptors with normalized formation anchors in pitch coordinates."""
    slots = []
    for p in preset_team["players"]:
        ax = float(p["ax"])
        ay = float(p["ay"])
        # ax is fraction from own goal [0..1]; flip when defending right goal
        norm_x = ax if defending_left else (1.0 - ax)
        # ay is fraction from top (y=0) to bottom (y=68); if swapped sides in 2nd half, flanks mirror vertically!
        norm_y = ay if defending_left == (preset_team.get("_default_left", True)) else (1.0 - ay)
        slots.append({**p, "norm_x": norm_x, "norm_y": norm_y})
    return slots


def assign_named_players(
    raw_tracks: list[dict[str, Any]],
    n_frames: int,
    dt: float,
    preset: dict[str, Any],
    halftime_frame: int | None = None,
) -> dict[str, Any]:
    """Consolidate metric tracklets into persistent 22 named players (11v11) + 1 referee.

    Returns a clean dictionary containing per-entity trajectories:
      entities[uid] = {
        id, team_key ('team_left' | 'team_right' | 'referee'), team_name, num, name, short, role,
        jersey_hex, shorts_hex, accent_hex, is_gk,
        xs (n_frames,), ys (n_frames,), vx (n_frames,), vy (n_frames,), speed_ms (n_frames,),
        observed (n_frames,) bool
      }
    """
    team_left_meta = {**preset["team_left"], "_default_left": True}
    team_right_meta = {**preset["team_right"], "_default_left": False}
    ref_meta = preset["referee"]

    # Partition tracks by group
    by_team: dict[str, list[dict[str, Any]]] = {
        "team_left": [],
        "team_right": [],
        "gk_left": [],
        "gk_right": [],
        "referee": [],
    }
    for tr in raw_tracks:
        t = tr["team"]
        if t in by_team:
            by_team[t].append(tr)

    # Compute per-frame outfield bounding box (min/max x and y) for each team to get invariant relative coordinates (rx, ry)
    def compute_relative_block_coords(tracks_team: list[dict[str, Any]], is_left_1st: bool) -> list[tuple[float, float]]:
        if not tracks_team:
            return []
        xs_mat = np.stack([t["xs"] for t in tracks_team], axis=0)  # (T, F)
        ys_mat = np.stack([t["ys"] for t in tracks_team], axis=0)

        # Evaluate relative coordinates primarily in 1st half (before halftime_frame if present)
        f_end = halftime_frame if (halftime_frame is not None and halftime_frame > 30) else n_frames
        xs_sub = xs_mat[:, :f_end]
        ys_sub = ys_mat[:, :f_end]

        rel_coords = []
        with np.errstate(all="ignore"):
            col_xmin = np.nanpercentile(xs_sub, 8, axis=0)
            col_xmax = np.nanpercentile(xs_sub, 92, axis=0)
            col_ymin = np.nanpercentile(ys_sub, 8, axis=0)
            col_ymax = np.nanpercentile(ys_sub, 92, axis=0)
        xspan = np.maximum(18.0, col_xmax - col_xmin)
        yspan = np.maximum(22.0, col_ymax - col_ymin)

        for ti in range(len(tracks_team)):
            valid = ~np.isnan(xs_sub[ti])
            if valid.sum() < 5:
                # Fallback to all frames
                valid_all = ~np.isnan(xs_mat[ti])
                mx = float(np.nanmean(xs_mat[ti])) / PITCH_LENGTH if valid_all.any() else (0.35 if is_left_1st else 0.65)
                my = float(np.nanmean(ys_mat[ti])) / PITCH_WIDTH if valid_all.any() else 0.5
                rel_coords.append((mx, my))
                continue
            rx = (xs_sub[ti, valid] - col_xmin[valid]) / xspan[valid]
            ry = (ys_sub[ti, valid] - col_ymin[valid]) / yspan[valid]
            # Scale back into pitch-like [0.15..0.75] depth from own goal
            rx_m = float(np.clip(np.nanmedian(rx), 0.0, 1.0))
            ry_m = float(np.clip(np.nanmedian(ry), 0.0, 1.0))
            if is_left_1st:
                # 0 = deepest defender (~0.21), 1 = highest forward (~0.68)
                ax = 0.19 + 0.50 * rx_m
            else:
                # Defending right goal: highest x is deepest defender (ax ~ 0.21), lowest x is forward (ax ~ 0.68)
                ax = 0.19 + 0.50 * (1.0 - rx_m)
            ay = 0.12 + 0.76 * ry_m
            rel_coords.append((ax, ay))
        return rel_coords

    entities: dict[str, dict[str, Any]] = {}

    def _check_bidirectional_fit(
        slot_x: np.ndarray,
        slot_y: np.ndarray,
        slot_o: np.ndarray,
        tr_x: np.ndarray,
        tr_y: np.ndarray,
        tr_v: np.ndarray,
        max_trim_overlap: int = 4,
    ) -> tuple[bool, float]:
        """Verify near-zero overlap (trimming <=4 boundary coasting frames) AND bidirectional physical reachability."""
        n_ov = int((tr_v & slot_o).sum())
        if n_ov > max_trim_overlap:
            return False, 1e9
        eff_v = tr_v & (~slot_o)
        tr_f = np.where(eff_v)[0]
        if tr_f.size < 4:
            return False, 1e9
        exist_f = np.where(slot_o)[0]
        if exist_f.size == 0:
            return True, 0.0

        f0, f1 = int(tr_f[0]), int(tr_f[-1])
        total_pen = 0.0
        n_bounds = 0

        before = exist_f[exist_f < f0]
        if before.size > 0:
            bf = int(before[-1])
            gap_s = max(dt, (f0 - bf) * dt)
            d_jump = math.hypot(float(tr_x[f0] - slot_x[bf]), float(tr_y[f0] - slot_y[bf]))
            # Physical sprint speed bound (<= 6.2 m/s) while allowing real 10-25s off-screen transitions (up to 68m)
            max_reach = min(68.0, 2.2 + 6.2 * gap_s)
            if d_jump > max_reach:
                return False, 1e9
            total_pen += d_jump / (1.0 + 0.35 * gap_s)
            n_bounds += 1

        after = exist_f[exist_f > f1]
        if after.size > 0:
            af = int(after[0])
            gap_s = max(dt, (af - f1) * dt)
            d_jump = math.hypot(float(slot_x[af] - tr_x[f1]), float(slot_y[af] - tr_y[f1]))
            max_reach = min(68.0, 2.2 + 6.2 * gap_s)
            if d_jump > max_reach:
                return False, 1e9
            total_pen += d_jump / (1.0 + 0.35 * gap_s)
            n_bounds += 1

        return True, (total_pen / max(1, n_bounds)) + 0.25 * n_ov

    def _consolidate_non_overlapping(tracks_in: list[dict[str, Any]], max_chains: int) -> list[dict[str, Any]]:
        """Iteratively merge strictly non-overlapping same-team tracklets with lowest bidirectional kinematic cost."""
        chains: list[dict[str, Any]] = []
        for tr in tracks_in:
            chains.append(
                {
                    "xs": tr["xs"].copy(),
                    "ys": tr["ys"].copy(),
                    "obs": ~np.isnan(tr["xs"]),
                    "n_valid": int((~np.isnan(tr["xs"])).sum()),
                }
            )
        chains.sort(key=lambda c: c["n_valid"], reverse=True)

        # Iteratively merge the single best physically feasible non-overlapping pair until <= max_chains or no close pair
        while len(chains) > 1:
            best_pair = None
            best_cost = 1e9
            # Tighter threshold once we're already at <= max_chains (only stitch obvious same-player breaks)
            cost_cap = 14.0 if len(chains) > max_chains else 5.5
            for i in range(len(chains)):
                for j in range(i + 1, len(chains)):
                    ok, c_val = _check_bidirectional_fit(
                        chains[i]["xs"],
                        chains[i]["ys"],
                        chains[i]["obs"],
                        chains[j]["xs"],
                        chains[j]["ys"],
                        chains[j]["obs"],
                    )
                    if ok and c_val < best_cost:
                        best_cost = c_val
                        best_pair = (i, j)
            if best_pair is None or best_cost > cost_cap:
                break
            i, j = best_pair
            fill = chains[j]["obs"] & (~chains[i]["obs"])
            chains[i]["xs"][fill] = chains[j]["xs"][fill]
            chains[i]["ys"][fill] = chains[j]["ys"][fill]
            chains[i]["obs"] |= fill
            chains[i]["n_valid"] = int(chains[i]["obs"].sum())
            chains.pop(j)

        chains.sort(key=lambda c: c["n_valid"], reverse=True)
        return chains

    def build_team_entities(team_key: str, meta: dict[str, Any], is_left_1st: bool) -> None:
        gk_key = "gk_left" if is_left_1st else "gk_right"
        raw_out_tracks = sorted(by_team[team_key], key=lambda t: t["n_valid"], reverse=True)
        gk_tracks = sorted(by_team[gk_key], key=lambda t: t["n_valid"], reverse=True)

        players_cfg = meta["players"]
        gk_cfg = [p for p in players_cfg if p["role"] == "GK"][0]
        out_cfgs = [p for p in players_cfg if p["role"] != "GK"]

        # 1. Consolidate Goalkeeper track into 1 persistent entity (strictly non-overlapping + smooth)
        gk_xs = np.full(n_frames, np.nan, dtype=np.float32)
        gk_ys = np.full(n_frames, np.nan, dtype=np.float32)
        gk_obs = np.zeros(n_frames, dtype=bool)
        for tr in gk_tracks:
            valid = ~np.isnan(tr["xs"]) & (~gk_obs)
            if not valid.any():
                continue
            ok_gk, _ = _check_bidirectional_fit(gk_xs, gk_ys, gk_obs, tr["xs"], tr["ys"], valid)
            if ok_gk or not gk_obs.any():
                gk_xs[valid] = tr["xs"][valid]
                gk_ys[valid] = tr["ys"][valid]
                gk_obs[valid] = True

        # Fill off-screen GK frames smoothly (hold near goal line / 6-yard box edge)
        gk_xs, gk_ys = _fill_offscreen_gk(gk_xs, gk_ys, is_left_1st, halftime_frame, n_frames, dt=dt)
        gk_uid = f"{team_key}_gk_{gk_cfg['num']}"
        entities[gk_uid] = _finalize_entity(
            uid=gk_uid,
            team_key=team_key,
            meta=meta,
            p_cfg=gk_cfg,
            xs=gk_xs,
            ys=gk_ys,
            obs=gk_obs,
            dt=dt,
            is_gk=True,
        )

        # 2. Consolidate non-overlapping outfield tracklets & match to 10 formation slots via Hungarian assignment
        n_slots = len(out_cfgs)
        slot_xs = [np.full(n_frames, np.nan, dtype=np.float32) for _ in range(n_slots)]
        slot_ys = [np.full(n_frames, np.nan, dtype=np.float32) for _ in range(n_slots)]
        slot_obs = [np.zeros(n_frames, dtype=bool) for _ in range(n_slots)]

        out_tracks = _consolidate_non_overlapping(raw_out_tracks, max_chains=n_slots)

        if out_tracks:
            rel_coords = compute_relative_block_coords(out_tracks, is_left_1st)
            primary_indices = list(range(min(n_slots, len(out_tracks))))

            cost = np.zeros((len(primary_indices), n_slots), dtype=np.float64)
            for r, ti in enumerate(primary_indices):
                tx, ty = rel_coords[ti]
                for c, cfg in enumerate(out_cfgs):
                    # Weight lateral flank (y) slightly stronger than depth (x) since wings rarely swap flanks completely
                    cost[r, c] = math.hypot((tx - cfg["ax"]) * 1.0, (ty - cfg["ay"]) * 1.45)

            rows, cols = linear_sum_assignment(cost)
            assigned_tracks = set()
            for r, c in zip(rows, cols):
                ti = primary_indices[r]
                tr = out_tracks[ti]
                v = ~np.isnan(tr["xs"])
                slot_xs[c][v] = tr["xs"][v]
                slot_ys[c][v] = tr["ys"][v]
                slot_obs[c][v] = True
                assigned_tracks.add(ti)

            # Place any remaining extra short tracklets ONLY with ZERO temporal overlap AND bidirectional reachability
            for ti, tr in enumerate(out_tracks):
                if ti in assigned_tracks:
                    continue
                v = ~np.isnan(tr["xs"])
                if v.sum() < 4:
                    continue
                tx, ty = rel_coords[ti]
                best_c = None
                best_cost = 1e9
                for c, cfg in enumerate(out_cfgs):
                    ok_fit, cont_d = _check_bidirectional_fit(slot_xs[c], slot_ys[c], slot_obs[c], tr["xs"], tr["ys"], v)
                    if not ok_fit:
                        continue
                    role_d = math.hypot((tx - cfg["ax"]) * 1.0, (ty - cfg["ay"]) * 1.45)
                    sc = role_d + 0.14 * cont_d
                    if sc < best_cost:
                        best_cost = sc
                        best_c = c

                if best_c is not None:
                    fill = v & (~slot_obs[best_c])
                    slot_xs[best_c][fill] = tr["xs"][fill]
                    slot_ys[best_c][fill] = tr["ys"][fill]
                    slot_obs[best_c][fill] = True

        # Compute team centroid trajectory across frames to anchor any off-screen player smoothly
        all_obs_x = np.stack(slot_xs, axis=0)
        all_obs_y = np.stack(slot_ys, axis=0)
        with np.errstate(all="ignore"):
            team_cx = np.nanmean(all_obs_x, axis=0)
            team_cy = np.nanmean(all_obs_y, axis=0)
        team_cx = _interp_1d(team_cx, default=35.0 if is_left_1st else 70.0)
        team_cy = _interp_1d(team_cy, default=PITCH_WIDTH * 0.5)

        filled_xs = []
        filled_ys = []
        for c, cfg in enumerate(out_cfgs):
            xs_c, ys_c = _fill_offscreen_outfield(
                slot_xs[c],
                slot_ys[c],
                cfg,
                team_cx,
                team_cy,
                is_left_1st,
                halftime_frame,
                n_frames,
                dt=dt,
            )
            filled_xs.append(xs_c)
            filled_ys.append(ys_c)

        # Gentle unobserved-only de-collision pass so off-screen/prior players never overlap on top of tracked players
        fx_mat = np.stack(filled_xs, axis=0)
        fy_mat = np.stack(filled_ys, axis=0)
        fo_mat = np.stack(slot_obs, axis=0)
        min_sep = 1.25
        for f in range(n_frames):
            for a in range(n_slots):
                for b in range(a + 1, n_slots):
                    if fo_mat[a, f] and fo_mat[b, f]:
                        continue  # Never disturb two real observed detections!
                    dx = float(fx_mat[b, f] - fx_mat[a, f])
                    dy = float(fy_mat[b, f] - fy_mat[a, f])
                    d = math.hypot(dx, dy)
                    if d < min_sep:
                        if d < 1e-4:
                            dx, dy, d = 0.0, 1.0, 1.0
                        push = min_sep - d
                        ux, uy = dx / d, dy / d
                        if not fo_mat[a, f] and not fo_mat[b, f]:
                            fx_mat[a, f] -= 0.5 * push * ux
                            fy_mat[a, f] -= 0.5 * push * uy
                            fx_mat[b, f] += 0.5 * push * ux
                            fy_mat[b, f] += 0.5 * push * uy
                        elif not fo_mat[a, f]:
                            fx_mat[a, f] -= push * ux
                            fy_mat[a, f] -= push * uy
                        else:
                            fx_mat[b, f] += push * ux
                            fy_mat[b, f] += push * uy
        fx_mat = np.clip(fx_mat, 0.5, PITCH_LENGTH - 0.5)
        fy_mat = np.clip(fy_mat, 0.5, PITCH_WIDTH - 0.5)

        for c, cfg in enumerate(out_cfgs):
            uid = f"{team_key}_{cfg['num']}"
            entities[uid] = _finalize_entity(
                uid=uid,
                team_key=team_key,
                meta=meta,
                p_cfg=cfg,
                xs=fx_mat[c],
                ys=fy_mat[c],
                obs=slot_obs[c],
                dt=dt,
                is_gk=False,
            )

    build_team_entities("team_left", team_left_meta, is_left_1st=True)
    build_team_entities("team_right", team_right_meta, is_left_1st=False)

    # 3. Referee entity (with bidirectional kinematic reachability so stray outlier tracks never cause jumps!)
    ref_xs = np.full(n_frames, np.nan, dtype=np.float32)
    ref_ys = np.full(n_frames, np.nan, dtype=np.float32)
    ref_obs = np.zeros(n_frames, dtype=bool)
    for tr in sorted(by_team["referee"], key=lambda t: t["n_valid"], reverse=True):
        fill = ~np.isnan(tr["xs"]) & (~ref_obs)
        if not fill.any():
            continue
        ok_ref, _ = _check_bidirectional_fit(ref_xs, ref_ys, ref_obs, tr["xs"], tr["ys"], fill)
        if ok_ref or not ref_obs.any():
            ref_xs[fill] = tr["xs"][fill]
            ref_ys[fill] = tr["ys"][fill]
            ref_obs[fill] = True
    ref_xs = _interp_1d(ref_xs, default=PITCH_LENGTH * 0.5)
    ref_ys = _interp_1d(ref_ys, default=PITCH_WIDTH * 0.48)
    if n_frames >= 9:
        ref_xs = savgol_filter(ref_xs, 7, 2).astype(np.float32)
        ref_ys = savgol_filter(ref_ys, 7, 2).astype(np.float32)
    entities["referee"] = _finalize_entity(
        uid="referee",
        team_key="referee",
        meta={"name": "Official", "short": "REF", "jersey_hex": ref_meta["jersey_hex"], "shorts_hex": ref_meta["shorts_hex"], "accent_hex": "#111827", "gk_hex": ref_meta["jersey_hex"]},
        p_cfg={"num": 0, "name": ref_meta["name"], "short": "Referee", "role": "REF"},
        xs=ref_xs,
        ys=ref_ys,
        obs=ref_obs,
        dt=dt,
        is_gk=False,
    )

    return entities


def _interp_1d(arr: np.ndarray, default: float) -> np.ndarray:
    valid = np.where(~np.isnan(arr))[0]
    if valid.size == 0:
        return np.full(len(arr), default, dtype=np.float32)
    if valid.size == 1:
        return np.full(len(arr), float(arr[valid[0]]), dtype=np.float32)
    return np.interp(np.arange(len(arr)), valid, arr[valid]).astype(np.float32)


def _fill_offscreen_gk(
    xs: np.ndarray,
    ys: np.ndarray,
    is_left_1st: bool,
    halftime_frame: int | None,
    n_frames: int,
    dt: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    # Build smooth tactical prior for GK (stands ~6-10m off own goal line)
    prior_x = np.full(n_frames, 7.5 if is_left_1st else PITCH_LENGTH - 7.5, dtype=np.float32)
    if halftime_frame is not None:
        prior_x[halftime_frame:] = PITCH_LENGTH - 7.5 if is_left_1st else 7.5
    prior_y = np.full(n_frames, PITCH_WIDTH * 0.5, dtype=np.float32)
    return _blend_with_prior(xs, ys, prior_x, prior_y, max_interp_gap=max(20, int(round(8.0 / max(dt, 1e-3)))))


def _fill_offscreen_outfield(
    xs: np.ndarray,
    ys: np.ndarray,
    cfg: dict[str, Any],
    team_cx: np.ndarray,
    team_cy: np.ndarray,
    is_left_1st: bool,
    halftime_frame: int | None,
    n_frames: int,
    dt: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    # Compute smooth formation offset relative to team centroid
    ax = float(cfg["ax"]) - 0.42  # offset relative to average outfield depth (~0.42)
    ay = (float(cfg["ay"]) - 0.50) * 56.0

    sign_x = np.full(n_frames, 1.0 if is_left_1st else -1.0, dtype=np.float32)
    sign_y = np.ones(n_frames, dtype=np.float32)
    if halftime_frame is not None:
        sign_x[halftime_frame:] *= -1.0
        sign_y[halftime_frame:] *= -1.0

    prior_x = np.clip(team_cx + sign_x * (ax * 48.0), 3.0, PITCH_LENGTH - 3.0)
    prior_y = np.clip(PITCH_WIDTH * 0.5 + sign_y * ay + 0.35 * (team_cy - PITCH_WIDTH * 0.5), 2.5, PITCH_WIDTH - 2.5)
    return _blend_with_prior(xs, ys, prior_x, prior_y, max_interp_gap=max(15, int(round(4.5 / max(dt, 1e-3)))))


def _blend_with_prior(
    xs: np.ndarray,
    ys: np.ndarray,
    prior_x: np.ndarray,
    prior_y: np.ndarray,
    max_interp_gap: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate short gaps smoothly; blend longer off-screen stretches gently toward tactical prior."""
    n = len(xs)
    valid = np.where(~np.isnan(xs))[0]
    if valid.size == 0:
        return prior_x.copy(), prior_y.copy()

    ox = xs.copy()
    oy = ys.copy()

    # Fill internal gaps
    for k in range(len(valid) - 1):
        f0, f1 = int(valid[k]), int(valid[k + 1])
        gap = f1 - f0
        if gap <= 1:
            continue
        x0, y0 = float(xs[f0]), float(ys[f0])
        x1, y1 = float(xs[f1]), float(ys[f1])
        for f in range(f0 + 1, f1):
            u = (f - f0) / gap
            lx = x0 + u * (x1 - x0)
            ly = y0 + u * (y1 - y0)
            if gap <= max_interp_gap:
                ox[f], oy[f] = lx, ly
            else:
                # Smooth cosine blend toward formation prior in the middle of long off-screen gaps
                w_prior = 0.40 * math.sin(math.pi * u)
                ox[f] = (1.0 - w_prior) * lx + w_prior * float(prior_x[f])
                oy[f] = (1.0 - w_prior) * ly + w_prior * float(prior_y[f])

    # Leading & trailing off-screen edges
    f_first = int(valid[0])
    for f in range(0, f_first):
        w = min(1.0, (f_first - f) / 25.0)
        ox[f] = (1.0 - w) * float(xs[f_first]) + w * float(prior_x[f])
        oy[f] = (1.0 - w) * float(ys[f_first]) + w * float(prior_y[f])

    f_last = int(valid[-1])
    for f in range(f_last + 1, n):
        w = min(1.0, (f - f_last) / 25.0)
        ox[f] = (1.0 - w) * float(xs[f_last]) + w * float(prior_x[f])
        oy[f] = (1.0 - w) * float(ys[f_last]) + w * float(prior_y[f])

    # Final gentle smooth so transitions are silky in 3D
    if n >= 9:
        ox = savgol_filter(ox, 7, 2).astype(np.float32)
        oy = savgol_filter(oy, 7, 2).astype(np.float32)
    return np.clip(ox, 0.5, PITCH_LENGTH - 0.5), np.clip(oy, 0.5, PITCH_WIDTH - 0.5)


def _finalize_entity(
    uid: str,
    team_key: str,
    meta: dict[str, Any],
    p_cfg: dict[str, Any],
    xs: np.ndarray,
    ys: np.ndarray,
    obs: np.ndarray,
    dt: float,
    is_gk: bool,
) -> dict[str, Any]:
    vx = np.gradient(xs, dt).astype(np.float32)
    vy = np.gradient(ys, dt).astype(np.float32)
    spd = np.hypot(vx, vy).astype(np.float32)
    # Cap unphysical instantaneous velocity spikes (> 10.2 m/s = 36.7 km/h)
    over = spd > 10.2
    if over.any():
        scale = 10.2 / np.where(over, spd, 1.0)
        vx = np.where(over, vx * scale, vx)
        vy = np.where(over, vy * scale, vy)
        spd = np.minimum(spd, 10.2)

    return {
        "id": uid,
        "team_key": team_key,
        "team_name": meta["name"],
        "team_short": meta["short"],
        "num": int(p_cfg["num"]),
        "name": p_cfg["name"],
        "short": p_cfg["short"],
        "role": p_cfg["role"],
        "is_gk": is_gk,
        "jersey_hex": meta["gk_hex"] if is_gk else meta["jersey_hex"],
        "shorts_hex": meta["gk_hex"] if is_gk else meta["shorts_hex"],
        "accent_hex": meta["accent_hex"],
        "xs": xs,
        "ys": ys,
        "vx": vx,
        "vy": vy,
        "speed_ms": spd,
        "observed": obs,
    }


def extract_match_events_and_stats(
    entities: dict[str, dict[str, Any]],
    bx: np.ndarray,
    by: np.ndarray,
    bz: np.ndarray,
    dt: float,
    video_start_sec: float = 0.0,
    kickoff_video_sec: float = 0.0,
    halftime_frame: int | None = None,
) -> dict[str, Any]:
    """Compute per-player physical & technical stats, passing network, possession, and tactical events."""
    n_frames = len(bx)
    player_ids = [uid for uid, e in entities.items() if e["team_key"] in ("team_left", "team_right")]

    # Stack player positions (P, F)
    P = len(player_ids)
    px_mat = np.stack([entities[uid]["xs"] for uid in player_ids], axis=0)
    py_mat = np.stack([entities[uid]["ys"] for uid in player_ids], axis=0)
    obs_mat = np.stack([entities[uid]["observed"] for uid in player_ids], axis=0)
    teams = [entities[uid]["team_key"] for uid in player_ids]
    is_gk = [entities[uid]["is_gk"] for uid in player_ids]

    # 1. Per-frame Ball Possession Ownership (with low-altitude, kinematic impulse, & hysteresis gating)
    bvx = np.gradient(bx, dt)
    bvy = np.gradient(by, dt)
    bspd = np.hypot(bvx, bvy)
    # Velocity change magnitude between incoming and outgoing step (detects real kicks/first-time touches/blocks!)
    b_imp = np.zeros(n_frames, dtype=np.float32)
    if n_frames >= 3:
        dvx = np.diff(bx) / dt
        dvy = np.diff(by) / dt
        b_imp[1:-1] = np.hypot(dvx[1:] - dvx[:-1], dvy[1:] - dvy[:-1])

    owner_idx = np.full(n_frames, -1, dtype=np.int32)
    last_owner = -1
    for fi in range(n_frames):
        if bz[fi] > 2.3:
            # Airborne ball — no active ground touch
            continue
        dists = np.hypot(px_mat[:, fi] - bx[fi], py_mat[:, fi] - by[fi])
        eff_dists = np.where(obs_mat[:, fi], dists, dists + 4.5)
        nearest = int(np.argmin(eff_dists))
        nd = float(dists[nearest])
        rad = 3.6 if is_gk[nearest] else 2.85

        # Reject fly-by bystanders: if ball is traveling fast in a straight line without velocity impulse,
        # require close direct contact (< 1.35m) to claim a touch!
        if bspd[fi] > 10.5 and b_imp[fi] < 5.5 and nd > 1.35:
            last_owner = -1
            continue

        if nd <= rad:
            if last_owner != -1 and dists[last_owner] <= rad * 0.92 and nd > dists[last_owner] - 0.55:
                owner_idx[fi] = last_owner
            else:
                owner_idx[fi] = nearest
                last_owner = nearest
        else:
            last_owner = -1

    # Smooth out 1-frame noisy flickers in ownership
    for fi in range(1, n_frames - 1):
        if owner_idx[fi] != owner_idx[fi - 1] and owner_idx[fi - 1] == owner_idx[fi + 1] and owner_idx[fi - 1] != -1:
            owner_idx[fi] = owner_idx[fi - 1]

    # 2. Extract Touch Episodes, Passes, Carries, Recoveries, Shots, Saves
    episodes: list[dict[str, Any]] = []
    i = 0
    while i < n_frames:
        o = int(owner_idx[i])
        if o == -1:
            i += 1
            continue
        j = i
        while j < n_frames and int(owner_idx[j]) == o:
            j += 1
        # Merge if same player re-acquires within 0.45s without moving far
        if episodes and episodes[-1]["p_idx"] == o and (i - episodes[-1]["f_end"]) * dt <= 0.45:
            episodes[-1]["f_end"] = j - 1
            episodes[-1]["x_end"] = float(bx[j - 1])
            episodes[-1]["y_end"] = float(by[j - 1])
        else:
            episodes.append(
                {
                    "p_idx": o,
                    "uid": player_ids[o],
                    "team": teams[o],
                    "f_start": i,
                    "f_end": j - 1,
                    "x_start": float(bx[i]),
                    "y_start": float(by[i]),
                    "x_end": float(bx[j - 1]),
                    "y_end": float(by[j - 1]),
                }
            )
        i = j

    # Per-player counters
    stats_map: dict[str, dict[str, Any]] = {}
    for uid in player_ids:
        e = entities[uid]
        stats_map[uid] = {
            "id": uid,
            "team_key": e["team_key"],
            "team_name": e["team_name"],
            "team_short": e["team_short"],
            "num": e["num"],
            "name": e["name"],
            "short": e["short"],
            "role": e["role"],
            "is_gk": e["is_gk"],
            "touches": 0,
            "passes_attempted": 0,
            "passes_completed": 0,
            "pass_accuracy_pct": 0.0,
            "progressive_passes": 0,
            "box_entry_passes": 0,
            "carries": 0,
            "carry_distance_m": 0.0,
            "shots": 0,
            "shots_on_target": 0,
            "saves": 0,
            "recoveries": 0,
            "possession_sec": 0.0,
        }

    events: list[dict[str, Any]] = []
    pass_network: dict[tuple[str, str], int] = {}

    def fmt_clock(fi: int) -> str:
        t_match = max(0.0, (video_start_sec + fi * dt) - kickoff_video_sec)
        mm, ss = divmod(int(round(t_match)), 60)
        return f"{mm:02d}:{ss:02d}"

    def attacking_goal_x(team_key: str, fi: int) -> float:
        swapped = halftime_frame is not None and fi >= halftime_frame
        if team_key == "team_left":
            return 0.0 if swapped else PITCH_LENGTH
        return PITCH_LENGTH if swapped else 0.0

    for idx_ep, ep in enumerate(episodes):
        uid = ep["uid"]
        st = stats_map[uid]
        st["touches"] += 1
        ep_dur = (ep["f_end"] - ep["f_start"] + 1) * dt
        st["possession_sec"] += ep_dur

        carry_d = math.hypot(ep["x_end"] - ep["x_start"], ep["y_end"] - ep["y_start"])
        if carry_d >= 4.0 and ep_dur >= 0.4:
            st["carries"] += 1
            st["carry_distance_m"] += carry_d

        # Check transition to next episode -> Pass / Interception / Shot / Save
        if idx_ep + 1 < len(episodes):
            nxt = episodes[idx_ep + 1]
            gap_sec = (nxt["f_start"] - ep["f_end"]) * dt
            if gap_sec > 7.5:
                continue  # Play stopped (out of bounds / foul / goal kick reset)
            tx1, ty1 = ep["x_end"], ep["y_end"]
            tx2, ty2 = nxt["x_start"], nxt["y_start"]
            travel_d = math.hypot(tx2 - tx1, ty2 - ty1)
            travel_spd = travel_d / max(gap_sec, dt)
            opp_gx = attacking_goal_x(ep["team"], ep["f_end"])
            d_goal_start = math.hypot(opp_gx - tx1, PITCH_WIDTH * 0.5 - ty1)
            d_goal_end = math.hypot(opp_gx - tx2, PITCH_WIDTH * 0.5 - ty2)
            prog_m = d_goal_start - d_goal_end

            if nxt["uid"] == uid:
                continue

            # Check if this release is a SHOT toward opponent goal!
            in_shot_zone = d_goal_start < 28.0
            toward_goal_mouth = (d_goal_end < 11.0 and 25.0 <= ty2 <= 43.0 and prog_m > 4.0)
            is_shot = in_shot_zone and toward_goal_mouth and (travel_spd > 11.5 or entities[nxt["uid"]]["is_gk"])
            if is_shot and nxt["team"] != ep["team"]:
                st["shots"] += 1
                is_save = entities[nxt["uid"]]["is_gk"]
                if is_save:
                    st["shots_on_target"] += 1
                    stats_map[nxt["uid"]]["saves"] += 1
                events.append(
                    {
                        "type": "shot_saved" if is_save else "shot",
                        "frame": ep["f_end"],
                        "time_sec": round(ep["f_end"] * dt, 2),
                        "clock": fmt_clock(ep["f_end"]),
                        "team": ep["team"],
                        "player_id": uid,
                        "player_name": st["short"],
                        "target_id": nxt["uid"],
                        "target_name": stats_map[nxt["uid"]]["short"],
                        "x1": round(tx1, 1),
                        "y1": round(ty1, 1),
                        "x2": round(tx2, 1),
                        "y2": round(ty2, 1),
                        "distance_m": round(travel_d, 1),
                        "label": f"{st['short']} shot ({'saved by ' + stats_map[nxt['uid']]['short'] if is_save else 'blocked/cleared'})",
                    }
                )
                continue

            if travel_d >= 3.2:
                if nxt["team"] == ep["team"]:
                    # Completed Pass!
                    st["passes_attempted"] += 1
                    st["passes_completed"] += 1
                    if prog_m >= 9.0:
                        st["progressive_passes"] += 1
                    in_opp_box = (abs(opp_gx - tx2) <= 16.5) and (13.84 <= ty2 <= 54.16)
                    if in_opp_box and abs(opp_gx - tx1) > 16.5:
                        st["box_entry_passes"] += 1
                    edge = (uid, nxt["uid"])
                    pass_network[edge] = pass_network.get(edge, 0) + 1
                    if prog_m >= 14.0 or in_opp_box or travel_d >= 24.0:
                        events.append(
                            {
                                "type": "box_entry" if in_opp_box else "key_pass",
                                "frame": ep["f_end"],
                                "time_sec": round(ep["f_end"] * dt, 2),
                                "clock": fmt_clock(ep["f_end"]),
                                "team": ep["team"],
                                "player_id": uid,
                                "player_name": st["short"],
                                "target_id": nxt["uid"],
                                "target_name": stats_map[nxt["uid"]]["short"],
                                "x1": round(tx1, 1),
                                "y1": round(ty1, 1),
                                "x2": round(tx2, 1),
                                "y2": round(ty2, 1),
                                "distance_m": round(travel_d, 1),
                                "label": f"{st['short']} -> {stats_map[nxt['uid']]['short']} ({travel_d:.0f}m{' box entry' if in_opp_box else ' progressive'})",
                            }
                        )
                else:
                    # Incomplete Pass / Turnover + Opponent Recovery!
                    st["passes_attempted"] += 1
                    stats_map[nxt["uid"]]["recoveries"] += 1
                    if travel_d >= 6.0:
                        events.append(
                            {
                                "type": "recovery",
                                "frame": nxt["f_start"],
                                "time_sec": round(nxt["f_start"] * dt, 2),
                                "clock": fmt_clock(nxt["f_start"]),
                                "team": nxt["team"],
                                "player_id": nxt["uid"],
                                "player_name": stats_map[nxt["uid"]]["short"],
                                "x1": round(tx2, 1),
                                "y1": round(ty2, 1),
                                "label": f"{stats_map[nxt['uid']]['short']} wins possession from {st['short']}",
                            }
                        )
            elif nxt["team"] != ep["team"]:
                # Direct tackle / duel recovery
                stats_map[nxt["uid"]]["recoveries"] += 1

    # 3. Physical Metrics per Player (computed strictly on observed/tracked segments for integrity, plus scaled estimate)
    total_dur_sec = n_frames * dt
    for uid in player_ids:
        e = entities[uid]
        st = stats_map[uid]
        obs = e["observed"]
        xs, ys, spd = e["xs"], e["ys"], e["speed_ms"]

        obs_frames = int(obs.sum())
        obs_sec = obs_frames * dt

        # Step distances where both consecutive frames are observed (zero off-screen bias!)
        dx = np.diff(xs)
        dy = np.diff(ys)
        step_d = np.hypot(dx, dy)
        both_obs = obs[:-1] & obs[1:]
        # Cap tiny frame jumps to physical limit (10.5 m/s * dt)
        step_d_clean = np.minimum(step_d, 10.5 * dt)
        obs_dist_m = float(step_d_clean[both_obs].sum()) if both_obs.any() else 0.0
        full_dist_m = float(step_d_clean.sum())

        # Speed stats on observed frames
        obs_spd = spd[obs] if obs_frames >= 5 else spd
        # 99th percentile speed avoids single-frame outlier spikes while capturing true peak sprint
        max_spd_kmh = float(np.percentile(obs_spd, 99.0) * 3.6) if obs_spd.size > 0 else 0.0
        max_spd_kmh = min(35.5, max_spd_kmh)
        avg_spd_kmh = float((obs_dist_m / max(obs_sec, 1.0)) * 3.6) if obs_sec >= 5.0 else float((full_dist_m / max(total_dur_sec, 1.0)) * 3.6)
        pace_m_min = (obs_dist_m / max(obs_sec / 60.0, 0.1)) if obs_sec >= 10.0 else (full_dist_m / max(total_dur_sec / 60.0, 0.1))

        # High-speed running (> 18 km/h = 5.0 m/s) & sprints (> 21.6 km/h = 6.0 m/s sustained >= 0.6s)
        hsr_mask = (spd[:-1] >= 5.0) & both_obs
        hsr_dist_m = float(step_d_clean[hsr_mask].sum()) if hsr_mask.any() else 0.0

        sprint_mask = (spd >= 6.0) & obs
        sprints = 0
        min_sprint_frames = max(2, int(round(0.6 / max(dt, 1e-3))))
        si = 0
        while si < n_frames:
            if not sprint_mask[si]:
                si += 1
                continue
            sj = si
            while sj < n_frames and sprint_mask[sj]:
                sj += 1
            if sj - si >= min_sprint_frames:
                sprints += 1
            si = sj

        # Average pitch position (1st half oriented)
        pos_mask = obs if obs_frames >= 10 else np.ones(n_frames, dtype=bool)
        if halftime_frame is not None and pos_mask[:halftime_frame].sum() >= 10:
            avg_x = float(xs[:halftime_frame][pos_mask[:halftime_frame]].mean())
            avg_y = float(ys[:halftime_frame][pos_mask[:halftime_frame]].mean())
        else:
            avg_x = float(xs[pos_mask].mean())
            avg_y = float(ys[pos_mask].mean())

        # Attacking third presence
        if e["team_key"] == "team_left":
            att_third = float((xs[pos_mask] >= 70.0).mean() * 100.0)
        else:
            att_third = float((xs[pos_mask] <= 35.0).mean() * 100.0)

        st["observed_sec"] = round(obs_sec, 1)
        st["observed_pct"] = round(100.0 * obs_frames / max(1, n_frames), 1)
        st["distance_observed_m"] = round(obs_dist_m, 1)
        st["distance_total_m"] = round(full_dist_m, 1)
        st["pace_m_per_min"] = round(pace_m_min, 1)
        st["avg_speed_kmh"] = round(avg_spd_kmh, 2)
        st["max_speed_kmh"] = round(max_spd_kmh, 2)
        st["high_speed_dist_m"] = round(hsr_dist_m, 1)
        st["sprints"] = sprints
        st["avg_x"] = round(avg_x, 2)
        st["avg_y"] = round(avg_y, 2)
        st["att_third_pct"] = round(att_third, 1)
        st["carry_distance_m"] = round(st["carry_distance_m"], 1)
        st["possession_sec"] = round(st["possession_sec"], 1)
        st["pass_accuracy_pct"] = (
            round(100.0 * st["passes_completed"] / st["passes_attempted"], 1) if st["passes_attempted"] > 0 else 0.0
        )

    # 4. Team-level summary metrics
    team_summary: dict[str, dict[str, Any]] = {}
    tl_poss = sum(stats_map[u]["possession_sec"] for u in player_ids if stats_map[u]["team_key"] == "team_left")
    tr_poss = sum(stats_map[u]["possession_sec"] for u in player_ids if stats_map[u]["team_key"] == "team_right")
    tot_poss = max(0.1, tl_poss + tr_poss)

    # Territorial tilt (ball in left half x < 52.5 = Liverpool attacking half in 1st half)
    ball_in_left_half_pct = float((bx < PITCH_LENGTH * 0.5).mean() * 100.0)
    ball_in_left_third_pct = float((bx < 35.0).mean() * 100.0)
    ball_in_right_third_pct = float((bx > 70.0).mean() * 100.0)

    for tk in ("team_left", "team_right"):
        plist = [stats_map[u] for u in player_ids if stats_map[u]["team_key"] == tk]
        att = sum(p["passes_attempted"] for p in plist)
        comp = sum(p["passes_completed"] for p in plist)
        poss_s = tl_poss if tk == "team_left" else tr_poss
        team_summary[tk] = {
            "team_name": plist[0]["team_name"] if plist else tk,
            "team_short": plist[0]["team_short"] if plist else tk,
            "possession_pct": round(100.0 * poss_s / tot_poss, 1),
            "total_distance_m": round(sum(p["distance_total_m"] for p in plist), 1),
            "observed_distance_m": round(sum(p["distance_observed_m"] for p in plist), 1),
            "touches": sum(p["touches"] for p in plist),
            "passes_attempted": att,
            "passes_completed": comp,
            "pass_accuracy_pct": round(100.0 * comp / att, 1) if att > 0 else 0.0,
            "progressive_passes": sum(p["progressive_passes"] for p in plist),
            "box_entries": sum(p["box_entry_passes"] for p in plist),
            "shots": sum(p["shots"] for p in plist),
            "shots_on_target": sum(p["shots_on_target"] for p in plist),
            "saves": sum(p["saves"] for p in plist),
            "recoveries": sum(p["recoveries"] for p in plist),
            "sprints": sum(p["sprints"] for p in plist),
            "att_third_ball_pct": round(ball_in_right_third_pct if tk == "team_left" else ball_in_left_third_pct, 1),
        }

    # Format pass network list
    pass_edges = [
        {"from": u1, "to": u2, "count": cnt, "team": stats_map[u1]["team_key"]}
        for (u1, u2), cnt in sorted(pass_network.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Sort events chronologically
    events.sort(key=lambda ev: ev["frame"])

    return {
        "duration_sec": round(total_dur_sec, 2),
        "n_frames": n_frames,
        "dt": dt,
        "ball_in_left_half_pct": round(ball_in_left_half_pct, 1),
        "ball_in_right_half_pct": round(100.0 - ball_in_left_half_pct, 1),
        "teams": team_summary,
        "players": list(stats_map.values()),
        "pass_network": pass_edges,
        "events": events,
        "owner_uid_per_frame": [player_ids[int(o)] if o >= 0 else None for o in owner_idx],
    }
