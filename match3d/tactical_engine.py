"""Zero-API Tactical Intelligence Engine:
- Automatic Defensive Structure & Formation Classification (4-4-2, 4-4-2 Rombo, 5-4-1, 5-3-2, 4-1-4-1, 4-2-3-1, 4-3-3, 3-4-2-1)
- Positional Play 5-Corridor & Line-Relative Grid (Andrés Bretones / Guardiola 'Zone Indifendibili')
- Kinematic Reachability + Defensive Dilemma ('Dilemma Difensivo' / 2v1 Pinning) Undefendability Field U(x, y)
- Empirical Attack Breakthrough Mining across match sequences
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .pitch_model import PITCH_LENGTH, PITCH_WIDTH

# Canonical grid dimensions: (NY=22 rows along Y [0..68m], NX=35 cols along X [0..105m])
GRID_NX = 35
GRID_NY = 22
GRID_XS = np.linspace(1.5, PITCH_LENGTH - 1.5, GRID_NX, dtype=np.float32)
GRID_YS = np.linspace(1.55, PITCH_WIDTH - 1.55, GRID_NY, dtype=np.float32)
GRID_XX, GRID_YY = np.meshgrid(GRID_XS, GRID_YS)  # (22, 35)

# Block-relative normalized grid: u_rel in [-0.30..1.35] (0=frontline, 1=backline), v_rel in [0..1] (0=left, 1=right)
REL_NX = 24
REL_NY = 20

# Guardiola / Bretones 5 Vertical Positional Corridors (exact FIFA box / 6-yard lines!)
CORRIDOR_BOUNDS = (0.0, 13.84, 24.84, 43.16, 54.16, PITCH_WIDTH)
CORRIDOR_NAMES = ("FL", "HSL", "C", "HSR", "FR")
CORRIDOR_LABELS_IT = {
    "FL": "Fascia Sinistra",
    "HSL": "Mezzo Spazio SX",
    "C": "Corridoio Centrale",
    "HSR": "Mezzo Spazio DX",
    "FR": "Fascia Destra",
}

# 12 Canonical Italian Structural Tactical Pockets ('Zone Indifendibili')
ZONE_CATALOG: dict[str, str] = {
    "hs_left_between": "Mezzo Spazio SX tra le Linee",
    "hs_right_between": "Mezzo Spazio DX tra le Linee",
    "zone14_center": "Zona 14 / Rifinitura Centrale",
    "behind_line_left": "Alle Spalle della Linea (SX)",
    "behind_line_center": "Profondità Centrale Dietro Linea",
    "behind_line_right": "Alle Spalle della Linea (DX)",
    "wide_overload_left": "Ampiezza / Lato Debole SX",
    "wide_overload_right": "Ampiezza / Lato Debole DX",
    "outside_press_left": "Fuori dal 1° Pressing / Lato Vertice SX",
    "outside_press_right": "Fuori dal 1° Pressing / Lato Vertice DX",
    "box_halfspace_left": "Corridoio Interno Area SX (Cutback)",
    "box_halfspace_right": "Corridoio Interno Area DX (Cutback)",
}

BREAKTHROUGH_LABELS_IT: dict[str, str] = {
    "rifinitura_mezzo_spazio": "Ricezione in Zona Indifendibile tra le Linee",
    "rottura_linea": "Rottura di Linea / Imbucata Verticale",
    "cambio_lato_2v1": "Cambio Lato / Sovraccarico Lato Debole (2v1)",
    "ingresso_area": "Ingresso in Area da Corridoio Indifendibile",
}


@dataclass
class TacticalFrame:
    """Normalized tactical snapshot (Attacking team ALWAYS attacks LEFT -> RIGHT toward x=105;
    Defending team ALWAYS defends RIGHT goal x=105)."""

    frame_idx: int
    time_sec: float
    segment_id: int
    def_team_key: str        # "team_left" | "team_right" (original match team key)
    def_team_name: str
    att_team_key: str
    att_team_name: str
    def_pts: np.ndarray      # (Nd, 2) outfield defenders in canonical coords (defending x=105)
    att_pts: np.ndarray      # (Na, 2) outfield attackers in canonical coords (attacking -> x=105)
    ball_xy: tuple[float, float] | None  # canonical (x, y) if detected/estimated
    ball_is_direct: bool
    def_formation: str
    block_height: str
    att_formation: str
    ball_lane: str
    backline_x: float
    midline_x: float
    frontline_x: float
    block_length: float
    block_width: float
    gap_def_mid: float
    gap_mid_att: float
    undefendable_grid: np.ndarray        # (22, 35) float32 in [0..1]
    rel_undefendable_grid: np.ndarray    # (20, 24) float32 in [0..1]
    zone_scores: dict[str, float]        # zone_id -> score in [0..1]
    peak_undefendable: float


def lane_from_y(y_m: float) -> str:
    if y_m < 13.84:
        return "FL"
    if y_m < 24.84:
        return "HSL"
    if y_m < 43.16:
        return "C"
    if y_m < 54.16:
        return "HSR"
    return "FR"


def orient_to_canonical(
    pts_xy: np.ndarray,
    defending_team_is_currently_left: bool,
) -> np.ndarray:
    """Rotate 180° when defending team is on LEFT (x=0) so defending team ALWAYS defends RIGHT (x=105)."""
    if pts_xy.size == 0:
        return pts_xy.reshape(0, 2).astype(np.float32)
    out = pts_xy.astype(np.float32).copy()
    if defending_team_is_currently_left:
        out[:, 0] = PITCH_LENGTH - out[:, 0]
        out[:, 1] = PITCH_WIDTH - out[:, 1]
    return out


def _optimal_1d_partition(vals: np.ndarray, k: int) -> tuple[float, list[int]]:
    """Exact 1D DP minimizing sum of within-cluster squared errors for sorted ascending values into k non-empty groups."""
    n = len(vals)
    if k <= 1 or n <= k:
        return 0.0, [1] * n
    # Prefix sums for O(1) segment SSE
    p1 = np.concatenate([[0.0], np.cumsum(vals)])
    p2 = np.concatenate([[0.0], np.cumsum(vals * vals)])

    def seg_cost(i: int, j: int) -> float:
        cnt = j - i
        s1 = p1[j] - p1[i]
        s2 = p2[j] - p2[i]
        return max(0.0, float(s2 - (s1 * s1) / max(1, cnt)))

    inf = 1e18
    dp = np.full((k + 1, n + 1), inf, dtype=np.float64)
    prev = np.full((k + 1, n + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0
    for c in range(1, k + 1):
        for j in range(c, n - (k - c) + 1):
            best_v = inf
            best_i = -1
            for i in range(c - 1, j):
                v = dp[c - 1, i] + seg_cost(i, j)
                if v < best_v:
                    best_v = v
                    best_i = i
            dp[c, j] = best_v
            prev[c, j] = best_i

    counts = []
    cur = n
    for c in range(k, 0, -1):
        pi = int(prev[c, cur])
        counts.append(cur - pi)
        cur = pi
    counts.reverse()
    return float(dp[k, n]), counts


def classify_defensive_structure(def_pts: np.ndarray) -> dict[str, Any]:
    """Recognize exact defensive block structure (4-4-2, 5-4-1, 5-3-2, 4-1-4-1, 4-2-3-1, 4-3-3, 3-4-2-1, 4-4-2 Rombo).

    Expects `def_pts` (N, 2) in canonical orientation (defending RIGHT goal x=105).
    """
    n = len(def_pts)
    if n < 6:
        return {
            "formation": "Transizione",
            "block_height": "Blocco Medio",
            "backline_x": 75.0,
            "midline_x": 63.0,
            "frontline_x": 50.0,
            "block_length": 25.0,
            "block_width": 36.0,
            "gap_def_mid": 12.0,
            "gap_mid_att": 13.0,
            "line_labels": np.zeros(n, dtype=np.int32),
        }

    # Depth from own goal (x=105): smallest depth = deepest defenders (backline), largest = strikers!
    depths = PITCH_LENGTH - def_pts[:, 0]
    order = np.argsort(depths)
    d_sorted = depths[order]
    pts_sorted = def_pts[order]

    # Partition into 3 primary lines (DEF, MID, ATT) and test 4-line split (e.g. 4-1-4-1 / 4-2-3-1)
    sse3, c3 = _optimal_1d_partition(d_sorted, 3)
    sse4, c4 = _optimal_1d_partition(d_sorted, 4) if n >= 8 else (sse3, c3)

    # Extract 3-line centers & stats
    i0, i1, i2 = 0, c3[0], c3[0] + c3[1]
    def_g = pts_sorted[i0:i1]
    mid_g = pts_sorted[i1:i2]
    att_g = pts_sorted[i2:]

    backline_x = float(np.median(def_g[:, 0]))
    midline_x = float(np.median(mid_g[:, 0]))
    frontline_x = float(np.median(att_g[:, 0]))
    gap_def_mid = max(0.0, backline_x - midline_x)
    gap_mid_att = max(0.0, midline_x - frontline_x)
    block_length = max(1.0, float(np.percentile(def_pts[:, 0], 92) - np.percentile(def_pts[:, 0], 8)))
    block_width = max(1.0, float(np.percentile(def_pts[:, 1], 95) - np.percentile(def_pts[:, 1], 5)))

    # Block height classification (distance of backline from defending goal x=105)
    if backline_x >= 82.0:
        block_height = "Blocco Basso"
    elif backline_x >= 66.0:
        block_height = "Blocco Medio"
    else:
        block_height = "Pressing Alto"

    # Scale raw counts proportionally if 1-2 players were off-screen (e.g., 8-9 visible outfielders -> 10)
    nd, nm, na = c3[0], c3[1], c3[2]
    if n < 10:
        missing = 10 - n
        # Most commonly, off-screen player in a low/mid block is the highest striker (or far-side winger)
        if frontline_x < 52.0 and na <= 1:
            na += missing
        elif nd == 3 and block_width > 34.0 and missing == 1:
            nd += 1
        elif nm < 4:
            nm += missing
        else:
            na += missing

    # Check whether a 4-line structure (4-1-4-1, 4-2-3-1, 3-4-2-1) gives a genuinely cleaner depth separation
    formation = "4-4-2"
    used_4line = False
    if n >= 8 and len(c4) == 4 and sse3 > 1e-3 and (sse4 / sse3) < 0.56:
        j1, j2, j3 = c4[0], c4[0] + c4[1], c4[0] + c4[1] + c4[2]
        m0 = float(np.mean(d_sorted[:j1]))
        m1 = float(np.mean(d_sorted[j1:j2]))
        m2 = float(np.mean(d_sorted[j2:j3]))
        m3 = float(np.mean(d_sorted[j3:]))
        if min(m1 - m0, m2 - m1, m3 - m2) >= 4.2:
            a, b, c_, d_ = c4
            if a == 4 and b == 1 and c_ >= 3 and d_ <= 2:
                formation = "4-1-4-1"
                used_4line = True
            elif a == 4 and b == 2 and c_ >= 2 and d_ <= 2:
                formation = "4-2-3-1"
                used_4line = True
            elif a == 3 and b >= 3 and c_ == 2 and d_ == 1:
                formation = "3-4-2-1"
                used_4line = True

    if not used_4line:
        # Map 3-line signature (nd, nm, na) onto canonical football defensive formations!
        if nd >= 5:
            if na >= 2:
                formation = "5-3-2"
            else:
                formation = "5-4-1"
        elif nd == 4:
            if nm >= 5:
                formation = "4-1-4-1"
            elif nm == 4:
                # Check for 4-4-2 Diamond (Rombo): large longitudinal spread in midfield + narrow lateral width
                mid_x_spread = float(mid_g[:, 0].max() - mid_g[:, 0].min()) if len(mid_g) >= 3 else 0.0
                mid_y_spread = float(mid_g[:, 1].max() - mid_g[:, 1].min()) if len(mid_g) >= 3 else 40.0
                if mid_x_spread > 10.5 and mid_y_spread < 26.0:
                    formation = "4-4-2 Rombo"
                else:
                    formation = "4-4-2"
            elif nm == 3:
                formation = "4-3-3"
            else:
                formation = "4-2-3-1"
        elif nd == 3:
            if nm >= 4 and na <= 3:
                # Check whether wingbacks sit close to back 3 (5-4-1/5-3-2) vs higher (3-4-2-1/3-5-2)
                if gap_def_mid < 8.0 and nm == 4:
                    formation = "5-4-1" if na <= 2 else "3-4-2-1"
                elif nm >= 5:
                    formation = "5-3-2"
                else:
                    formation = "3-4-2-1"
            elif nm == 3:
                formation = "5-3-2"
            else:
                formation = "3-4-2-1"
        else:
            # Fallback nearest canonical prototype
            protos = {
                "4-4-2": (4, 4, 2),
                "5-4-1": (5, 4, 1),
                "5-3-2": (5, 3, 2),
                "4-3-3": (4, 3, 3),
                "4-1-4-1": (4, 5, 1),
                "3-4-2-1": (3, 4, 3),
            }
            formation = min(protos.keys(), key=lambda k: abs(nd - protos[k][0]) + abs(nm - protos[k][1]) + abs(na - protos[k][2]))

    # Line labels in original def_pts indexing: 0=DEF, 1=MID, 2=ATT
    line_labels = np.zeros(n, dtype=np.int32)
    line_labels[order[i1:i2]] = 1
    line_labels[order[i2:]] = 2

    return {
        "formation": formation,
        "block_height": block_height,
        "backline_x": round(backline_x, 2),
        "midline_x": round(midline_x, 2),
        "frontline_x": round(frontline_x, 2),
        "block_length": round(block_length, 2),
        "block_width": round(block_width, 2),
        "gap_def_mid": round(gap_def_mid, 2),
        "gap_mid_att": round(gap_mid_att, 2),
        "line_labels": line_labels,
    }


def classify_attacking_structure(att_pts: np.ndarray) -> str:
    """Classify the in-possession attacking rest-defense / front-line shape (e.g., 3-2-5, 2-3-5, 3-1-6, 4-3-3)."""
    n = len(att_pts)
    if n < 6:
        return "Attacco Posizionale"
    # Sort from own half (smallest x) to opponent goal (largest x)
    xs = np.sort(att_pts[:, 0])
    _, c3 = _optimal_1d_partition(xs, 3)
    b, m, f = c3
    if n < 10:
        f += (10 - n)
    if f >= 5:
        if b == 3:
            return "3-2-5" if m >= 2 else "3-1-6"
        if b == 2:
            return "2-3-5"
        return f"{b}-{m}-{f}"
    if b == 3 and m == 4:
        return "3-4-3"
    if b == 4 and m == 3:
        return "4-3-3"
    if b == 4 and m == 2:
        return "4-2-4"
    return f"{b}-{m}-{f}"


def compute_undefendable_map(
    def_pts: np.ndarray,
    att_pts: np.ndarray,
    struct_info: dict[str, Any],
    ball_xy: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compute the 2D 'Zone Indifendibili' (Undefendable Spaces) field U(x, y) in [0..1].

    Combines 3 football-physics factors (100% vectorized NumPy):
      1. Uncovered Space / Defensive Reachability R(p)
      2. Defensive Dilemma Cost D(p): cover-gap + 2v1 attacker pinning + line-breaking penalty
      3. Positional Play Tactical Danger V(p): half-spaces, Zone 14, between-the-lines, behind backline, weak side

    Returns:
      U_abs (22, 35) float32: canonical pitch undefendability grid
      U_rel (20, 24) float32: block-relative undefendability grid (aligned to frontline..backline)
      zone_scores: dict mapping 12 named Italian tactical zones -> peak/top-quartile score [0..1]
    """
    if len(def_pts) < 4:
        z_abs = np.zeros((GRID_NY, GRID_NX), dtype=np.float32)
        z_rel = np.zeros((REL_NY, REL_NX), dtype=np.float32)
        return z_abs, z_rel, {zid: 0.0 for zid in ZONE_CATALOG}

    back_x = float(struct_info["backline_x"])
    mid_x = float(struct_info["midline_x"])
    front_x = float(struct_info["frontline_x"])

    # 1. Distance from every grid cell (22, 35) to every outfield defender (M,)
    dx_d = GRID_XX[:, :, None] - def_pts[None, None, :, 0]
    dy_d = GRID_YY[:, :, None] - def_pts[None, None, :, 1]
    dist_d = np.hypot(dx_d, dy_d)  # (22, 35, M)

    part_idx = np.argsort(dist_d, axis=2)
    idx1 = part_idx[:, :, 0]
    d1 = np.take_along_axis(dist_d, part_idx[:, :, 0:1], axis=2)[:, :, 0]
    d2 = np.take_along_axis(dist_d, part_idx[:, :, 1:2], axis=2)[:, :, 0] if dist_d.shape[2] >= 2 else (d1 + 10.0)

    # Uncovered space score R(p): 0 if defender right on cell (<3m), high if >7m away
    R = 1.0 / (1.0 + np.exp(-(d1 - 5.4) / 1.9))

    # 2. Defensive Dilemma Cost D(p):
    # (a) Cover gap: if nearest defender d1 steps out, how far is 2nd cover defender d2?
    cover_gap = np.clip((d2 - 7.5) / 9.0, 0.0, 1.0)

    # (b) 2v1 Pinning Dilemma: how many attacking players are actively pinning each defender?
    pin_count = np.zeros(len(def_pts), dtype=np.float32)
    if len(att_pts) > 0:
        d_da = np.hypot(def_pts[:, None, 0] - att_pts[None, :, 0], def_pts[:, None, 1] - att_pts[None, :, 1])
        # An attacker pins a defender if within 9.5m (especially if level or deeper toward goal)
        deeper_bonus = np.where(att_pts[None, :, 0] >= def_pts[:, None, 0] - 3.0, 1.0, 0.55)
        pin_w = np.where(d_da < 10.0, (1.0 - d_da / 10.0) * deeper_bonus, 0.0)
        pin_count = np.clip(pin_w.sum(axis=1), 0.0, 2.2)
    pin_dilemma = np.clip(pin_count[idx1] * 0.55, 0.0, 1.0)

    # (c) Line-breaking dilemma: stepping out of backline or midfield line creates structural collapse
    in_between_lines = (GRID_XX >= mid_x - 1.5) & (GRID_XX <= back_x + 1.5)
    behind_backline = (GRID_XX > back_x + 1.5) & (GRID_XX <= min(103.5, back_x + 15.0))
    line_break_bonus = np.where(in_between_lines, 1.0, np.where(behind_backline, 0.90, 0.35)).astype(np.float32)

    # Attacker presence / immediate exploitability boost (space near a free attacker is immediately punishable!)
    att_threat = np.zeros((GRID_NY, GRID_NX), dtype=np.float32)
    if len(att_pts) > 0:
        d_att = np.hypot(GRID_XX[:, :, None] - att_pts[None, None, :, 0], GRID_YY[:, :, None] - att_pts[None, None, :, 1])
        min_da = d_att.min(axis=2)
        att_threat = np.exp(-((min_da / 11.0) ** 2)).astype(np.float32)

    D = np.clip(0.40 * cover_gap + 0.30 * pin_dilemma + 0.30 * line_break_bonus, 0.0, 1.0)

    # 3. Positional Play Tactical Danger Value V(x, y):
    # Zero out sterile deep space behind attacking build-up line; peak in progressive zones & half-spaces!
    x_prog = 1.0 / (1.0 + np.exp(-(GRID_XX - max(32.0, front_x - 5.0)) / 6.0))
    # Cap behind deep low block if right on goal line out of play
    x_cap = np.where(GRID_XX <= 103.0, 1.0, 0.4)

    # Positional corridor weighting (Guardiola 5 lanes: half-spaces HSL/HSR & Zone 14 get highest value!)
    is_hs = ((GRID_YY >= 13.84) & (GRID_YY <= 24.84)) | ((GRID_YY >= 43.16) & (GRID_YY <= 54.16))
    is_center = (GRID_YY > 24.84) & (GRID_YY < 43.16)
    corridor_w = np.where(is_hs, 1.12, np.where(is_center, 1.02, 0.88)).astype(np.float32)

    # Weak-side switch boost (*lato debole* opposite the ball / defensive block centroid!)
    weak_side_boost = np.ones((GRID_NY, GRID_NX), dtype=np.float32)
    def_cy = float(np.mean(def_pts[:, 1]))
    ref_y = ball_xy[1] if ball_xy is not None else def_cy
    if abs(ref_y - PITCH_WIDTH * 0.5) > 6.0:
        # Opposite flank from ball/shift has high switch danger
        opp_dist = np.abs(GRID_YY - ref_y)
        weak_side_boost = 1.0 + 0.16 * np.clip((opp_dist - 22.0) / 24.0, 0.0, 1.0)

    # Slight bonus near attacking box / Zone 14
    goal_dist = np.hypot(PITCH_LENGTH - GRID_XX, PITCH_WIDTH * 0.5 - GRID_YY)
    danger_prox = 0.65 + 0.42 * np.exp(-((goal_dist / 36.0) ** 2))

    V = np.clip(x_prog * x_cap * corridor_w * weak_side_boost * danger_prox, 0.0, 1.25)

    # Combine into final Undefendability Map U(x, y) in [0..1]
    U_abs = np.clip(R * (0.38 + 0.62 * D) * V * (0.72 + 0.28 * att_threat), 0.0, 1.0).astype(np.float32)
    # Suppress tiny values far from goal behind the attacking block
    U_abs[GRID_XX < max(22.0, front_x - 14.0)] *= 0.15

    # 4. Warp U_abs into Block-Relative coordinates (20, 24) aligned to [frontline_x -> backline_x]!
    span_x = max(14.0, back_x - front_x)
    u_rel_vals = np.linspace(-0.30, 1.35, REL_NX, dtype=np.float32)
    v_rel_vals = np.linspace(0.03, 0.97, REL_NY, dtype=np.float32)
    rx = np.clip(front_x + u_rel_vals * span_x, GRID_XS[0], GRID_XS[-1])
    ry = np.clip(v_rel_vals * PITCH_WIDTH, GRID_YS[0], GRID_YS[-1])
    # Fast bilinear lookup from U_abs
    ix_f = (rx - GRID_XS[0]) / (GRID_XS[1] - GRID_XS[0])
    iy_f = (ry - GRID_YS[0]) / (GRID_YS[1] - GRID_YS[0])
    ix0 = np.clip(np.floor(ix_f).astype(np.int32), 0, GRID_NX - 2)
    iy0 = np.clip(np.floor(iy_f).astype(np.int32), 0, GRID_NY - 2)
    fx = (ix_f - ix0)[None, :]
    fy = (iy_f - iy0)[:, None]
    U_rel = (
        (1 - fy) * (1 - fx) * U_abs[iy0[:, None], ix0[None, :]]
        + (1 - fy) * fx * U_abs[iy0[:, None], (ix0 + 1)[None, :]]
        + fy * (1 - fx) * U_abs[(iy0 + 1)[:, None], ix0[None, :]]
        + fy * fx * U_abs[(iy0 + 1)[:, None], (ix0 + 1)[None, :]]
    ).astype(np.float32)

    # 5. Compute exact scores for the 12 Named Structural Zones ('Zone Indifendibili')!
    def zone_stat(mask: np.ndarray) -> float:
        vals = U_abs[mask]
        if vals.size == 0:
            return 0.0
        # Top-30% mean inside the structural pocket (robust against single-cell spikes)
        return float(np.mean(np.sort(vals)[-max(1, int(math.ceil(vals.size * 0.35))):]))

    x_bet_lo = max(25.0, mid_x - 2.0)
    x_bet_hi = min(98.0, back_x + 2.0)
    x_beh_lo = min(100.0, back_x + 1.5)
    x_beh_hi = min(104.0, back_x + 16.0)
    x_pre_lo = max(22.0, front_x - 7.0)
    x_pre_hi = max(x_pre_lo + 6.0, mid_x - 1.0)

    zone_masks = {
        "hs_left_between": (GRID_XX >= x_bet_lo) & (GRID_XX <= x_bet_hi) & (GRID_YY >= 13.84) & (GRID_YY <= 24.84),
        "hs_right_between": (GRID_XX >= x_bet_lo) & (GRID_XX <= x_bet_hi) & (GRID_YY >= 43.16) & (GRID_YY <= 54.16),
        "zone14_center": (GRID_XX >= x_bet_lo) & (GRID_XX <= x_bet_hi) & (GRID_YY > 24.84) & (GRID_YY < 43.16),
        "behind_line_left": (GRID_XX >= x_beh_lo) & (GRID_XX <= x_beh_hi) & (GRID_YY < 24.84),
        "behind_line_center": (GRID_XX >= x_beh_lo) & (GRID_XX <= x_beh_hi) & (GRID_YY >= 24.84) & (GRID_YY <= 43.16),
        "behind_line_right": (GRID_XX >= x_beh_lo) & (GRID_XX <= x_beh_hi) & (GRID_YY > 43.16),
        "wide_overload_left": (GRID_XX >= x_pre_lo) & (GRID_XX <= min(96.0, back_x + 4.0)) & (GRID_YY < 13.84),
        "wide_overload_right": (GRID_XX >= x_pre_lo) & (GRID_XX <= min(96.0, back_x + 4.0)) & (GRID_YY > 54.16),
        "outside_press_left": (GRID_XX >= x_pre_lo) & (GRID_XX <= x_pre_hi) & (GRID_YY >= 10.0) & (GRID_YY <= 28.0),
        "outside_press_right": (GRID_XX >= x_pre_lo) & (GRID_XX <= x_pre_hi) & (GRID_YY >= 40.0) & (GRID_YY <= 58.0),
        "box_halfspace_left": (GRID_XX >= 88.5) & (GRID_XX <= 103.5) & (GRID_YY >= 13.84) & (GRID_YY <= 27.0),
        "box_halfspace_right": (GRID_XX >= 88.5) & (GRID_XX <= 103.5) & (GRID_YY >= 41.0) & (GRID_YY <= 54.16),
    }
    zone_scores = {zid: round(zone_stat(m), 4) for zid, m in zone_masks.items()}
    return U_abs, U_rel, zone_scores


def map_point_to_zone_id(x: float, y: float, back_x: float, mid_x: float) -> str:
    """Assign an exploited target point (x, y) to one of the 12 canonical structural zones."""
    if x >= 88.5 and 13.84 <= y <= 27.0:
        return "box_halfspace_left"
    if x >= 88.5 and 41.0 <= y <= 54.16:
        return "box_halfspace_right"
    if x > back_x + 2.0:
        if y < 24.84:
            return "behind_line_left"
        if y > 43.16:
            return "behind_line_right"
        return "behind_line_center"
    if y < 13.84:
        return "wide_overload_left"
    if y > 54.16:
        return "wide_overload_right"
    if x >= mid_x - 2.5:
        if y <= 24.84:
            return "hs_left_between"
        if y >= 43.16:
            return "hs_right_between"
        return "zone14_center"
    return "outside_press_left" if y < PITCH_WIDTH * 0.5 else "outside_press_right"


def sample_grid_at(grid: np.ndarray, x: float, y: float) -> float:
    ix = int(np.clip(round((x - GRID_XS[0]) / (GRID_XS[1] - GRID_XS[0])), 0, GRID_NX - 1))
    iy = int(np.clip(round((y - GRID_YS[0]) / (GRID_YS[1] - GRID_YS[0])), 0, GRID_NY - 1))
    return float(grid[iy, ix])


def mine_attack_episodes(
    tactical_frames: list[TacticalFrame],
    fps: float,
) -> list[dict[str, Any]]:
    """Mine real empirical attacking breakthroughs against every observed defensive structure.

    Looks ahead 2.5s..8.5s inside contiguous non-cut sequences to identify HOW attacking teams
    actually broke down a 4-4-2, 5-4-1, 5-3-2, 4-3-3, etc.
    """
    n = len(tactical_frames)
    if n < 3:
        return []

    episodes: list[dict[str, Any]] = []
    last_ep_time_by_team: dict[str, float] = {}

    min_ahead_s = 2.0
    max_ahead_s = 8.5

    for i in range(n - 1):
        tf0 = tactical_frames[i]
        if tf0.def_formation == "Transizione" or len(tf0.def_pts) < 6 or len(tf0.att_pts) < 5:
            continue

        # Cooldown per defending team so one continuous attack produces 1 crisp episode (not 10 duplicates)
        last_t = last_ep_time_by_team.get(tf0.def_team_key, -999.0)
        if tf0.time_sec - last_t < 7.5:
            continue

        # Ensure defensive block was stable around frame i (at least 1 neighbor frame same structure)
        if i > 0 and tactical_frames[i - 1].segment_id == tf0.segment_id:
            if tactical_frames[i - 1].def_team_key != tf0.def_team_key:
                continue

        # Origin of the attacking move (ball if known, else attacking midfielder/build-up centroid)
        if tf0.ball_xy is not None:
            ox, oy = tf0.ball_xy
        else:
            ox = float(np.percentile(tf0.att_pts[:, 0], 45))
            oy = float(np.median(tf0.att_pts[:, 1]))

        best_cand: dict[str, Any] | None = None

        for j in range(i + 1, n):
            tf1 = tactical_frames[j]
            if tf1.segment_id != tf0.segment_id:
                break
            dt_ev = tf1.time_sec - tf0.time_sec
            if dt_ev > max_ahead_s:
                break
            if dt_ev < min_ahead_s:
                continue
            if tf1.def_team_key != tf0.def_team_key:
                break  # Possession flipped before breakthrough

            if tf1.ball_xy is not None:
                tx, ty = tf1.ball_xy
            else:
                # Track deepest progressive attacker arriving into undefendable space
                if len(tf1.att_pts) == 0:
                    continue
                scores_a = np.array([sample_grid_at(tf0.undefendable_grid, float(p[0]), float(p[1])) for p in tf1.att_pts])
                best_a = int(np.argmax(scores_a))
                tx, ty = float(tf1.att_pts[best_a, 0]), float(tf1.att_pts[best_a, 1])

            prog_x = tx - ox
            lat_shift = abs(ty - oy)
            u_at_target = sample_grid_at(tf0.undefendable_grid, tx, ty)

            # Check defender proximity at target in frame tf1
            min_def_d = float(np.min(np.hypot(tf1.def_pts[:, 0] - tx, tf1.def_pts[:, 1] - ty))) if len(tf1.def_pts) > 0 else 8.0

            btype = None
            severity = 0.0

            # 1. Penalty Box Entry via undefendable channel
            if tx >= 88.5 and 13.84 <= ty <= 54.16 and ox < 85.0 and prog_x >= 8.0:
                btype = "ingresso_area"
                severity = 0.65 + 0.35 * min(1.0, u_at_target * 1.4 + (prog_x / 40.0))

            # 2. Half-Space / Zone 14 Undefendable Pocket Reception between the lines!
            elif (
                (tf0.midline_x - 2.0 <= tx <= tf0.backline_x + 3.0)
                and (13.84 <= ty <= 54.16)
                and prog_x >= 8.0
                and u_at_target >= 0.30
                and min_def_d >= 3.2
            ):
                btype = "rifinitura_mezzo_spazio"
                severity = 0.55 + 0.45 * min(1.0, u_at_target * 1.5 + (min_def_d - 3.0) / 10.0)

            # 3. Weak-Side Switch / Wide 2v1 Overload
            elif lat_shift >= 24.0 and tx >= tf0.midline_x - 6.0 and u_at_target >= 0.25 and (ty < 21.0 or ty > 47.0):
                btype = "cambio_lato_2v1"
                severity = 0.50 + 0.40 * min(1.0, (lat_shift / 45.0) + u_at_target)

            # 4. Direct Line Break / Vertical Penetration past midline or backline
            elif (
                (ox < tf0.midline_x - 2.0 and tx > tf0.midline_x + 4.0 and prog_x >= 13.0)
                or (ox < tf0.backline_x - 3.0 and tx > tf0.backline_x + 2.5 and prog_x >= 11.0)
            ):
                btype = "rottura_linea"
                severity = 0.52 + 0.42 * min(1.0, (prog_x / 35.0) + u_at_target)

            if btype is not None and (best_cand is None or severity > best_cand["severity"]):
                zid = map_point_to_zone_id(tx, ty, tf0.backline_x, tf0.midline_x)
                zname = ZONE_CATALOG.get(zid, zid)
                # Build compact tactical diagram snapshot (for instant 2D whiteboard replay in UI!)
                snap = {
                    "def_pts": np.round(tf0.def_pts, 1).tolist(),
                    "att_pts": np.round(tf0.att_pts, 1).tolist(),
                    "def_pts_end": np.round(tf1.def_pts, 1).tolist(),
                    "att_pts_end": np.round(tf1.att_pts, 1).tolist(),
                    "backline_x": tf0.backline_x,
                    "midline_x": tf0.midline_x,
                    "frontline_x": tf0.frontline_x,
                }
                desc = (
                    f"{tf0.att_team_name} ({tf0.att_formation}) attacca il {tf0.def_formation} ({tf0.block_height}) "
                    f"di {tf0.def_team_name}: {BREAKTHROUGH_LABELS_IT[btype]} in {zname} (+{prog_x:.0f}m)"
                )
                best_cand = {
                    "def_team": tf0.def_team_name,
                    "att_team": tf0.att_team_name,
                    "def_formation": tf0.def_formation,
                    "block_height": tf0.block_height,
                    "att_formation": tf0.att_formation,
                    "ball_lane": tf0.ball_lane,
                    "zone_id": zid,
                    "zone_name": zname,
                    "breakthrough_type": btype,
                    "severity": round(float(np.clip(severity, 0.1, 1.0)), 3),
                    "undefendable_score": round(float(u_at_target), 3),
                    "origin_x": round(float(ox), 1),
                    "origin_y": round(float(oy), 1),
                    "target_x": round(float(tx), 1),
                    "target_y": round(float(ty), 1),
                    "t_start": round(float(tf0.time_sec), 2),
                    "t_end": round(float(tf1.time_sec), 2),
                    "description": desc,
                    "snapshot": snap,
                }

        if best_cand is not None:
            episodes.append(best_cand)
            last_ep_time_by_team[tf0.def_team_key] = tf0.time_sec

    episodes.sort(key=lambda e: e["severity"], reverse=True)
    return episodes


def aggregate_structure_profiles(tactical_frames: list[TacticalFrame]) -> list[dict[str, Any]]:
    """Aggregate per-frame undefendable maps & average defensive shapes by (def_team, def_formation, block_height)."""
    by_team_total: dict[str, int] = {}
    groups: dict[tuple[str, str, str, str], list[TacticalFrame]] = {}
    for tf in tactical_frames:
        if tf.def_formation == "Transizione":
            continue
        by_team_total[tf.def_team_key] = by_team_total.get(tf.def_team_key, 0) + 1
        key = (tf.def_team_key, tf.def_team_name, tf.def_formation, tf.block_height)
        groups.setdefault(key, []).append(tf)

    profiles: list[dict[str, Any]] = []
    for (tk, tname, form, bh), flist in groups.items():
        if len(flist) < 3:
            continue
        cnt = len(flist)
        tot_team = max(1, by_team_total.get(tk, cnt))
        u_abs_mean = np.mean([f.undefendable_grid for f in flist], axis=0)
        u_rel_mean = np.mean([f.rel_undefendable_grid for f in flist], axis=0)

        # Average 10-player canonical defensive block positions:
        # Sort by exact 3-line partition (DEF -> MID -> ATT), then left-to-right (y) inside each line!
        # This keeps LB/LCB/RCB/RB, LM/LCM/RCM/RM, LS/RS aligned across frames so 4-4-2/5-4-1 shapes render razor-sharp.
        shapes_10 = []
        for f in flist:
            if len(f.def_pts) >= 9:
                pts = f.def_pts.copy()
                depths = PITCH_LENGTH - pts[:, 0]
                d_ord = np.argsort(depths)
                pts_d = pts[d_ord]
                _, c3 = _optimal_1d_partition(depths[d_ord], 3)
                g0 = pts_d[: c3[0]]
                g1 = pts_d[c3[0] : c3[0] + c3[1]]
                g2 = pts_d[c3[0] + c3[1] :]
                g0 = g0[np.argsort(g0[:, 1])] if len(g0) else g0
                g1 = g1[np.argsort(g1[:, 1])] if len(g1) else g1
                g2 = g2[np.argsort(g2[:, 1])] if len(g2) else g2
                pts_s = np.vstack([g for g in (g0, g1, g2) if len(g) > 0])
                if len(pts_s) == 10:
                    shapes_10.append(pts_s)
                elif len(pts_s) > 10:
                    shapes_10.append(pts_s[:10])
        avg_shape = np.mean(np.stack(shapes_10, axis=0), axis=0).round(2).tolist() if shapes_10 else []

        # Mean score per named structural zone
        z_agg = []
        for zid, zname in ZONE_CATALOG.items():
            sc = float(np.mean([f.zone_scores.get(zid, 0.0) for f in flist]))
            z_agg.append({"zone_id": zid, "zone_name": zname, "score": round(sc, 4)})
        z_agg.sort(key=lambda z: z["score"], reverse=True)

        profiles.append(
            {
                "def_team": tname,
                "def_team_key": tk,
                "def_formation": form,
                "block_height": bh,
                "frames_count": cnt,
                "pct_of_defending": round(100.0 * cnt / tot_team, 1),
                "avg_backline_x": round(float(np.mean([f.backline_x for f in flist])), 1),
                "avg_midline_x": round(float(np.mean([f.midline_x for f in flist])), 1),
                "avg_frontline_x": round(float(np.mean([f.frontline_x for f in flist])), 1),
                "avg_block_length": round(float(np.mean([f.block_length for f in flist])), 1),
                "avg_block_width": round(float(np.mean([f.block_width for f in flist])), 1),
                "avg_gap_def_mid": round(float(np.mean([f.gap_def_mid for f in flist])), 1),
                "avg_gap_mid_att": round(float(np.mean([f.gap_mid_att for f in flist])), 1),
                "avg_undefendable_peak": round(float(np.mean([f.peak_undefendable for f in flist])), 3),
                "undefendable_grid": np.round(u_abs_mean, 4).tolist(),
                "rel_undefendable_grid": np.round(u_rel_mean, 4).tolist(),
                "avg_def_shape": avg_shape,
                "top_zones": z_agg[:8],
            }
        )

    profiles.sort(key=lambda p: p["frames_count"], reverse=True)
    return profiles
