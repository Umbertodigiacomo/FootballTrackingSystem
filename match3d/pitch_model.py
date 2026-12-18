"""Canonical FIFA 105x68m pitch geometry, line template renderer, and match presets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

# Standard UEFA Champions League / FIFA pitch dimensions (meters)
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

PENALTY_AREA_LENGTH = 16.5
PENALTY_AREA_WIDTH = 40.32
GOAL_AREA_LENGTH = 5.5
GOAL_AREA_WIDTH = 18.32
PENALTY_SPOT_DIST = 11.0
CENTER_CIRCLE_RADIUS = 9.15
GOAL_WIDTH = 7.32
GOAL_HEIGHT = 2.44
GOAL_DEPTH = 2.4


def get_pitch_line_segments() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Return list of straight FIFA pitch markings as ((x1, y1), (x2, y2)) in meters.

    Coordinate convention (matching standard tactical camera view):
      x in [0, 105]: left goal line -> right goal line
      y in [0, 68]:  far (top) touchline -> near (bottom) touchline
    """
    L, W = PITCH_LENGTH, PITCH_WIDTH
    cy = W / 2.0
    pa_y1, pa_y2 = cy - PENALTY_AREA_WIDTH / 2.0, cy + PENALTY_AREA_WIDTH / 2.0
    ga_y1, ga_y2 = cy - GOAL_AREA_WIDTH / 2.0, cy + GOAL_AREA_WIDTH / 2.0

    return [
        # Outer boundary
        ((0.0, 0.0), (L, 0.0)),
        ((0.0, W), (L, W)),
        ((0.0, 0.0), (0.0, W)),
        ((L, 0.0), (L, W)),
        # Halfway line
        ((L / 2.0, 0.0), (L / 2.0, W)),
        # Left penalty box
        ((0.0, pa_y1), (PENALTY_AREA_LENGTH, pa_y1)),
        ((0.0, pa_y2), (PENALTY_AREA_LENGTH, pa_y2)),
        ((PENALTY_AREA_LENGTH, pa_y1), (PENALTY_AREA_LENGTH, pa_y2)),
        # Left 6-yard box
        ((0.0, ga_y1), (GOAL_AREA_LENGTH, ga_y1)),
        ((0.0, ga_y2), (GOAL_AREA_LENGTH, ga_y2)),
        ((GOAL_AREA_LENGTH, ga_y1), (GOAL_AREA_LENGTH, ga_y2)),
        # Right penalty box
        ((L - PENALTY_AREA_LENGTH, pa_y1), (L, pa_y1)),
        ((L - PENALTY_AREA_LENGTH, pa_y2), (L, pa_y2)),
        ((L - PENALTY_AREA_LENGTH, pa_y1), (L - PENALTY_AREA_LENGTH, pa_y2)),
        # Right 6-yard box
        ((L - GOAL_AREA_LENGTH, ga_y1), (L, ga_y1)),
        ((L - GOAL_AREA_LENGTH, ga_y2), (L, ga_y2)),
        ((L - GOAL_AREA_LENGTH, ga_y1), (L - GOAL_AREA_LENGTH, ga_y2)),
    ]


def sample_pitch_template_points(step_m: float = 0.6) -> np.ndarray:
    """Return dense (N, 2) array of FIFA pitch line points (meters) for geometric alignment."""
    pts: list[tuple[float, float]] = []
    for (x1, y1), (x2, y2) in get_pitch_line_segments():
        dist = math.hypot(x2 - x1, y2 - y1)
        n = max(2, int(round(dist / step_m)) + 1)
        for i in range(n):
            t = i / (n - 1)
            pts.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))

    # Center circle
    cx, cy = PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0
    n_circ = int(round(2 * math.pi * CENTER_CIRCLE_RADIUS / step_m))
    for i in range(n_circ):
        ang = 2.0 * math.pi * i / n_circ
        pts.append((cx + CENTER_CIRCLE_RADIUS * math.cos(ang), cy + CENTER_CIRCLE_RADIUS * math.sin(ang)))

    # Penalty arcs (outside 16.5m box, centered at 11.0m / 94.0m)
    max_ang = math.acos((PENALTY_AREA_LENGTH - PENALTY_SPOT_DIST) / CENTER_CIRCLE_RADIUS)
    n_arc = 28
    for i in range(n_arc):
        ang = -max_ang + 2.0 * max_ang * i / (n_arc - 1)
        pts.append((PENALTY_SPOT_DIST + CENTER_CIRCLE_RADIUS * math.cos(ang), cy + CENTER_CIRCLE_RADIUS * math.sin(ang)))
        pts.append((PITCH_LENGTH - PENALTY_SPOT_DIST - CENTER_CIRCLE_RADIUS * math.cos(ang), cy + CENTER_CIRCLE_RADIUS * math.sin(ang)))

    return np.asarray(pts, dtype=np.float32)


def render_pitch_line_template(
    scale: float = 6.0,
    pad_m: float = 4.0,
    line_thickness: int = 2,
    blur_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render canonical FIFA white pitch markings on a clean black canvas.

    Returns:
        template: float32 image in [0, 1] of shape (H, W)
        M_pitch_to_tpl: 3x3 affine matrix mapping pitch meters (x, y) -> template pixels (u, v)
    """
    w = int(round((PITCH_LENGTH + 2 * pad_m) * scale))
    h = int(round((PITCH_WIDTH + 2 * pad_m) * scale))
    canvas = np.zeros((h, w), dtype=np.uint8)

    def to_px(x: float, y: float) -> tuple[int, int]:
        return (int(round((x + pad_m) * scale)), int(round((y + pad_m) * scale)))

    for (x1, y1), (x2, y2) in get_pitch_line_segments():
        cv2.line(canvas, to_px(x1, y1), to_px(x2, y2), 255, line_thickness, cv2.LINE_AA)

    cx, cy = PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0
    cv2.circle(canvas, to_px(cx, cy), int(round(CENTER_CIRCLE_RADIUS * scale)), 255, line_thickness, cv2.LINE_AA)
    cv2.circle(canvas, to_px(cx, cy), max(2, int(round(0.35 * scale))), 255, -1, cv2.LINE_AA)

    # Penalty arcs
    max_deg = math.degrees(math.acos((PENALTY_AREA_LENGTH - PENALTY_SPOT_DIST) / CENTER_CIRCLE_RADIUS))
    r_px = int(round(CENTER_CIRCLE_RADIUS * scale))
    cv2.ellipse(canvas, to_px(PENALTY_SPOT_DIST, cy), (r_px, r_px), 0, -max_deg, max_deg, 255, line_thickness, cv2.LINE_AA)
    cv2.ellipse(
        canvas,
        to_px(PITCH_LENGTH - PENALTY_SPOT_DIST, cy),
        (r_px, r_px),
        0,
        180 - max_deg,
        180 + max_deg,
        255,
        line_thickness,
        cv2.LINE_AA,
    )
    # Penalty spots
    cv2.circle(canvas, to_px(PENALTY_SPOT_DIST, cy), max(2, int(round(0.3 * scale))), 255, -1, cv2.LINE_AA)
    cv2.circle(canvas, to_px(PITCH_LENGTH - PENALTY_SPOT_DIST, cy), max(2, int(round(0.3 * scale))), 255, -1, cv2.LINE_AA)

    tpl = canvas.astype(np.float32) / 255.0
    if blur_sigma > 0:
        tpl = cv2.GaussianBlur(tpl, (0, 0), blur_sigma)
        if tpl.max() > 0:
            tpl /= tpl.max()

    M_pitch_to_tpl = np.array(
        [
            [scale, 0.0, pad_m * scale],
            [0.0, scale, pad_m * scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return tpl, M_pitch_to_tpl


def render_pitch_line_mask_in_frame(
    H_pitch_to_img: np.ndarray,
    frame_shape: tuple[int, int],
    line_thickness: int = 4,
) -> np.ndarray:
    """Project canonical FIFA pitch lines into camera frame pixel coordinates as a uint8 mask."""
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    # Canonical projective sign guard: ensure pitch center projects with positive z
    H_p2i = np.asarray(H_pitch_to_img, dtype=np.float64)
    z_mid = float(H_p2i[2, 0] * (PITCH_LENGTH * 0.5) + H_p2i[2, 1] * (PITCH_WIDTH * 0.5) + H_p2i[2, 2])
    if z_mid < 0.0:
        H_p2i = -H_p2i

    def proj(pts_xy: np.ndarray) -> np.ndarray | None:
        pts_h = np.hstack([pts_xy, np.ones((len(pts_xy), 1), dtype=np.float64)])
        p = (H_p2i @ pts_h.T).T
        ok = p[:, 2] > 1e-3
        if int(ok.sum()) < 2:
            return None
        p_ok = p[ok]
        xy = p_ok[:, :2] / p_ok[:, 2:3]
        if not np.isfinite(xy).all():
            return None
        return np.clip(xy, [-4 * w, -4 * h], [5 * w, 5 * h])

    for (x1, y1), (x2, y2) in get_pitch_line_segments():
        seg = np.array([[x1, y1], [x2, y2]], dtype=np.float64)
        t = np.linspace(0, 1, 12)[:, None]
        pts = seg[0] * (1 - t) + seg[1] * t
        pr = proj(pts)
        if pr is not None:
            cv2.polylines(mask, [np.round(pr).astype(np.int32)], False, 255, line_thickness, cv2.LINE_AA)

    cx, cy = PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0
    angs = np.linspace(0, 2 * math.pi, 65)
    c_pts = np.column_stack([cx + CENTER_CIRCLE_RADIUS * np.cos(angs), cy + CENTER_CIRCLE_RADIUS * np.sin(angs)])
    pr_c = proj(c_pts)
    if pr_c is not None:
        cv2.polylines(mask, [np.round(pr_c).astype(np.int32)], True, 255, line_thickness, cv2.LINE_AA)

    max_ang = math.acos((PENALTY_AREA_LENGTH - PENALTY_SPOT_DIST) / CENTER_CIRCLE_RADIUS)
    a_angs = np.linspace(-max_ang, max_ang, 25)
    la_pts = np.column_stack([PENALTY_SPOT_DIST + CENTER_CIRCLE_RADIUS * np.cos(a_angs), cy + CENTER_CIRCLE_RADIUS * np.sin(a_angs)])
    ra_pts = np.column_stack([PITCH_LENGTH - PENALTY_SPOT_DIST - CENTER_CIRCLE_RADIUS * np.cos(a_angs), cy + CENTER_CIRCLE_RADIUS * np.sin(a_angs)])
    pr_la = proj(la_pts)
    if pr_la is not None:
        cv2.polylines(mask, [np.round(pr_la).astype(np.int32)], False, 255, line_thickness, cv2.LINE_AA)
    pr_ra = proj(ra_pts)
    if pr_ra is not None:
        cv2.polylines(mask, [np.round(pr_ra).astype(np.int32)], False, 255, line_thickness, cv2.LINE_AA)

    return mask


# 2022 UEFA Champions League Final — Liverpool vs Real Madrid (Stade de France, 28 May 2022)
# 1st half sides: Real Madrid (White) defends LEFT goal (x=0), Liverpool (Red) defends RIGHT goal (x=105).
# Tactical view orientation: y=0 is FAR (top) touchline, y=68 is NEAR (bottom) touchline.
# Therefore:
#   - Real Madrid (facing +x): Left flank = y~10 (top), Right flank = y~58 (bottom)
#   - Liverpool   (facing -x): Right flank = y~10 (top), Left flank = y~58 (bottom)
UCL_2022_FINAL_PRESET: dict[str, Any] = {
    "match_title": "Liverpool vs Real Madrid — 2022 UEFA Champions League Final",
    "venue": "Stade de France, Saint-Denis (Paris)",
    "date": "2022-05-28",
    "kickoff_video_sec": 165.0,
    "team_left": {
        "id": "real_madrid",
        "name": "Real Madrid",
        "short": "RMA",
        "formation": "4-3-3",
        "jersey_hex": "#F4F6FA",
        "shorts_hex": "#FFFFFF",
        "socks_hex": "#EAEFF5",
        "accent_hex": "#1B3F8B",
        "gk_hex": "#52C79A",
        "manager": "Carlo Ancelotti",
        # (number, name, role, norm_x_from_own_goal [0..1], norm_y [0=top/left-flank .. 1=bottom/right-flank])
        "players": [
            {"num": 1, "name": "Thibaut Courtois", "short": "Courtois", "role": "GK", "ax": 0.05, "ay": 0.50},
            {"num": 23, "name": "Ferland Mendy", "short": "Mendy", "role": "LB", "ax": 0.25, "ay": 0.14},
            {"num": 4, "name": "David Alaba", "short": "Alaba", "role": "LCB", "ax": 0.21, "ay": 0.36},
            {"num": 3, "name": "Éder Militão", "short": "Militão", "role": "RCB", "ax": 0.21, "ay": 0.64},
            {"num": 2, "name": "Dani Carvajal", "short": "Carvajal", "role": "RB", "ax": 0.25, "ay": 0.86},
            {"num": 8, "name": "Toni Kroos", "short": "Kroos", "role": "LCM", "ax": 0.44, "ay": 0.28},
            {"num": 14, "name": "Casemiro", "short": "Casemiro", "role": "CDM", "ax": 0.38, "ay": 0.50},
            {"num": 10, "name": "Luka Modrić", "short": "Modrić", "role": "RCM", "ax": 0.46, "ay": 0.72},
            {"num": 20, "name": "Vinícius Júnior", "short": "Vinícius Jr", "role": "LW", "ax": 0.66, "ay": 0.16},
            {"num": 9, "name": "Karim Benzema", "short": "Benzema", "role": "CF", "ax": 0.68, "ay": 0.50},
            {"num": 15, "name": "Federico Valverde", "short": "Valverde", "role": "RW", "ax": 0.60, "ay": 0.84},
        ],
    },
    "team_right": {
        "id": "liverpool",
        "name": "Liverpool",
        "short": "LIV",
        "formation": "4-3-3",
        "jersey_hex": "#C8102E",
        "shorts_hex": "#B50E29",
        "socks_hex": "#C8102E",
        "accent_hex": "#F6EB61",
        "gk_hex": "#1B1E24",
        "manager": "Jürgen Klopp",
        # norm_x_from_own_goal [0..1] (will be flipped to 1-ax since defending RIGHT goal in 1st half)
        # norm_y [0=top/right-flank .. 1=bottom/left-flank]
        "players": [
            {"num": 1, "name": "Alisson Becker", "short": "Alisson", "role": "GK", "ax": 0.06, "ay": 0.50},
            {"num": 66, "name": "Trent Alexander-Arnold", "short": "Alexander-Arnold", "role": "RB", "ax": 0.30, "ay": 0.13},
            {"num": 5, "name": "Ibrahima Konaté", "short": "Konaté", "role": "RCB", "ax": 0.22, "ay": 0.36},
            {"num": 4, "name": "Virgil van Dijk", "short": "Van Dijk", "role": "LCB", "ax": 0.22, "ay": 0.64},
            {"num": 26, "name": "Andy Robertson", "short": "Robertson", "role": "LB", "ax": 0.30, "ay": 0.87},
            {"num": 14, "name": "Jordan Henderson", "short": "Henderson", "role": "RCM", "ax": 0.46, "ay": 0.28},
            {"num": 3, "name": "Fabinho", "short": "Fabinho", "role": "CDM", "ax": 0.40, "ay": 0.50},
            {"num": 6, "name": "Thiago Alcântara", "short": "Thiago", "role": "LCM", "ax": 0.46, "ay": 0.72},
            {"num": 11, "name": "Mohamed Salah", "short": "Salah", "role": "RW", "ax": 0.68, "ay": 0.17},
            {"num": 10, "name": "Sadio Mané", "short": "Mané", "role": "CF", "ax": 0.68, "ay": 0.50},
            {"num": 23, "name": "Luis Díaz", "short": "Luis Díaz", "role": "LW", "ax": 0.66, "ay": 0.83},
        ],
    },
    "referee": {
        "name": "Clément Turpin",
        "jersey_hex": "#38BDF8",
        "shorts_hex": "#111827",
    },
}


# 2021-22 Premier League — Manchester City 2-3 Tottenham Hotspur (Etihad Stadium, 19 Feb 2022)
# 1st half sides: Man City (Sky Blue + White shorts) defends LEFT goal (x=0),
#                 Tottenham (White + Dark Navy shorts) defends RIGHT goal (x=105).
# Tactical orientation: y=0 is FAR (top) touchline, y=68 is NEAR (bottom) touchline.
MCI_TOT_2022_PRESET: dict[str, Any] = {
    "match_title": "Manchester City vs Tottenham Hotspur — Premier League 2022",
    "venue": "Etihad Stadium, Manchester",
    "date": "2022-02-19",
    "kickoff_video_sec": 34.0,
    "team_left": {
        "id": "man_city",
        "name": "Manchester City",
        "short": "MCI",
        "formation": "4-3-3",
        "jersey_hex": "#6CABDD",
        "shorts_hex": "#FFFFFF",
        "socks_hex": "#6CABDD",
        "accent_hex": "#1C2C5B",
        "gk_hex": "#22C55E",
        "manager": "Pep Guardiola",
        # Facing +x: Left flank = y~10 (top), Right flank = y~58 (bottom)
        "players": [
            {"num": 31, "name": "Ederson", "short": "Ederson", "role": "GK", "ax": 0.06, "ay": 0.50},
            {"num": 27, "name": "João Cancelo", "short": "Cancelo", "role": "LB", "ax": 0.28, "ay": 0.14},
            {"num": 14, "name": "Aymeric Laporte", "short": "Laporte", "role": "LCB", "ax": 0.22, "ay": 0.36},
            {"num": 3, "name": "Rúben Dias", "short": "Rúben Dias", "role": "RCB", "ax": 0.22, "ay": 0.64},
            {"num": 2, "name": "Kyle Walker", "short": "Walker", "role": "RB", "ax": 0.28, "ay": 0.86},
            {"num": 8, "name": "İlkay Gündoğan", "short": "Gündoğan", "role": "LCM", "ax": 0.48, "ay": 0.28},
            {"num": 16, "name": "Rodri", "short": "Rodri", "role": "CDM", "ax": 0.40, "ay": 0.50},
            {"num": 17, "name": "Kevin De Bruyne", "short": "De Bruyne", "role": "RCM", "ax": 0.48, "ay": 0.72},
            {"num": 7, "name": "Raheem Sterling", "short": "Sterling", "role": "LW", "ax": 0.68, "ay": 0.16},
            {"num": 47, "name": "Phil Foden", "short": "Foden", "role": "CF", "ax": 0.68, "ay": 0.50},
            {"num": 20, "name": "Bernardo Silva", "short": "Bernardo", "role": "RW", "ax": 0.64, "ay": 0.84},
        ],
    },
    "team_right": {
        "id": "tottenham",
        "name": "Tottenham Hotspur",
        "short": "TOT",
        "formation": "3-4-2-1",
        "jersey_hex": "#F8FAFC",
        "shorts_hex": "#132257",
        "socks_hex": "#F8FAFC",
        "accent_hex": "#132257",
        "gk_hex": "#F97316",
        "manager": "Antonio Conte",
        # Defending RIGHT goal in 1st half (facing -x): Right flank = y~10 (top), Left flank = y~58 (bottom)
        "players": [
            {"num": 1, "name": "Hugo Lloris", "short": "Lloris", "role": "GK", "ax": 0.05, "ay": 0.50},
            {"num": 12, "name": "Emerson Royal", "short": "Emerson", "role": "RWB", "ax": 0.30, "ay": 0.13},
            {"num": 4, "name": "Cristian Romero", "short": "Romero", "role": "RCB", "ax": 0.21, "ay": 0.29},
            {"num": 15, "name": "Eric Dier", "short": "Dier", "role": "CB", "ax": 0.19, "ay": 0.50},
            {"num": 33, "name": "Ben Davies", "short": "Davies", "role": "LCB", "ax": 0.21, "ay": 0.71},
            {"num": 19, "name": "Ryan Sessegnon", "short": "Sessegnon", "role": "LWB", "ax": 0.30, "ay": 0.87},
            {"num": 30, "name": "Rodrigo Bentancur", "short": "Bentancur", "role": "RCM", "ax": 0.40, "ay": 0.37},
            {"num": 5, "name": "Pierre-Emile Højbjerg", "short": "Højbjerg", "role": "LCM", "ax": 0.40, "ay": 0.63},
            {"num": 21, "name": "Dejan Kulusevski", "short": "Kulusevski", "role": "RW", "ax": 0.60, "ay": 0.23},
            {"num": 10, "name": "Harry Kane", "short": "Kane", "role": "ST", "ax": 0.68, "ay": 0.50},
            {"num": 7, "name": "Son Heung-min", "short": "Son", "role": "LW", "ax": 0.60, "ay": 0.77},
        ],
    },
    "referee": {
        "name": "Anthony Taylor",
        "jersey_hex": "#18181B",
        "shorts_hex": "#111827",
    },
}


MATCH_PRESETS: dict[str, dict[str, Any]] = {
    "ucl_2022": UCL_2022_FINAL_PRESET,
    "mci_tot_2022": MCI_TOT_2022_PRESET,
}


def get_match_preset(name: str | None) -> dict[str, Any] | None:
    """Resolve a named built-in match preset (returns None for 'auto')."""
    if not name or name == "auto":
        return None
    return MATCH_PRESETS.get(name)


def resize_frame_to_work(frame: np.ndarray, max_width: int = 640) -> np.ndarray:
    """Normalize high-res (720p/1080p/4K) frames to canonical working width (~640px) for consistent CV scale & speed."""
    h, w = frame.shape[:2]
    if w <= max_width + 40:
        return frame
    scale = max_width / float(w)
    new_h = max(2, int(round(h * scale)) // 2 * 2)
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def work_dimensions(width: int, height: int, max_width: int = 640) -> tuple[int, int]:
    """Return canonical working (width, height) corresponding to resize_frame_to_work."""
    if width <= max_width + 40:
        return width, height
    scale = max_width / float(width)
    new_h = max(2, int(round(height * scale)) // 2 * 2)
    return max_width, new_h


def make_generic_preset(
    team_left_hex: str = "#F4F6FA",
    team_right_hex: str = "#D9232E",
    gk_left_hex: str = "#4ADE80",
    gk_right_hex: str = "#1F2937",
    match_title: str = "Reconstructed Match",
    team_left_name: str = "Home Team",
    team_right_name: str = "Away Team",
) -> dict[str, Any]:
    """Build a generic 11v11 team preset for any arbitrary input match video."""
    roles = [
        (1, "GK", 0.05, 0.50),
        (2, "FB-T", 0.26, 0.14),
        (4, "CB-T", 0.21, 0.36),
        (5, "CB-B", 0.21, 0.64),
        (3, "FB-B", 0.26, 0.86),
        (8, "CM-T", 0.45, 0.28),
        (6, "CDM", 0.39, 0.50),
        (10, "CM-B", 0.45, 0.72),
        (11, "W-T", 0.66, 0.16),
        (9, "CF", 0.68, 0.50),
        (7, "W-B", 0.66, 0.84),
    ]
    tl_n = (team_left_name or "Home Team").strip()
    tr_n = (team_right_name or "Away Team").strip()
    tl_s = "".join(c for c in tl_n.upper() if c.isalnum())[:3] or "HMA"
    tr_s = "".join(c for c in tr_n.upper() if c.isalnum())[:3] or "AWB"
    return {
        "match_title": match_title,
        "venue": "3D Reconstructed Stadium",
        "date": "",
        "kickoff_video_sec": 0.0,
        "team_left": {
            "id": "team_a",
            "name": tl_n,
            "short": tl_s,
            "formation": "4-3-3",
            "jersey_hex": team_left_hex,
            "shorts_hex": team_left_hex,
            "socks_hex": team_left_hex,
            "accent_hex": "#1E293B",
            "gk_hex": gk_left_hex,
            "manager": f"{tl_n} Manager",
            "players": [
                {"num": n, "name": f"{tl_n} #{n} ({r})", "short": f"{tl_s}#{n}", "role": r, "ax": ax, "ay": ay}
                for n, r, ax, ay in roles
            ],
        },
        "team_right": {
            "id": "team_b",
            "name": tr_n,
            "short": tr_s,
            "formation": "4-3-3",
            "jersey_hex": team_right_hex,
            "shorts_hex": team_right_hex,
            "socks_hex": team_right_hex,
            "accent_hex": "#F8FAFC",
            "gk_hex": gk_right_hex,
            "manager": f"{tr_n} Manager",
            "players": [
                {"num": n, "name": f"{tr_n} #{n} ({r})", "short": f"{tr_s}#{n}", "role": r, "ax": ax, "ay": ay}
                for n, r, ax, ay in roles
            ],
        },
        "referee": {
            "name": "Referee",
            "jersey_hex": "#38BDF8",
            "shorts_hex": "#111827",
        },
    }
