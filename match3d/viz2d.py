"""2D tactical pitch visualizations (animated match radar video + publication-grade analytical plots + CSV stats)."""

from __future__ import annotations

import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

from .pitch_model import (
    CENTER_CIRCLE_RADIUS,
    GOAL_AREA_LENGTH,
    GOAL_AREA_WIDTH,
    PENALTY_AREA_LENGTH,
    PENALTY_AREA_WIDTH,
    PENALTY_SPOT_DIST,
    PITCH_LENGTH,
    PITCH_WIDTH,
)


def _draw_mpl_pitch(ax: plt.Axes, bg_dark: str = "#163822", bg_light: str = "#1C442A", line_col: str = "#E2F2E6") -> None:
    """Render a crisp publication-grade FIFA 105x68m pitch on a matplotlib Axes."""
    L, W = PITCH_LENGTH, PITCH_WIDTH
    cy = W / 2.0
    ax.set_facecolor(bg_dark)

    # Mowed stripes (18 bands across 105m)
    n_stripes = 18
    sw = L / n_stripes
    for i in range(n_stripes):
        col = bg_light if i % 2 == 0 else bg_dark
        ax.add_patch(patches.Rectangle((i * sw, 0), sw, W, facecolor=col, edgecolor="none", zorder=0))

    kw = dict(color=line_col, lw=1.35, alpha=0.88, zorder=1)
    # Outer boundary + halfway line
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], **kw)
    ax.plot([L / 2, L / 2], [0, W], **kw)
    # Center circle & spot
    ax.add_patch(patches.Circle((L / 2, cy), CENTER_CIRCLE_RADIUS, fill=False, **kw))
    ax.scatter([L / 2], [cy], color=line_col, s=16, zorder=2)

    # Penalty areas & 6-yard boxes
    pa_y1 = cy - PENALTY_AREA_WIDTH / 2.0
    ga_y1 = cy - GOAL_AREA_WIDTH / 2.0
    ax.add_patch(patches.Rectangle((0, pa_y1), PENALTY_AREA_LENGTH, PENALTY_AREA_WIDTH, fill=False, **kw))
    ax.add_patch(patches.Rectangle((L - PENALTY_AREA_LENGTH, pa_y1), PENALTY_AREA_LENGTH, PENALTY_AREA_WIDTH, fill=False, **kw))
    ax.add_patch(patches.Rectangle((0, ga_y1), GOAL_AREA_LENGTH, GOAL_AREA_WIDTH, fill=False, **kw))
    ax.add_patch(patches.Rectangle((L - GOAL_AREA_LENGTH, ga_y1), GOAL_AREA_LENGTH, GOAL_AREA_WIDTH, fill=False, **kw))

    # Goals
    ax.add_patch(patches.Rectangle((-2.2, cy - 3.66), 2.2, 7.32, fill=False, color=line_col, lw=1.6, alpha=0.7, zorder=1))
    ax.add_patch(patches.Rectangle((L, cy - 3.66), 2.2, 7.32, fill=False, color=line_col, lw=1.6, alpha=0.7, zorder=1))

    # Penalty spots & arcs
    ax.scatter([PENALTY_SPOT_DIST, L - PENALTY_SPOT_DIST], [cy, cy], color=line_col, s=14, zorder=2)
    max_deg = math.degrees(math.acos((PENALTY_AREA_LENGTH - PENALTY_SPOT_DIST) / CENTER_CIRCLE_RADIUS))
    ax.add_patch(patches.Arc((PENALTY_SPOT_DIST, cy), 2 * CENTER_CIRCLE_RADIUS, 2 * CENTER_CIRCLE_RADIUS, angle=0, theta1=-max_deg, theta2=max_deg, **kw))
    ax.add_patch(patches.Arc((L - PENALTY_SPOT_DIST, cy), 2 * CENTER_CIRCLE_RADIUS, 2 * CENTER_CIRCLE_RADIUS, angle=0, theta1=180 - max_deg, theta2=180 + max_deg, **kw))

    ax.set_xlim(-3.5, L + 3.5)
    # Invert y so y=0 is TOP (far touchline) matching the broadcast camera perspective!
    ax.set_ylim(W + 3.0, -3.0)
    ax.set_aspect("equal")
    ax.axis("off")


def _contrast_text_hex(bg_hex: str) -> str:
    h = bg_hex.lstrip("#")
    if len(h) != 6:
        return "#FFFFFF"
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "#0F172A" if lum > 150 else "#FFFFFF"


def generate_analytical_plots(bundle: dict[str, Any], out_dir: str, prefix: str | None = None) -> dict[str, str]:
    """Generate 4 high-resolution 2D analytical figures + CSV/JSON player stat exports."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    meta = bundle["meta"]
    entities = bundle["entities"]
    frames = bundle["frames"]
    analytics = bundle["analytics"]
    players = analytics["players"]
    pass_net = analytics["pass_network"]
    events = analytics["events"]
    teams = analytics["teams"]

    t_left = meta["team_left"]
    t_right = meta["team_right"]
    p_by_id = {p["id"]: p for p in players}
    e_idx_by_id = {e["id"]: i for i, e in enumerate(entities)}

    # Dynamic match-clock span label for figure titles
    t0_m = max(0.0, float(meta.get("video_start_sec", 0.0)) - float(meta.get("kickoff_video_sec", 0.0)))
    t1_m = t0_m + float(meta.get("duration_sec", 0.0))
    m0, s0 = divmod(int(round(t0_m)), 60)
    m1, s1 = divmod(int(round(t1_m)), 60)
    span_label = f"{m0:02d}:{s0:02d}–{m1:02d}:{s1:02d}"

    file_prefix = prefix or (Path(meta.get("video_name", "match")).stem[:28].replace(" ", "_") or "match")
    paths: dict[str, str] = {}

    # 1. Export CSV & JSON stats
    csv_path = od / f"{file_prefix}_player_stats.csv"
    cols = [
        "team_short", "num", "name", "role", "observed_sec", "observed_pct",
        "distance_observed_m", "distance_total_m", "pace_m_per_min",
        "avg_speed_kmh", "max_speed_kmh", "high_speed_dist_m", "sprints",
        "touches", "possession_sec", "passes_attempted", "passes_completed",
        "pass_accuracy_pct", "progressive_passes", "box_entry_passes",
        "carries", "carry_distance_m", "shots", "shots_on_target",
        "saves", "recoveries", "avg_x", "avg_y", "att_third_pct",
    ]
    sorted_players = sorted(players, key=lambda p: (0 if p["team_key"] == "team_left" else 1, p["num"]))
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in sorted_players:
            w.writerow({c: p.get(c, "") for c in cols})
    paths["stats_csv"] = str(csv_path)

    json_stats_path = od / f"{file_prefix}_player_stats.json"
    with open(json_stats_path, "w") as f:
        json.dump(
            {"meta": meta, "teams": teams, "players": sorted_players, "pass_network": pass_net, "events": events},
            f,
            indent=2,
        )
    paths["stats_json"] = str(json_stats_path)

    # 2. Figure 1: Tactical Average Positions & Passing Networks (Side-by-Side)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.2), facecolor="#0B1320")
    fig.suptitle(
        f"{meta['match_title']} — Average Positions & Passing Networks ({span_label})",
        color="#F8FAFC",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    tl_col = t_left.get("jersey_hex", "#F8FAFC")
    tr_col = t_right.get("jersey_hex", "#DC2626")
    for ax, tk, tmeta, edge_col, node_col, arrow_dir in [
        (axes[0], "team_left", t_left, "#93C5FD", tl_col, "Attacking ->"),
        (axes[1], "team_right", t_right, "#FDE68A" if tr_col.upper().startswith("#F") else "#FCA5A5", tr_col, "<- Attacking"),
    ]:
        _draw_mpl_pitch(ax)
        tsum = teams[tk]
        ax.set_title(
            f"{tmeta['name']} ({arrow_dir})  |  Poss: {tsum['possession_pct']}%  |  Passes: {tsum['passes_completed']}/{tsum['passes_attempted']} ({tsum['pass_accuracy_pct']}%)",
            color="#E2E8F0",
            fontsize=11.5,
            fontweight="bold",
            pad=8,
        )
        # Draw passing edges
        max_cnt = max([e["count"] for e in pass_net if e["team"] == tk] or [1])
        for edge in pass_net:
            if edge["team"] != tk:
                continue
            p1, p2 = p_by_id.get(edge["from"]), p_by_id.get(edge["to"])
            if not p1 or not p2:
                continue
            lw = 1.0 + 4.5 * (edge["count"] / max_cnt)
            alpha = 0.28 + 0.58 * (edge["count"] / max_cnt)
            ax.plot([p1["avg_x"], p2["avg_x"]], [p1["avg_y"], p2["avg_y"]], color=edge_col, lw=lw, alpha=alpha, zorder=3)

        # Draw player nodes sized by touches
        for p in sorted_players:
            if p["team_key"] != tk:
                continue
            r = 2.1 + 0.14 * min(p["touches"], 18)
            col = tmeta["gk_hex"] if p["is_gk"] else node_col
            tcol = _contrast_text_hex(col)
            circ = patches.Circle((p["avg_x"], p["avg_y"]), r, facecolor=col, edgecolor="#0F172A", lw=1.6, zorder=5)
            ax.add_patch(circ)
            ax.text(p["avg_x"], p["avg_y"], str(p["num"]), color=tcol, fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=6)
            ax.text(
                p["avg_x"],
                p["avg_y"] + r + 2.1,
                p["short"],
                color="#F1F5F9",
                fontsize=7.6,
                fontweight="bold",
                ha="center",
                va="top",
                bbox=dict(boxstyle="round,pad=0.14", fc="#0B1320", ec="none", alpha=0.72),
                zorder=7,
            )

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    p1_path = od / "tactical_passing_network.png"
    fig.savefig(p1_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["passing_network_png"] = str(p1_path)

    # 3. Figure 2: Team Spatial Heatmaps & High-Speed Sprint Vectors (> 20 km/h)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.2), facecolor="#0B1320")
    fig.suptitle(
        f"{meta['match_title']} — Team Spatial Heatmaps & High-Speed Sprints (>20 km/h)",
        color="#F8FAFC",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )
    dt = float(meta["dt"])
    for ax, tk, tmeta, cmap_colors, sprint_col in [
        (axes[0], "team_left", t_left, [(0, 0, 0, 0), (0.25, 0.65, 1.0, 0.45), (0.95, 0.97, 1.0, 0.85)], "#38BDF8"),
        (axes[1], "team_right", t_right, [(0, 0, 0, 0), (0.95, 0.32, 0.15, 0.48), (1.0, 0.88, 0.25, 0.88)], "#FACC15"),
    ]:
        _draw_mpl_pitch(ax)
        ax.set_title(
            f"{tmeta['name']} Territorial Occupancy & Sprint Runs (Sprints: {teams[tk]['sprints']})",
            color="#E2E8F0",
            fontsize=11.5,
            fontweight="bold",
            pad=8,
        )
        all_x, all_y = [], []
        for p in sorted_players:
            if p["team_key"] != tk or p["is_gk"]:
                continue
            ei = e_idx_by_id[p["id"]]
            xs = np.asarray(frames["ex"][ei], dtype=np.float32)
            ys = np.asarray(frames["ey"][ei], dtype=np.float32)
            obs = np.asarray(frames["eobs"][ei], dtype=bool)
            all_x.append(xs[obs])
            all_y.append(ys[obs])

            # Plot sprint segments (> 5.6 m/s ~ 20.2 km/h)
            vx = np.gradient(xs, dt)
            vy = np.gradient(ys, dt)
            spd = np.hypot(vx, vy)
            sp_mask = (spd >= 5.6) & obs
            i = 0
            while i < len(xs):
                if not sp_mask[i]:
                    i += 1
                    continue
                j = i
                while j < len(xs) and sp_mask[j]:
                    j += 1
                if j - i >= max(2, int(round(0.6 / dt))):
                    dist_s = math.hypot(xs[j - 1] - xs[i], ys[j - 1] - ys[i])
                    if dist_s >= 4.0:
                        ax.annotate(
                            "",
                            xy=(xs[j - 1], ys[j - 1]),
                            xytext=(xs[i], ys[i]),
                            arrowprops=dict(arrowstyle="->", color=sprint_col, lw=1.6, alpha=0.82),
                            zorder=4,
                        )
                i = j

        if all_x:
            gx = np.concatenate(all_x)
            gy = np.concatenate(all_y)
            H, _, _ = np.histogram2d(gx, gy, bins=[42, 28], range=[[0, PITCH_LENGTH], [0, PITCH_WIDTH]])
            H = gaussian_filter(H.T, sigma=1.6)
            cmap = LinearSegmentedColormap.from_list("hm", cmap_colors)
            ax.imshow(H, extent=[0, PITCH_LENGTH, PITCH_WIDTH, 0], origin="upper", cmap=cmap, aspect="auto", zorder=2)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    p2_path = od / "team_heatmaps_and_sprints.png"
    fig.savefig(p2_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["heatmaps_png"] = str(p2_path)

    # 4. Figure 3: Complete Per-Player Physical & Technical Comparison (All 22 Players)
    fig, axes = plt.subplots(1, 3, figsize=(18, 9.2), facecolor="#0B1320", sharey=True)
    fig.suptitle(
        f"{meta['match_title']} — Individual Player Metrics (All 22 Players, Chunk 2)",
        color="#F8FAFC",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    ordered = sorted(players, key=lambda p: (0 if p["team_key"] == "team_right" else 1, p["distance_observed_m"]))
    labels = [f"{p['team_short']} #{p['num']} {p['short']} ({p['role']})" for p in ordered]
    bar_cols = ["#DC2626" if p["team_key"] == "team_right" else "#E2E8F0" for p in ordered]
    y_pos = np.arange(len(ordered))

    metrics = [
        ("distance_observed_m", "Tracked Distance Covered (m)", "m"),
        ("max_speed_kmh", "Peak Sprint Speed (km/h)", " km/h"),
        ("touches", "Ball Touches (Completed Passes in White)", ""),
    ]
    for ax, (key, title, unit) in zip(axes, metrics):
        ax.set_facecolor("#111C2D")
        vals = [p[key] for p in ordered]
        bars = ax.barh(y_pos, vals, color=bar_cols, edgecolor="#334155", height=0.72, alpha=0.92)
        if key == "touches":
            comp_vals = [p["passes_completed"] for p in ordered]
            ax.barh(y_pos, comp_vals, color="#38BDF8", height=0.38, alpha=0.9, label="Completed Passes")
            ax.legend(loc="lower right", facecolor="#0B1320", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8.5)
        ax.set_title(title, color="#E2E8F0", fontsize=11, fontweight="bold", pad=8)
        ax.grid(axis="x", color="#334155", alpha=0.45, linestyle="--")
        ax.tick_params(colors="#CBD5E1", labelsize=8.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#475569")
        max_v = max(vals or [1.0])
        for bar, val in zip(bars, vals):
            ax.text(val + max_v * 0.018, bar.get_y() + bar.get_height() / 2, f"{val:.1f}{unit}" if isinstance(val, float) else f"{val}{unit}", color="#F8FAFC", va="center", fontsize=8.0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, color="#F8FAFC", fontsize=9.0, fontweight="semibold")
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    p3_path = od / "player_physical_stats.png"
    fig.savefig(p3_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["player_stats_png"] = str(p3_path)

    # 5. Figure 4: Match Territory, Ball 3D Altitude & Key Events Timeline
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 7.6), facecolor="#0B1320", sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    fig.suptitle(
        f"{meta['match_title']} — Territory Tilt, 3D Ball Flight & Key Match Events",
        color="#F8FAFC",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )
    bx = np.asarray(frames["bx"], dtype=np.float32)
    bz = np.asarray(frames["bz"], dtype=np.float32)
    t_match_min = ((meta["video_start_sec"] + np.arange(len(bx)) * dt) - meta["kickoff_video_sec"]) / 60.0

    ax1.set_facecolor("#111C2D")
    ax1.axhline(52.5, color="#94A3B8", lw=1.2, ls="--", alpha=0.8)
    ax1.axhline(35.0, color="#DC2626", lw=0.9, ls=":", alpha=0.55)
    ax1.axhline(70.0, color="#E2E8F0", lw=0.9, ls=":", alpha=0.55)
    ax1.fill_between(t_match_min, 52.5, bx, where=(bx <= 52.5), color="#DC2626", alpha=0.35, label="Liverpool Attacking Half (x < 52.5m)")
    ax1.fill_between(t_match_min, 52.5, bx, where=(bx >= 52.5), color="#93C5FD", alpha=0.32, label="Real Madrid Attacking Half (x > 52.5m)")
    ax1.plot(t_match_min, bx, color="#F8FAFC", lw=1.1, alpha=0.88)

    # Annotate shots & key box entries
    for ev in events:
        if ev["type"] in ("shot_saved", "shot", "box_entry"):
            tm = ((meta["video_start_sec"] + ev["time_sec"]) - meta["kickoff_video_sec"]) / 60.0
            col = "#FACC15" if "shot" in ev["type"] else "#38BDF8"
            ax1.axvline(tm, color=col, lw=1.1, alpha=0.65)
            ax1.scatter([tm], [ev["x1"]], color=col, s=42, zorder=5)

    ax1.set_ylabel("Ball Pitch X (m)\n0m = RMA Goal | 105m = LIV Goal", color="#E2E8F0", fontsize=10)
    ax1.set_ylim(0, 105)
    ax1.legend(loc="upper right", facecolor="#0B1320", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=9)
    ax1.tick_params(colors="#CBD5E1")
    ax1.grid(alpha=0.25, color="#475569")

    ax2.set_facecolor("#111C2D")
    ax2.fill_between(t_match_min, 0, bz, color="#34D399", alpha=0.45)
    ax2.plot(t_match_min, bz, color="#6EE7B7", lw=1.2, label="Reconstructed 3D Ball Altitude z(t)")
    ax2.set_ylabel("Ball Height z (m)", color="#E2E8F0", fontsize=10)
    ax2.set_xlabel("Match Clock (Minutes — 1st Half)", color="#E2E8F0", fontsize=10.5)
    ax2.legend(loc="upper right", facecolor="#0B1320", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=9)
    ax2.tick_params(colors="#CBD5E1")
    ax2.grid(alpha=0.25, color="#475569")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    p4_path = od / "match_momentum_territory.png"
    fig.savefig(p4_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["momentum_png"] = str(p4_path)

    return paths


def _hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def render_2d_tactical_video(
    bundle: dict[str, Any],
    output_mp4_path: str,
    out_fps: int = 25,
    width: int = 1280,
    height: int = 720,
) -> str:
    """Render a broadcast-grade 1280x720 25fps animated 2D tactical visualization video of the match."""
    meta = bundle["meta"]
    entities = bundle["entities"]
    frames = bundle["frames"]
    analytics = bundle["analytics"]
    events = analytics["events"]
    teams = analytics["teams"]

    n_src = int(meta["n_frames"])
    dt_src = float(meta["dt"])
    total_dur = (n_src - 1) * dt_src
    n_out = max(1, int(round(total_dur * out_fps)))

    # Pitch drawing rectangle inside 1280x720 frame
    header_h = 68
    footer_h = 52
    margin_x = 76
    margin_y = 22
    avail_w = width - 2 * margin_x
    avail_h = height - header_h - footer_h - 2 * margin_y
    scale = min(avail_w / PITCH_LENGTH, avail_h / PITCH_WIDTH)
    pw = int(round(PITCH_LENGTH * scale))
    ph = int(round(PITCH_WIDTH * scale))
    ox = (width - pw) // 2
    oy = header_h + (height - header_h - footer_h - ph) // 2

    def m2px(xm: float, ym: float) -> tuple[int, int]:
        return (int(round(ox + xm * scale)), int(round(oy + ym * scale)))

    # Pre-render static pitch backdrop once (blazing fast!)
    base = np.full((height, width, 3), (24, 17, 11), dtype=np.uint8)  # Deep navy BGR
    # Pitch turf mowed stripes
    n_stripes = 18
    sw = PITCH_LENGTH / n_stripes
    for i in range(n_stripes):
        x0, _ = m2px(i * sw, 0)
        x1, _ = m2px((i + 1) * sw, 0)
        col = (44, 108, 46) if i % 2 == 0 else (38, 95, 40)
        cv2.rectangle(base, (x0, oy), (x1, oy + ph), col, -1)

    # Crisp white FIFA pitch markings
    lc = (228, 240, 230)
    cv2.rectangle(base, m2px(0, 0), m2px(PITCH_LENGTH, PITCH_WIDTH), lc, 2, cv2.LINE_AA)
    cv2.line(base, m2px(PITCH_LENGTH / 2, 0), m2px(PITCH_LENGTH / 2, PITCH_WIDTH), lc, 2, cv2.LINE_AA)
    cv2.circle(base, m2px(PITCH_LENGTH / 2, PITCH_WIDTH / 2), int(round(CENTER_CIRCLE_RADIUS * scale)), lc, 2, cv2.LINE_AA)
    cv2.circle(base, m2px(PITCH_LENGTH / 2, PITCH_WIDTH / 2), 4, lc, -1, cv2.LINE_AA)

    cy = PITCH_WIDTH / 2.0
    pa_y1, pa_y2 = cy - PENALTY_AREA_WIDTH / 2.0, cy + PENALTY_AREA_WIDTH / 2.0
    ga_y1, ga_y2 = cy - GOAL_AREA_WIDTH / 2.0, cy + GOAL_AREA_WIDTH / 2.0
    cv2.rectangle(base, m2px(0, pa_y1), m2px(PENALTY_AREA_LENGTH, pa_y2), lc, 2, cv2.LINE_AA)
    cv2.rectangle(base, m2px(PITCH_LENGTH - PENALTY_AREA_LENGTH, pa_y1), m2px(PITCH_LENGTH, pa_y2), lc, 2, cv2.LINE_AA)
    cv2.rectangle(base, m2px(0, ga_y1), m2px(GOAL_AREA_LENGTH, ga_y2), lc, 2, cv2.LINE_AA)
    cv2.rectangle(base, m2px(PITCH_LENGTH - GOAL_AREA_LENGTH, ga_y1), m2px(PITCH_LENGTH, ga_y2), lc, 2, cv2.LINE_AA)
    # Goals
    cv2.rectangle(base, m2px(-2.2, cy - 3.66), m2px(0, cy + 3.66), (200, 215, 210), 2, cv2.LINE_AA)
    cv2.rectangle(base, m2px(PITCH_LENGTH, cy - 3.66), m2px(PITCH_LENGTH + 2.2, cy + 3.66), (200, 215, 210), 2, cv2.LINE_AA)
    # Penalty spots & arcs
    cv2.circle(base, m2px(PENALTY_SPOT_DIST, cy), 3, lc, -1, cv2.LINE_AA)
    cv2.circle(base, m2px(PITCH_LENGTH - PENALTY_SPOT_DIST, cy), 3, lc, -1, cv2.LINE_AA)
    max_deg = math.degrees(math.acos((PENALTY_AREA_LENGTH - PENALTY_SPOT_DIST) / CENTER_CIRCLE_RADIUS))
    r_arc = int(round(CENTER_CIRCLE_RADIUS * scale))
    cv2.ellipse(base, m2px(PENALTY_SPOT_DIST, cy), (r_arc, r_arc), 0, -max_deg, max_deg, lc, 2, cv2.LINE_AA)
    cv2.ellipse(base, m2px(PITCH_LENGTH - PENALTY_SPOT_DIST, cy), (r_arc, r_arc), 0, 180 - max_deg, 180 + max_deg, lc, 2, cv2.LINE_AA)

    # Pre-convert entity trajectories to numpy arrays for fast linear interpolation to 25 fps
    ex_arr = np.asarray(frames["ex"], dtype=np.float32)  # (E, N)
    ey_arr = np.asarray(frames["ey"], dtype=np.float32)
    bx_arr = np.asarray(frames["bx"], dtype=np.float32)
    by_arr = np.asarray(frames["by"], dtype=np.float32)
    bz_arr = np.asarray(frames["bz"], dtype=np.float32)
    owner_arr = np.asarray(frames["owner"], dtype=np.int32)

    E = len(entities)
    ent_colors = [_hex_to_bgr(e["jersey_hex"]) for e in entities]
    ent_teams = [e["team_key"] for e in entities]
    ent_nums = [str(e["num"]) if e["num"] > 0 else "R" for e in entities]
    ent_shorts = [e["short"] for e in entities]

    # Coarse grid for super-fast live Voronoi team pitch-control shading (70x46 -> upscaled smoothly!)
    vg_w, vg_h = 70, 46
    gx = np.linspace(0, PITCH_LENGTH, vg_w, dtype=np.float32)[None, :]  # (1, W)
    gy = np.linspace(0, PITCH_WIDTH, vg_h, dtype=np.float32)[:, None]  # (H, 1)
    left_idxs = [i for i, e in enumerate(entities) if e["team_key"] == "team_left"]
    right_idxs = [i for i, e in enumerate(entities) if e["team_key"] == "team_right"]

    # Pipe raw BGR frames directly to ffmpeg H.264 encoder for crisp, small, universal MP4 output!
    out_p = Path(output_mp4_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ff_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", str(out_fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_p),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    ball_trail: list[tuple[int, int]] = []
    ev_ptr = 0
    active_banner = ""
    banner_until = -1.0

    tl_name = meta["team_left"]["short"]
    tr_name = meta["team_right"]["short"]
    tl_poss = teams["team_left"]["possession_pct"]
    tr_poss = teams["team_right"]["possession_pct"]

    for fo in range(n_out):
        t_sec = fo / out_fps
        f_float = t_sec / dt_src
        i0 = min(n_src - 1, int(math.floor(f_float)))
        i1 = min(n_src - 1, i0 + 1)
        u = f_float - i0

        px = ex_arr[:, i0] * (1.0 - u) + ex_arr[:, i1] * u
        py = ey_arr[:, i0] * (1.0 - u) + ey_arr[:, i1] * u
        b_x = float(bx_arr[i0] * (1.0 - u) + bx_arr[i1] * u)
        b_y = float(by_arr[i0] * (1.0 - u) + by_arr[i1] * u)
        b_z = float(bz_arr[i0] * (1.0 - u) + bz_arr[i1] * u)
        own = int(owner_arr[i0])

        # Velocity vector for subtle facing arrow
        i_prev = max(0, i0 - 1)
        vx = (ex_arr[:, i1] - ex_arr[:, i_prev]) / max(dt_src * max(1, i1 - i_prev), 1e-3)
        vy = (ey_arr[:, i1] - ey_arr[:, i_prev]) / max(dt_src * max(1, i1 - i_prev), 1e-3)

        frame = base.copy()

        # Subtle Voronoi team pitch-control tint inside pitch
        dl = np.min((gx[None, :, :] - px[left_idxs, None, None]) ** 2 + (gy[None, :, :] - py[left_idxs, None, None]) ** 2, axis=0)
        dr = np.min((gx[None, :, :] - px[right_idxs, None, None]) ** 2 + (gy[None, :, :] - py[right_idxs, None, None]) ** 2, axis=0)
        ctrl = np.clip((dr - dl) / (dr + dl + 12.0), -1.0, 1.0)  # +1 = left team, -1 = right team
        ctrl_up = cv2.resize(ctrl, (pw, ph), interpolation=cv2.INTER_LINEAR)
        roi = frame[oy : oy + ph, ox : ox + pw].astype(np.float32)
        pos_m = np.maximum(0.0, ctrl_up)[:, :, None]
        neg_m = np.maximum(0.0, -ctrl_up)[:, :, None]
        # Soft blue-white tint for Real Madrid control, soft crimson tint for Liverpool control
        roi = roi * (1.0 - 0.14 * pos_m - 0.16 * neg_m) + pos_m * 0.14 * np.array([255, 210, 170]) + neg_m * 0.16 * np.array([50, 45, 225])
        frame[oy : oy + ph, ox : ox + pw] = np.clip(roi, 0, 255).astype(np.uint8)

        # Draw ball motion trail
        bpx, bpy = m2px(b_x, b_y)
        ball_trail.append((bpx, bpy))
        if len(ball_trail) > 32:
            ball_trail.pop(0)
        for ti in range(1, len(ball_trail)):
            alpha_t = ti / len(ball_trail)
            col_t = (int(60 + 195 * alpha_t), int(210 + 45 * alpha_t), 255)
            cv2.line(frame, ball_trail[ti - 1], ball_trail[ti], col_t, max(1, int(3 * alpha_t)), cv2.LINE_AA)

        # Draw all 22 players + referee
        for ei in range(E):
            cx, cy_p = m2px(float(px[ei]), float(py[ei]))
            col = ent_colors[ei]
            rad = 11 if ent_teams[ei] != "referee" else 9

            # Velocity arrow if moving
            spd = math.hypot(float(vx[ei]), float(vy[ei]))
            if spd > 1.2:
                ang = math.atan2(float(vy[ei]), float(vx[ei]))
                ax_e = int(round(cx + (rad + min(14.0, spd * 1.9)) * math.cos(ang)))
                ay_e = int(round(cy_p + (rad + min(14.0, spd * 1.9)) * math.sin(ang)))
                cv2.line(frame, (cx, cy_p), (ax_e, ay_e), (180, 240, 255) if ent_teams[ei] == "team_left" else (110, 170, 255), 2, cv2.LINE_AA)

            # Possession halo
            if ei == own:
                cv2.circle(frame, (cx, cy_p), rad + 5, (0, 230, 255), 2, cv2.LINE_AA)

            # Player circle + border + jersey number
            cv2.circle(frame, (cx, cy_p), rad, col, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy_p), rad, (20, 24, 30), 2, cv2.LINE_AA)
            lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
            tcol = (15, 20, 30) if lum > 145 else (248, 250, 252)
            num_s = ent_nums[ei]
            (tw, th), _ = cv2.getTextSize(num_s, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.putText(frame, num_s, (cx - tw // 2, cy_p + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, tcol, 1, cv2.LINE_AA)

            # Compact name tag below circle
            if ent_teams[ei] != "referee":
                nm = ent_shorts[ei]
                (nw, nh), _ = cv2.getTextSize(nm, cv2.FONT_HERSHEY_SIMPLEX, 0.33, 1)
                cv2.putText(frame, nm, (cx - nw // 2 + 1, cy_p + rad + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (12, 16, 22), 2, cv2.LINE_AA)
                cv2.putText(frame, nm, (cx - nw // 2, cy_p + rad + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (235, 242, 248), 1, cv2.LINE_AA)

        # Draw 3D-altitude-aware football (ground shadow + elevated ball circle)
        shadow_off = int(round(b_z * 2.2))
        cv2.circle(frame, (bpx + shadow_off // 2, bpy + shadow_off // 2 + 2), 5, (20, 45, 22), -1, cv2.LINE_AA)
        b_rad = int(round(5.5 + min(4.5, b_z * 0.35)))
        cv2.circle(frame, (bpx, bpy - shadow_off), b_rad, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (bpx, bpy - shadow_off), b_rad, (20, 180, 255), 2, cv2.LINE_AA)

        # Header HUD scoreboard
        cv2.rectangle(frame, (0, 0), (width, header_h), (28, 18, 12), -1)
        cv2.line(frame, (0, header_h - 1), (width, header_h - 1), (90, 65, 45), 1)
        match_sec = max(0.0, (meta["video_start_sec"] + t_sec) - meta["kickoff_video_sec"])
        mm, ss = divmod(int(match_sec), 60)
        clock_str = f"{mm:02d}:{ss:02d}"
        cv2.putText(frame, "UEFA CHAMPIONS LEAGUE FINAL 2022  |  2D TACTICAL TRACKER (ZERO-API LOCAL CV)", (24, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 200, 170), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{tl_name} (White, L->R)   |   CLOCK {clock_str}   |   {tr_name} (Red, R->L)", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (248, 250, 252), 2, cv2.LINE_AA)

        # Right-side live metrics
        ctrl_left_pct = float((ctrl > 0).mean() * 100.0)
        b_spd_kmh = math.hypot(float(bx_arr[i1] - bx_arr[i_prev]), float(by_arr[i1] - by_arr[i_prev])) / max(dt_src * max(1, i1 - i_prev), 1e-3) * 3.6
        info_r = f"Pitch Control: {tl_name} {ctrl_left_pct:4.1f}% - {100-ctrl_left_pct:4.1f}% {tr_name}  |  Ball: {min(125, b_spd_kmh):4.1f} km/h  z={b_z:.1f}m"
        cv2.putText(frame, info_r, (width - 620, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (205, 225, 240), 1, cv2.LINE_AA)

        # Update active event ticker
        while ev_ptr < len(events) and events[ev_ptr]["time_sec"] <= t_sec:
            ev = events[ev_ptr]
            if ev["type"] in ("shot_saved", "shot", "box_entry", "key_pass"):
                active_banner = f"[{ev['clock']}] {ev['label']}"
                banner_until = t_sec + 3.8
            ev_ptr += 1

        # Footer bar
        cv2.rectangle(frame, (0, height - footer_h), (width, height), (28, 18, 12), -1)
        owner_txt = f"Possession: {entities[own]['team_short']} #{entities[own]['num']} {entities[own]['name']}" if own >= 0 else "Ball in play / contested"
        cv2.putText(frame, owner_txt, (24, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 230, 255), 1, cv2.LINE_AA)
        if t_sec <= banner_until and active_banner:
            cv2.putText(frame, f"EVENT: {active_banner}", (460, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (90, 235, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, f"Chunk 2 Poss: {tl_name} {tl_poss}% - {tr_poss}% {tr_name}  |  Voronoi Pitch Control Active", (460, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 195, 210), 1, cv2.LINE_AA)

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    proc.wait()
    return str(out_p)
