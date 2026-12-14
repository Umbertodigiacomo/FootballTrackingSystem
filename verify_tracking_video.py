"""Visual verification overlay: projects reconstructed 22 players + referee + 3D ball directly onto source match footage.

Generates:
  1. Playable MP4 verification video showing every tracked player's persistent number/name/team ring + ball reticle
  2. High-resolution 12-frame verification contact sheet (JPG) for rapid visual quality inspection
  3. Quantitative player-tracking stability report (max jump, teleport count, observed coverage, team balance)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from match3d.pitch_calibration import (
    PitchHomographyTracker,
    build_reference_pitch_model,
    smooth_homography_sequence,
)
from match3d.pitch_model import PITCH_LENGTH, PITCH_WIDTH, resize_frame_to_work, work_dimensions


def _hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    if len(h) != 6:
        return (220, 220, 220)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def render_tracking_verification(
    bundle_path: str,
    output_video_path: str,
    output_grid_path: str,
    max_width: int = 1280,
) -> dict:
    bundle = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
    meta = bundle["meta"]
    entities = bundle["entities"]
    frames = bundle["frames"]

    vpath = meta["video_path"]
    n_frames = int(meta["n_frames"])
    src_fps = float(meta["src_fps"])
    eff_fps = float(meta["eff_fps"])
    dt = float(meta["dt"])
    stride = max(1, int(round(src_fps / max(0.5, eff_fps))))

    ex = np.asarray(frames["ex"], dtype=np.float32)
    ey = np.asarray(frames["ey"], dtype=np.float32)
    eobs = np.asarray(frames["eobs"], dtype=np.int8)
    bx = np.asarray(frames["bx"], dtype=np.float32)
    by = np.asarray(frames["by"], dtype=np.float32)
    bz = np.asarray(frames["bz"], dtype=np.float32)
    bconf = np.asarray(frames["bconf"], dtype=np.float32)

    # Quantitative stability diagnostics on player trajectories
    max_obs_step = 0.0
    n_teleports_obs = 0
    n_teleports_all = 0
    for ei in range(len(entities)):
        dx = np.diff(ex[ei])
        dy = np.diff(ey[ei])
        spd = np.hypot(dx, dy) / max(dt, 1e-4)
        both_obs = (eobs[ei, :-1] > 0) & (eobs[ei, 1:] > 0)
        if both_obs.any():
            m_s = float(spd[both_obs].max())
            max_obs_step = max(max_obs_step, m_s)
            n_teleports_obs += int((spd[both_obs] > 14.0).sum())
        n_teleports_all += int((spd > 16.0).sum())

    mean_obs_per_frame = float(eobs.sum(axis=0).mean())
    tl_idx = [i for i, e in enumerate(entities) if e["team_key"] == "team_left"]
    tr_idx = [i for i, e in enumerate(entities) if e["team_key"] == "team_right"]
    mean_obs_left = float(eobs[tl_idx].sum(axis=0).mean()) if tl_idx else 0.0
    mean_obs_right = float(eobs[tr_idx].sum(axis=0).mean()) if tr_idx else 0.0

    # Rebuild smooth homography sequence to project reconstructed (x, y) cleanly back into video pixels
    cap = cv2.VideoCapture(vpath)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    work_w, work_h = work_dimensions(src_w, src_h)
    out_w = min(src_w, max_width)
    out_h = int(round(src_h * (out_w / float(src_w)))) // 2 * 2
    sx_w2o = out_w / float(work_w)
    sy_w2o = out_h / float(work_h)

    ref = build_reference_pitch_model(vpath)
    h_tracker = PitchHomographyTracker(ref, ecc_every=10)

    H_raw: list[np.ndarray | None] = []
    sampled_src_idx: list[int] = []
    src_i = 0
    while len(sampled_src_idx) < n_frames:
        if not cap.grab():
            break
        if src_i % stride == 0:
            ok, frm = cap.retrieve()
            if not ok or frm is None:
                break
            fw = resize_frame_to_work(frm)
            H, _, _, _ = h_tracker.update(fw)
            H_raw.append(H)
            sampled_src_idx.append(src_i)
        src_i += 1
    cap.release()
    H_smooth = smooth_homography_sequence(H_raw, (work_h, work_w), window=9)

    Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, max(5.0, eff_fps * 2.0), (out_w, out_h))

    grid_slots = set(np.linspace(max(5, int(n_frames * 0.04)), max(6, int(n_frames * 0.96)), 12, dtype=int).tolist())
    grid_frames: list[np.ndarray] = []

    cam_pos = np.asarray(meta.get("camera_pos_3d", [52.5, 115.0, 26.0]), dtype=np.float64)

    cap = cv2.VideoCapture(vpath)
    src_i = 0
    fi = 0
    while fi < min(n_frames, len(H_smooth)):
        if not cap.grab():
            break
        if src_i == sampled_src_idx[fi]:
            ok, frm = cap.retrieve()
            if not ok or frm is None:
                break
            vis = cv2.resize(frm, (out_w, out_h), interpolation=cv2.INTER_AREA) if (out_w != src_w) else frm.copy()
            H = H_smooth[fi]
            if H is not None:
                try:
                    H_p2i = np.linalg.inv(H)
                except np.linalg.LinAlgError:
                    H_p2i = None

                if H_p2i is not None:
                    def proj_pt(xm: float, ym: float) -> tuple[int, int] | None:
                        p = H_p2i @ np.array([xm, ym, 1.0], dtype=np.float64)
                        if p[2] <= 1e-4:
                            return None
                        u = (p[0] / p[2]) * sx_w2o
                        v = (p[1] / p[2]) * sy_w2o
                        if -40 <= u < out_w + 40 and -40 <= v < out_h + 40:
                            return (int(round(u)), int(round(v)))
                        return None

                    # Draw every OBSERVED tracked entity (players, GKs, referee)
                    for ei, ent in enumerate(entities):
                        if eobs[ei, fi] == 0:
                            continue
                        pt = proj_pt(float(ex[ei, fi]), float(ey[ei, fi]))
                        if pt is None:
                            continue
                        col = _hex_to_bgr(ent["jersey_hex"])
                        # Draw crisp foot ring + short 1.2s trail
                        t0 = max(0, fi - int(round(1.2 / dt)))
                        trail_pts = []
                        for tf in range(t0, fi + 1):
                            if eobs[ei, tf] > 0:
                                tp = proj_pt(float(ex[ei, tf]), float(ey[ei, tf]))
                                if tp is not None:
                                    trail_pts.append(tp)
                        if len(trail_pts) >= 2:
                            cv2.polylines(vis, [np.array(trail_pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

                        # Ground foot ellipse
                        rx = max(7, int(round(out_w * 0.0085)))
                        ry = max(3, int(round(rx * 0.44)))
                        cv2.ellipse(vis, pt, (rx, ry), 0, 0, 360, (15, 15, 15), 3, cv2.LINE_AA)
                        cv2.ellipse(vis, pt, (rx, ry), 0, 0, 360, col, 2, cv2.LINE_AA)

                        # Compact pill label below/above foot
                        lbl = "REF" if ent["team_key"] == "referee" else f"#{ent['num']} {ent['short'][:8]}"
                        font_sc = 0.38 if out_w >= 1000 else 0.30
                        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 1)
                        lx = max(2, min(out_w - tw - 6, pt[0] - tw // 2))
                        ly = min(out_h - 4, pt[1] + ry + th + 5)
                        cv2.rectangle(vis, (lx - 2, ly - th - 2), (lx + tw + 2, ly + 2), (18, 22, 32), -1)
                        cv2.rectangle(vis, (lx - 2, ly - th - 2), (lx + tw + 2, ly + 2), col, 1)
                        cv2.putText(vis, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font_sc, (248, 250, 252), 1, cv2.LINE_AA)

                    # Draw 3D-parallax-compensated ball projection + trail
                    b_trail = []
                    for tf in range(max(0, fi - 8), fi + 1):
                        # Account for vertical parallax when ball is airborne
                        z_b = max(0.0, float(bz[tf]) - 0.11)
                        dy_p = z_b * max(15.0, float(cam_pos[1]) - float(by[tf])) / max(15.0, float(cam_pos[2]) + z_b)
                        bp = proj_pt(float(bx[tf]), float(by[tf]) - dy_p)
                        if bp is not None:
                            b_trail.append(bp)
                    if len(b_trail) >= 2:
                        cv2.polylines(vis, [np.array(b_trail, dtype=np.int32)], False, (0, 220, 255), 2, cv2.LINE_AA)
                    if b_trail:
                        bpt = b_trail[-1]
                        r_ball = max(8, int(round(out_w * 0.008)))
                        cv2.circle(vis, bpt, r_ball, (0, 255, 255), 2, cv2.LINE_AA)
                        cv2.circle(vis, bpt, 3, (0, 90, 255), -1, cv2.LINE_AA)

            # Top banner HUD
            t_vid = float(meta.get("video_start_sec", 0.0)) + fi * dt
            t_match = max(0.0, t_vid - float(meta.get("kickoff_video_sec", 0.0)))
            mm, ss = divmod(int(round(t_match)), 60)
            n_obs_now = int(eobs[:, fi].sum())
            hud_txt = f"{meta['team_left']['short']} vs {meta['team_right']['short']} | {mm:02d}:{ss:02d} | Tracked: {n_obs_now} players | Ball z={bz[fi]:.1f}m (conf={bconf[fi]:.2f})"
            cv2.rectangle(vis, (out_w - 560, 8), (out_w - 10, 36), (12, 16, 26), -1)
            cv2.putText(vis, hud_txt, (out_w - 550, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 248, 255), 1, cv2.LINE_AA)

            # Write twice at 2x eff_fps for smooth viewing
            writer.write(vis)
            writer.write(vis)

            if fi in grid_slots and len(grid_frames) < 12:
                grid_frames.append(cv2.resize(vis, (640, 360), interpolation=cv2.INTER_AREA))

            fi += 1
        src_i += 1
    cap.release()
    writer.release()

    # Build 4x3 contact sheet
    if grid_frames:
        while len(grid_frames) < 12:
            grid_frames.append(grid_frames[-1].copy())
        rows = [np.hstack(grid_frames[r * 4 : (r + 1) * 4]) for r in range(3)]
        grid = np.vstack(rows)
        Path(output_grid_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_grid_path, grid, [cv2.IMWRITE_JPEG_QUALITY, 90])

    report = {
        "n_frames": n_frames,
        "mean_observed_entities_per_frame": round(mean_obs_per_frame, 2),
        "mean_observed_left": round(mean_obs_left, 2),
        "mean_observed_right": round(mean_obs_right, 2),
        "max_observed_step_speed_ms": round(max_obs_step, 2),
        "observed_teleports_gt_14ms": n_teleports_obs,
        "all_teleports_gt_16ms": n_teleports_all,
        "video": output_video_path,
        "grid": output_grid_path,
    }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle")
    p.add_argument("--video", required=True)
    p.add_argument("--grid", required=True)
    p.add_argument("--max-width", type=int, default=1280)
    args = p.parse_args()
    rep = render_tracking_verification(args.bundle, args.video, args.grid, max_width=args.max_width)
    print(json.dumps(rep, indent=2))
