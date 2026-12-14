#!/usr/bin/env python3
"""Render a visual verification MP4 overlaying the reconstructed ball trajectory onto the original match video."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def render_ball_overlay_video(
    video_path: str,
    bundle_json_path: str,
    H_smooth_npy_path: str,
    output_mp4_path: str,
    max_sec: float = 90.0,
) -> str:
    bundle = json.loads(Path(bundle_json_path).read_text())
    H_arr = np.load(H_smooth_npy_path)
    bx = np.asarray(bundle["frames"]["bx"], dtype=np.float32)
    by = np.asarray(bundle["frames"]["by"], dtype=np.float32)
    bz = np.asarray(bundle["frames"]["bz"], dtype=np.float32)
    bconf = np.asarray(bundle["frames"]["bconf"], dtype=np.float32)
    dt = float(bundle["meta"]["dt"])
    n_s = len(bx)

    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(round(max_sec * fps))

    Path(output_mp4_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", f"{fps:.3f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        output_mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    trail_m: list[tuple[float, float]] = []
    fi_src = 0
    while fi_src < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        t = fi_src / fps
        f_float = min(n_s - 1.0, t / dt)
        i0 = int(f_float)
        i1 = min(n_s - 1, i0 + 1)
        u = f_float - i0

        xm = float(bx[i0] * (1 - u) + bx[i1] * u)
        ym = float(by[i0] * (1 - u) + by[i1] * u)
        zm = float(bz[i0] * (1 - u) + bz[i1] * u)
        cf = float(bconf[i0] * (1 - u) + bconf[i1] * u)

        trail_m.append((xm, ym))
        if len(trail_m) > 18:
            trail_m.pop(0)

        H = H_arr[i0]
        if abs(np.linalg.det(H)) > 1e-12:
            H_p2i = np.linalg.inv(H)
            pts = []
            for tx, ty in trail_m:
                p = H_p2i @ np.array([tx, ty, 1.0])
                if abs(p[2]) > 1e-6:
                    pts.append((int(round(p[0] / p[2])), int(round(p[1] / p[2]))))
            for k in range(1, len(pts)):
                a = k / len(pts)
                cv2.line(frame, pts[k - 1], pts[k], (0, int(180 + 75 * a), 255), max(1, int(3 * a)), cv2.LINE_AA)
            if pts:
                ux, vx = pts[-1]
                col = (0, 255, 255) if cf >= 0.45 else (0, 180, 255)
                cv2.circle(frame, (ux, vx), 10, col, 2, cv2.LINE_AA)
                cv2.circle(frame, (ux, vx), 2, (0, 0, 255), -1)

        cv2.rectangle(frame, (0, 0), (355, 24), (12, 16, 26), -1)
        cv2.putText(
            frame,
            f"BALL LOCK v4 | t={t:5.1f}s | ({xm:4.1f}m,{ym:4.1f}m) z={zm:.1f}m conf={cf:.2f}",
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        proc.stdin.write(frame.tobytes())
        fi_src += 1

    cap.release()
    proc.stdin.close()
    proc.wait()
    return output_mp4_path


if __name__ == "__main__":
    out = render_ball_overlay_video(
        "/Users/reus3111/Downloads/football/chunks/chunk_02.mp4",
        "/Users/reus3111/Downloads/football/reconstructions/chunk_02_ucl2022.json",
        "/tmp/c2_H_smooth.npy",
        "/Users/reus3111/Downloads/football/analysis_chunk02/chunk_02_ball_verification.mp4",
        max_sec=90.0,
    )
    print("Rendered:", out)
