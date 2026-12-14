#!/usr/bin/env python3
"""Split a match video into lossless keyframe-aligned chunks <= target MB each."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def get_keyframes(video_path: str) -> list[tuple[float, int]]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-skip_frame",
        "nokey",
        "-show_entries",
        "frame=pts_time,pkt_pos",
        "-of",
        "csv=p=0",
        video_path,
    ]
    out = subprocess.check_output(cmd, text=True)
    keyframes: list[tuple[float, int]] = []
    for line in out.strip().splitlines():
        parts = [p for p in line.split(",") if p.strip()]
        if len(parts) >= 2:
            try:
                pts = float(parts[0])
                pos = int(parts[1])
                keyframes.append((pts, pos))
            except ValueError:
                continue
    keyframes.sort(key=lambda x: x[0])
    return keyframes


def get_video_info(video_path: str) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        video_path,
    ]
    return json.loads(subprocess.check_output(cmd, text=True))["format"]


def compute_split_times(
    keyframes: list[tuple[float, int]],
    total_size: int,
    max_mb: float = 18.0,
    headroom_mb: float = 0.65,
) -> list[float]:
    """Return list of split timestamps (seconds) so every chunk stays <= max_mb."""
    target_bytes = int((max_mb - headroom_mb) * 1_000_000)
    split_times: list[float] = []
    last_pos = keyframes[0][1]

    for i in range(1, len(keyframes)):
        pts, pos = keyframes[i]
        # Check if reaching this keyframe exceeds target_bytes from last split
        if pos - last_pos >= target_bytes:
            # Cut at previous keyframe if current one would exceed safety limit
            prev_pts, prev_pos = keyframes[i - 1]
            if prev_pos > last_pos and (pos - last_pos) > int((max_mb - 0.35) * 1_000_000):
                split_times.append(prev_pts)
                last_pos = prev_pos
            else:
                split_times.append(pts)
                last_pos = pos

    return split_times


def split_video(video_path: str, output_dir: str, max_mb: float = 18.0) -> list[dict]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clean previous chunks if re-running
    for old in out_dir.glob("chunk_*.mp4"):
        old.unlink()

    info = get_video_info(video_path)
    total_size = int(info["size"])
    total_duration = float(info["duration"])
    keyframes = get_keyframes(video_path)
    split_times = compute_split_times(keyframes, total_size, max_mb=max_mb)

    seg_times_arg = ",".join(f"{t:.6f}" for t in split_times)
    out_pattern = str(out_dir / "chunk_%02d.mp4")

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "warning",
        "-i",
        video_path,
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c",
        "copy",
        "-f",
        "segment",
        "-segment_times",
        seg_times_arg,
        "-segment_start_number",
        "1",
        "-reset_timestamps",
        "1",
        "-segment_format_options",
        "movflags=+faststart",
        out_pattern,
    ]
    subprocess.run(cmd, check=True)

    chunks = sorted(out_dir.glob("chunk_*.mp4"))
    manifest = []
    running_start = 0.0
    max_bytes = int(max_mb * 1_000_000)

    for idx, chunk in enumerate(chunks, start=1):
        c_info = get_video_info(str(chunk))
        c_size = int(c_info["size"])
        c_dur = float(c_info["duration"])
        entry = {
            "index": idx,
            "file": chunk.name,
            "path": str(chunk.resolve()),
            "size_bytes": c_size,
            "size_mb": round(c_size / 1_000_000, 3),
            "size_mib": round(c_size / (1024 * 1024), 3),
            "start_sec": round(running_start, 3),
            "end_sec": round(running_start + c_dur, 3),
            "duration_sec": round(c_dur, 3),
            "within_limit": c_size <= max_bytes,
        }
        running_start += c_dur
        manifest.append(entry)

    manifest_path = out_dir / "chunks_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "source_video": str(Path(video_path).resolve()),
                "source_size_bytes": total_size,
                "source_duration_sec": total_duration,
                "max_mb": max_mb,
                "num_chunks": len(manifest),
                "chunks": manifest,
            },
            f,
            indent=2,
        )

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Split video into <= N MB lossless chunks.")
    parser.add_argument(
        "video",
        nargs="?",
        default="/Users/reus3111/Downloads/football/videoplayback (1).mp4",
        help="Input video path",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="/Users/reus3111/Downloads/football/chunks",
        help="Output directory for chunks",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=18.0,
        help="Maximum size per chunk in decimal MB (default: 18.0)",
    )
    args = parser.parse_args()
    manifest = split_video(args.video, args.output_dir, max_mb=args.max_mb)
    print(f"Created {len(manifest)} chunks in {args.output_dir}:")
    for c in manifest:
        status = "OK" if c["within_limit"] else "EXCEEDS LIMIT"
        m1, s1 = divmod(int(c["start_sec"]), 60)
        m2, s2 = divmod(int(c["end_sec"]), 60)
        print(
            f"  chunk_{c['index']:02d}.mp4 | {c['size_mb']:6.2f} MB ({c['size_mib']:5.2f} MiB) | "
            f"{m1:02d}:{s1:02d} -> {m2:02d}:{s2:02d} ({c['duration_sec']:.1f}s) | {status}"
        )


if __name__ == "__main__":
    main()
