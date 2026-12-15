"""OmniPitch Unified End-to-End Inference Engine (100% Local, Zero API).

Runs ONE SINGLE neural network (`match3d/models/omnipitch_yolo11s_pose.pt`) per video frame to
simultaneously predict:
  - All players on the pitch (bounding boxes + exact ground foot anchor)
  - 17 COCO body keypoints per player (even tiny 28-55 px distant players!)
  - Visual body orientation (`img_yaw_deg`), torso lean, athletic posture (`SPRINT_LEAN`,
    `DEFENSIVE_STANCE`, `UPRIGHT_SCAN`, `DUEL_KICK`), and blind-side direction
  - The football position (Class 1) with optional lightweight video temporal smoothing

Zero external APIs, zero multi-model cascade required at inference time!
"""

from __future__ import annotations

import math
import subprocess
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from .ball_tracker_50hz import _clear_accel_cache, _pick_device

_MODELS_DIR = Path(__file__).parent / "models"
DEFAULT_OMNIPITCH_MODEL = (
    _MODELS_DIR / "omnipitch_yolo11_pose.pt"
    if (_MODELS_DIR / "omnipitch_yolo11_pose.pt").exists()
    else _MODELS_DIR / "omnipitch_yolo11s_pose.pt"
)

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]

POSTURE_COLORS_BGR = {
    "UPRIGHT_SCAN": (255, 220, 60),      # cyan-gold
    "DEFENSIVE_STANCE": (50, 185, 255),  # amber-orange
    "SPRINT_LEAN": (85, 255, 130),       # neon green
    "DUEL_KICK": (235, 90, 255),         # magenta
    "UNKNOWN": (200, 200, 200),
}


def make_omnipitch_tiles(W: int, H: int) -> list[tuple[int, int, int, int]]:
    """Build resolution-adaptive overlapping pitch tiles for single-model OmniPitch inference."""
    if W >= 1200:
        # 4 far-side perspective-zoomed tiles + 3 near-side overlapping tiles (7 tiles total -> 2 micro-batches!)
        y_top0, y_top1 = int(0.14 * H), int(0.57 * H)
        y_bot0, y_bot1 = int(0.45 * H), int(0.98 * H)
        xs_top = [
            (0, int(0.30 * W)),
            (int(0.23 * W), int(0.54 * W)),
            (int(0.46 * W), int(0.77 * W)),
            (int(0.70 * W), W),
        ]
        xs_bot = [
            (0, int(0.40 * W)),
            (int(0.30 * W), int(0.70 * W)),
            (int(0.60 * W), W),
        ]
        return [(x0, y_top0, x1, y_top1) for x0, x1 in xs_top] + [
            (x0, y_bot0, x1, y_bot1) for x0, x1 in xs_bot
        ]
    # Compact 3-tile coverage for 360p/480p/720p broadcast videos (1 single micro-batch!)
    return [
        (0, int(0.10 * H), int(0.62 * W), int(0.98 * H)),
        (int(0.38 * W), int(0.10 * H), W, int(0.98 * H)),
        (0, 0, W, H),
    ]


def infer_visual_posture_from_kpts(kpts_xyc: Optional[np.ndarray]) -> Optional[dict[str, Any]]:
    """Extract facing angle (`img_yaw_deg`), torso lean, stride ratio & posture from 17 COCO keypoints."""
    if kpts_xyc is None or kpts_xyc.shape[0] < 17:
        return None
    conf = kpts_xyc[:, 2]
    if float(np.mean(conf[[5, 6, 11, 12]])) < 0.22:
        return None

    sh_mid = 0.5 * (kpts_xyc[5, :2] + kpts_xyc[6, :2])
    hip_mid = 0.5 * (kpts_xyc[11, :2] + kpts_xyc[12, :2])
    torso_vec = sh_mid - hip_mid
    torso_len = float(np.hypot(torso_vec[0], torso_vec[1]))
    if torso_len < 2.2:
        return None

    lean_deg = float(math.degrees(math.atan2(abs(torso_vec[0]), max(1e-3, -torso_vec[1]))))
    nose_dx = float(kpts_xyc[0, 0] - sh_mid[0]) if conf[0] >= 0.25 else 0.0
    dx_sh = float(kpts_xyc[5, 0] - kpts_xyc[6, 0])
    dy_facing = float(np.clip(dx_sh / max(3.0, torso_len * 0.55), -1.0, 1.0))
    dx_facing = float(np.clip((nose_dx * 1.4 + torso_vec[0] * 0.5) / max(3.0, torso_len * 0.55), -1.0, 1.0))
    img_yaw_deg = float(math.degrees(math.atan2(dy_facing, dx_facing)))

    stride_ratio = 0.0
    knee_bend_ratio = 1.4
    if conf[15] >= 0.22 and conf[16] >= 0.22:
        ank_sep = float(np.hypot(kpts_xyc[15, 0] - kpts_xyc[16, 0], kpts_xyc[15, 1] - kpts_xyc[16, 1]))
        stride_ratio = ank_sep / max(3.0, torso_len)
        ank_mid = 0.5 * (kpts_xyc[15, :2] + kpts_xyc[16, :2])
        leg_len = float(np.hypot(ank_mid[0] - hip_mid[0], ank_mid[1] - hip_mid[1]))
        knee_bend_ratio = leg_len / max(3.0, torso_len)

    if stride_ratio >= 0.85 and lean_deg >= 14.0:
        posture = "SPRINT_LEAN"
    elif stride_ratio >= 0.95 and abs(float(kpts_xyc[15, 1] - kpts_xyc[16, 1])) > 0.25 * torso_len:
        posture = "DUEL_KICK"
    elif 0.50 <= knee_bend_ratio <= 1.24 and stride_ratio >= 0.40:
        posture = "DEFENSIVE_STANCE"
    else:
        posture = "UPRIGHT_SCAN"

    return {
        "img_yaw_deg": round(img_yaw_deg, 1),
        "torso_lean_deg": round(lean_deg, 1),
        "stride_ratio": round(stride_ratio, 2),
        "posture": posture,
        "kpt_conf": round(float(np.mean(conf[[5, 6, 11, 12]])), 2),
    }


def _is_on_pitch_local(bgr: np.ndarray, cx: float, cy: float) -> bool:
    H, W = bgr.shape[:2]
    if cy < 0.08 * H or cy > 0.97 * H:
        return False
    r = max(10, int(round(22 * (W / 1920.0))))
    x0, x1 = max(0, int(cx) - r), min(W, int(cx) + r)
    y0, y1 = max(0, int(cy) - r), min(H, int(cy) + r)
    patch = bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    g = (h >= 24) & (h <= 92) & (s >= 30) & (v >= 35) & (v <= 230)
    return float(np.mean(g)) >= 0.22


class OmniPitchEngine:
    """Single-Model End-to-End Inference Engine (Players + 17-kpt Posture + Ball)."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_OMNIPITCH_MODEL,
        device: Optional[str] = None,
        imgsz: Optional[int] = None,
        batch_size: int = 4,
    ) -> None:
        wp = Path(weights_path).expanduser().resolve()
        if not wp.exists():
            # Fallback between Colab full-size `omnipitch_yolo11_pose.pt` and `omnipitch_yolo11s_pose.pt`
            for cand in (_MODELS_DIR / "omnipitch_yolo11_pose.pt", _MODELS_DIR / "omnipitch_yolo11s_pose.pt"):
                if cand.exists():
                    wp = cand.resolve()
                    break
        if not wp.exists():
            raise FileNotFoundError(
                f"Modello OmniPitch non trovato: {wp}. Esegui prima colab_training/Match3D_OmniPitch_End2End_Colab.ipynb "
                "su Google Colab da VS Code e copia omniptich_yolo11_pose.pt in match3d/models/!"
            )
        self.weights_path = wp
        self.device = device or _pick_device()
        self.batch_size = max(1, min(8, batch_size))
        self.model = YOLO(str(self.weights_path))
        # Auto-match the training resolution (640 / 800 / 960) stored inside the YOLO checkpoint!
        if imgsz is None:
            trained_sz = 640
            try:
                args_d = getattr(self.model.ckpt, "get", lambda *_: {})("train_args", {}) if isinstance(getattr(self.model, "ckpt", None), dict) else {}
                if isinstance(args_d, dict) and args_d.get("imgsz"):
                    trained_sz = int(args_d["imgsz"])
            except Exception:
                trained_sz = 640
            self.imgsz = max(640, min(960, trained_sz))
        else:
            self.imgsz = int(imgsz)
        self._last_ball: Optional[tuple[float, float, float]] = None  # (u, v, frame_idx)

    def reset_temporal(self) -> None:
        self._last_ball = None

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int = 0,
        player_conf: float = 0.28,
        ball_conf: float = 0.16,
        pitch_filter: bool = True,
    ) -> dict[str, Any]:
        """Run ONE unified end-to-end model over tiled frame -> players + skeletons + posture + ball."""
        H, W = frame_bgr.shape[:2]
        scale_x = W / 1920.0
        tiles = make_omnipitch_tiles(W, H)
        crops = [frame_bgr[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles]

        results = []
        min_conf = min(player_conf, ball_conf)
        for i in range(0, len(crops), self.batch_size):
            batch_c = crops[i : i + self.batch_size]
            results.extend(
                self.model.predict(
                    batch_c,
                    imgsz=self.imgsz,
                    conf=min_conf,
                    device=self.device,
                    verbose=False,
                )
            )

        raw_players: list[dict[str, Any]] = []
        raw_balls: list[tuple[float, float, float, float]] = []  # (u, v, conf, size)

        for (x0, y0, x1, y1), res in zip(tiles, results):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            kpts_all = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None

            for idx in range(len(boxes)):
                cls_id = int(clss[idx])
                cf = float(confs[idx])
                bx0, by0, bx1, by1 = boxes[idx]
                gx0, gy0 = x0 + float(bx0), y0 + float(by0)
                gx1, gy1 = x0 + float(bx1), y0 + float(by1)
                bw, bh = gx1 - gx0, gy1 - gy0
                cx, cy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)

                if cls_id == 0:  # Player + 17 keypoints
                    if cf < player_conf:
                        continue
                    if bh < max(10.0, 14.0 * scale_x) or bh > max(140.0, 170.0 * scale_x):
                        continue
                    if pitch_filter and not _is_on_pitch_local(frame_bgr, cx, gy1 - 0.1 * bh):
                        continue
                    kpts_global = None
                    if kpts_all is not None and idx < len(kpts_all):
                        kp = kpts_all[idx].copy()
                        kp[:, 0] += x0
                        kp[:, 1] += y0
                        kpts_global = kp
                    raw_players.append(
                        {
                            "box": [gx0, gy0, gx1, gy1],
                            "conf": cf,
                            "kpts": kpts_global,
                        }
                    )
                elif cls_id == 1:  # Football
                    if cf < ball_conf:
                        continue
                    bsz = max(bw, bh)
                    if bsz > max(32.0, 46.0 * scale_x):
                        continue
                    raw_balls.append((cx, cy, cf, bsz))

        # Deduplicate overlapping players across tiles (keep highest-conf box + skeleton)
        raw_players.sort(key=lambda p: -p["conf"])
        players: list[dict[str, Any]] = []
        min_pl_dist = max(10.0, 16.0 * scale_x)
        for p in raw_players:
            cx = 0.5 * (p["box"][0] + p["box"][2])
            cy = 0.5 * (p["box"][1] + p["box"][3])
            if all(
                math.hypot(cx - 0.5 * (k["box"][0] + k["box"][2]), cy - 0.5 * (k["box"][1] + k["box"][3])) > min_pl_dist
                for k in players
            ):
                pose_info = infer_visual_posture_from_kpts(p["kpts"])
                # Exact ground foot point from ankles if visible, else box bottom-center
                fu, fv = cx, p["box"][3]
                if p["kpts"] is not None:
                    la, ra = p["kpts"][15], p["kpts"][16]
                    if la[2] >= 0.28 and ra[2] >= 0.28:
                        fu, fv = float(0.5 * (la[0] + ra[0])), float(max(la[1], ra[1]))
                    elif la[2] >= 0.35:
                        fu, fv = float(la[0]), float(la[1])
                    elif ra[2] >= 0.35:
                        fu, fv = float(ra[0]), float(ra[1])
                p["foot"] = (fu, fv)
                p["pose"] = pose_info
                players.append(p)

        # Deduplicate ball candidates + lightweight kinematic consistency preference
        raw_balls.sort(key=lambda b: -b[2])
        balls_dedup: list[tuple[float, float, float, float]] = []
        for b in raw_balls:
            if all(math.hypot(b[0] - k[0], b[1] - k[1]) > max(10.0, 18.0 * scale_x) for k in balls_dedup):
                balls_dedup.append(b)

        best_ball: Optional[dict[str, Any]] = None
        if balls_dedup:
            best_sc = -1e9
            for (bu, bv, bcf, bsz) in balls_dedup:
                # Reject touchline ad-board / crowd spare balls unless screaming high confidence
                if (bv > 0.93 * H or bv < 0.12 * H) and bcf < 0.55:
                    continue
                sc = bcf
                if pitch_filter and _is_on_pitch_local(frame_bgr, bu, bv):
                    sc += 0.18
                if self._last_ball is not None:
                    lu, lv, lf = self._last_ball
                    df = max(1, frame_idx - int(lf))
                    if df <= 18:
                        dist = math.hypot(bu - lu, bv - lv)
                        max_jump = (42.0 + 36.0 * df) * max(0.45, scale_x)
                        if dist <= max_jump:
                            sc += 0.35 * max(0.0, 1.0 - dist / max_jump)
                        elif bcf < 0.45:
                            sc -= 0.25
                if sc > best_sc:
                    best_sc = sc
                    best_ball = {"u": bu, "v": bv, "conf": bcf, "size": bsz}

        if best_ball is not None and best_ball["conf"] >= ball_conf:
            self._last_ball = (best_ball["u"], best_ball["v"], float(frame_idx))

        return {
            "players": players,
            "ball": best_ball,
            "ball_candidates": len(balls_dedup),
        }


def draw_omnipitch_overlay(
    frame_bgr: np.ndarray,
    pred: dict[str, Any],
    ball_trail: Optional[deque[tuple[float, float]]] = None,
    banner_title: str = "OmniPitch-YOLO11s-Pose (1 Single End-to-End Model)",
    time_label: str = "",
) -> np.ndarray:
    """Render boxes, 17-keypoint skeletons, facing arrows, blind-side cones, and 5x zoomed ball inset."""
    vis = frame_bgr.copy()
    H, W = vis.shape[:2]
    scale = max(0.55, W / 1920.0)

    n_pl = len(pred["players"])
    n_sk = 0
    for pl in pred["players"]:
        x0, y0, x1, y1 = [int(round(v)) for v in pl["box"]]
        pose = pl["pose"]
        posture = pose["posture"] if pose else "UNKNOWN"
        col = POSTURE_COLORS_BGR.get(posture, (200, 200, 200))

        # Crisp thin player bounding box
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, max(1, int(round(1.3 * scale))))

        # 17-keypoint skeleton
        kpts = pl["kpts"]
        if kpts is not None and pose is not None:
            n_sk += 1
            for a, b in SKELETON_EDGES:
                if kpts[a, 2] >= 0.22 and kpts[b, 2] >= 0.22:
                    p1 = (int(round(kpts[a, 0])), int(round(kpts[a, 1])))
                    p2 = (int(round(kpts[b, 0])), int(round(kpts[b, 1])))
                    cv2.line(vis, p1, p2, col, max(1, int(round(1.6 * scale))), cv2.LINE_AA)
            for k in (0, 5, 6, 11, 12, 13, 14, 15, 16):
                if kpts[k, 2] >= 0.25:
                    cv2.circle(
                        vis,
                        (int(round(kpts[k, 0])), int(round(kpts[k, 1]))),
                        max(1, int(round(2.1 * scale))),
                        (255, 255, 255),
                        -1,
                        cv2.LINE_AA,
                    )
            # Ground-plane facing direction arrow from feet
            fu, fv = int(round(pl["foot"][0])), int(round(pl["foot"][1]))
            rad = math.radians(pose["img_yaw_deg"])
            arr_len = max(10, int(round(22 * scale)))
            ex = int(round(fu + arr_len * math.cos(rad)))
            ey = int(round(fv + arr_len * 0.55 * math.sin(rad)))
            cv2.arrowedLine(vis, (fu, fv), (ex, ey), (255, 255, 255), max(1, int(round(1.6 * scale))), cv2.LINE_AA, tipLength=0.35)

    # Ball trajectory trail
    if ball_trail and len(ball_trail) >= 2:
        pts = list(ball_trail)
        for i in range(1, len(pts)):
            a = int(60 + 195 * (i / len(pts)))
            cv2.line(
                vis,
                (int(pts[i - 1][0]), int(pts[i - 1][1])),
                (int(pts[i][0]), int(pts[i][1])),
                (0, a, 255),
                max(1, int(round(2.2 * scale))),
                cv2.LINE_AA,
            )

    # Ball crosshair + 5x Zoomed PiP inset
    ball = pred["ball"]
    ball_txt = "BALL: NOT VISIBLE"
    if ball is not None:
        bu, bv, bcf = ball["u"], ball["v"], ball["conf"]
        ball_txt = f"BALL: LOCKED ({bcf:.2f})"
        ib, jb = int(round(bu)), int(round(bv))
        r_ring = max(9, int(round(16 * scale)))
        cv2.circle(vis, (ib, jb), r_ring, (0, 235, 255), max(2, int(round(2.4 * scale))), cv2.LINE_AA)
        cv2.circle(vis, (ib, jb), max(2, int(round(3 * scale))), (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"BALL {bcf:.2f}",
            (ib + r_ring + 4, max(24, jb - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.42, 0.55 * scale),
            (0, 240, 255),
            max(1, int(round(1.6 * scale))),
            cv2.LINE_AA,
        )

        # 5x zoomed inset at top-right
        patch_r = max(14, int(round(24 * scale)))
        px0, px1 = max(0, ib - patch_r), min(W, ib + patch_r)
        py0, py1 = max(0, jb - patch_r), min(H, jb + patch_r)
        sub = frame_bgr[py0:py1, px0:px1]
        if sub.size > 0:
            inset_sz = max(76, int(round(168 * scale)))
            zoomed = cv2.resize(sub, (inset_sz, inset_sz), interpolation=cv2.INTER_CUBIC)
            cx_z = int(round((bu - px0) * inset_sz / max(1, px1 - px0)))
            cy_z = int(round((bv - py0) * inset_sz / max(1, py1 - py0)))
            cv2.circle(zoomed, (cx_z, cy_z), max(8, inset_sz // 10), (0, 235, 255), 2, cv2.LINE_AA)
            cv2.rectangle(zoomed, (0, 0), (inset_sz - 1, inset_sz - 1), (0, 235, 255), 2)
            cv2.putText(zoomed, "5x BALL ZOOM", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 240, 255), 1, cv2.LINE_AA)
            ox, oy = W - inset_sz - 12, max(44, int(round(48 * scale)))
            if oy + inset_sz < H and ox >= 0:
                vis[oy : oy + inset_sz, ox : ox + inset_sz] = zoomed

    # Top HUD bar
    hud_h = max(28, int(round(40 * scale)))
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (W, hud_h), (12, 18, 28), -1)
    cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)
    hud_txt = f"{banner_title}  |  {time_label}  |  Players: {n_pl}  |  17-kpt Skeletons: {n_sk}  |  {ball_txt}"
    cv2.putText(
        vis,
        hud_txt,
        (10, int(round(hud_h * 0.68))),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.36, 0.56 * scale),
        (240, 248, 255),
        max(1, int(round(1.4 * scale))),
        cv2.LINE_AA,
    )
    return vis


def run_omnipitch_benchmark(
    video_path: str | Path,
    start_sec: float = 5700.0,
    duration_sec: float = 12.0,
    target_fps: float = 25.0,
    weights_path: str | Path = DEFAULT_OMNIPITCH_MODEL,
    output_video: Optional[str | Path] = None,
    output_grid: Optional[str | Path] = None,
    banner_title: str = "OmniPitch-YOLO11s-Pose (1 Single End-to-End Model)",
    player_conf: float = 0.26,
    ball_conf: float = 0.16,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Run End-to-End OmniPitch on a video segment and render playable demo video + 6-frame QA grid."""
    t0 = time.monotonic()
    vpath = Path(video_path).expanduser().resolve()
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire video: {vpath}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    stride = max(1, int(round(src_fps / max(1.0, target_fps))))
    out_fps = src_fps / stride
    f_start = max(0, int(round(start_sec * src_fps)))
    f_end = min(tot_f - 1, int(round((start_sec + duration_sec) * src_fps)))
    frame_indices = list(range(f_start, f_end + 1, stride))
    if not frame_indices:
        raise ValueError("Nessun frame nel range selezionato.")

    engine = OmniPitchEngine(weights_path=weights_path)
    trail: deque[tuple[float, float]] = deque(maxlen=18)

    writer = None
    tmp_vid: Optional[Path] = None
    out_vid_p: Optional[Path] = None
    if output_video:
        out_vid_p = Path(output_video).expanduser().resolve()
        out_vid_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_vid = out_vid_p.with_suffix(".raw.mp4")
        out_w, out_h = (min(W, 1280), int(round(H * min(W, 1280) / W)))
        out_w -= out_w % 2
        out_h -= out_h % 2
        writer = cv2.VideoWriter(str(tmp_vid), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))

    # Pick 6 evenly spaced frames for the visual inspection grid
    grid_idxs = set(np.linspace(0, len(frame_indices) - 1, min(6, len(frame_indices)), dtype=int).tolist())
    grid_frames: list[np.ndarray] = []

    pl_counts, sk_counts, ball_confs = [], [], []
    ball_hits = 0
    posture_hist: Counter[str] = Counter()

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_indices[0])
    cur_f = frame_indices[0]

    for k, fi in enumerate(frame_indices):
        if cancel_cb and cancel_cb():
            break
        while cur_f < fi:
            cap.grab()
            cur_f += 1
        ok, fr = cap.read()
        if not ok:
            break
        cur_f += 1

        pred = engine.predict_frame(fr, frame_idx=k, player_conf=player_conf, ball_conf=ball_conf)
        n_pl = len(pred["players"])
        n_sk = sum(1 for p in pred["players"] if p["pose"] is not None)
        pl_counts.append(n_pl)
        sk_counts.append(n_sk)
        for p in pred["players"]:
            if p["pose"] is not None:
                posture_hist[p["pose"]["posture"]] += 1

        if pred["ball"] is not None:
            ball_hits += 1
            ball_confs.append(pred["ball"]["conf"])
            trail.append((pred["ball"]["u"], pred["ball"]["v"]))
        else:
            if len(trail) > 0:
                trail.popleft()

        ts_cur = fi / src_fps
        mm, ss = divmod(ts_cur, 60.0)
        t_lbl = f"t={int(mm):02d}:{ss:05.2f}"
        vis = draw_omnipitch_overlay(fr, pred, ball_trail=trail, banner_title=banner_title, time_label=t_lbl)

        if writer is not None:
            vis_out = cv2.resize(vis, (out_w, out_h), interpolation=cv2.INTER_AREA) if (W != out_w or H != out_h) else vis
            writer.write(vis_out)
        if k in grid_idxs:
            grid_frames.append(vis)

        if (k + 1) % 25 == 0:
            _clear_accel_cache(engine.device)
            if progress_cb:
                progress_cb(100.0 * (k + 1) / len(frame_indices), f"OmniPitch E2E frame {k+1}/{len(frame_indices)}")

    cap.release()
    if cancel_cb and cancel_cb():
        if writer is not None:
            writer.release()
        if tmp_vid:
            tmp_vid.unlink(missing_ok=True)
        _clear_accel_cache(engine.device)
        return {"cancelled": True, "frames_processed": len(pl_counts)}
    if writer is not None:
        writer.release()
        # Transcode to browser-playable H.264 mp4
        if tmp_vid and out_vid_p:
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-i", str(tmp_vid),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
                        str(out_vid_p),
                    ],
                    check=True,
                )
                tmp_vid.unlink(missing_ok=True)
            except Exception:
                tmp_vid.rename(out_vid_p)

    if output_grid and grid_frames:
        grid_p = Path(output_grid).expanduser().resolve()
        grid_p.parent.mkdir(parents=True, exist_ok=True)
        tw, th = 640, 360
        cols, rows = 2, (len(grid_frames) + 1) // 2
        canvas = np.full((rows * th, cols * tw, 3), 16, dtype=np.uint8)
        for i, gf in enumerate(grid_frames[: rows * cols]):
            r, c = divmod(i, cols)
            canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = cv2.resize(gf, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(grid_p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])

    elapsed = max(0.01, time.monotonic() - t0)
    n_done = len(pl_counts)
    return {
        "video": vpath.name,
        "frames_processed": n_done,
        "elapsed_sec": round(elapsed, 2),
        "throughput_fps": round(n_done / elapsed, 2),
        "avg_players_per_frame": round(float(np.mean(pl_counts)), 2) if pl_counts else 0.0,
        "avg_17kpt_skeletons_per_frame": round(float(np.mean(sk_counts)), 2) if sk_counts else 0.0,
        "skeleton_coverage_pct": round(100.0 * sum(sk_counts) / max(1, sum(pl_counts)), 1),
        "ball_lock_pct": round(100.0 * ball_hits / max(1, n_done), 1),
        "ball_avg_conf": round(float(np.mean(ball_confs)), 3) if ball_confs else 0.0,
        "posture_breakdown": dict(posture_hist),
        "output_video": str(out_vid_p) if out_vid_p else None,
        "output_grid": str(Path(output_grid).resolve()) if output_grid else None,
    }
