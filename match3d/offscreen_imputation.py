"""Match3D Studio — Camera Viewport Geometry & Off-Screen Player Imputation (Physics + Transformer).

Solves off-screen players on panning broadcast/scouting cameras:
  1. Computes the exact 2D FIFA Camera Viewport Polygon (FOV) visible in each frame.
  2. Tracks players who exit the visible FOV so they persist smoothly as semi-transparent
     dashed "ghost" estimates on the 2D Tactical Board instead of vanishing!
  3. Level 1 (always active, 0 training needed): decaying exit velocity + coherent team-block
     translation + strict viewport-exclusion constraint (estimated off-screen players stay
     outside the currently visible camera polygon!).
  4. Level 2 (plug-and-play automatic upgrade): lightweight PyTorch `OffScreenGhostTransformer`
     (`match3d/models/offscreen_imputation_net.pt`, ~1.5 MB, < 1 ms/frame) trained self-supervised
     on wide Tactical Cam matches by synthetically masking broadcast camera viewports!
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from .pitch_model import PITCH_LENGTH, PITCH_WIDTH

OFFSCREEN_MODEL_PATH = Path(__file__).resolve().parent / "models" / "offscreen_imputation_net.pt"

_MODEL_LOCK = threading.Lock()
_MODEL_SINGLETON: Any = None
_MODEL_CHECKED = False


def compute_camera_viewport_polygon(
    H_img_to_pitch: np.ndarray | None,
    frame_shape: tuple[int, int],
) -> np.ndarray | None:
    """Project the camera's visible pitch boundary into FIFA meters (returns Nx2 float32 polygon or None)."""
    if H_img_to_pitch is None:
        return None
    h, w = frame_shape[:2]
    H_pos = np.asarray(H_img_to_pitch, dtype=np.float64)
    w_ctr = float(H_pos[2, 0] * (w * 0.5) + H_pos[2, 1] * (h * 0.68) + H_pos[2, 2])
    if w_ctr < 0.0:
        H_pos = -H_pos
    # Sample a dense loop around the playable frame border (skipping top scoreboard/stands strip < 12% h)
    top_y = h * 0.14
    bot_y = h * 0.96
    lft_x = w * 0.02
    rgt_x = w * 0.98
    ts = np.linspace(0.0, 1.0, 9)
    border_px = np.vstack(
        [
            np.column_stack([lft_x + ts * (rgt_x - lft_x), np.full_like(ts, top_y)]),
            np.column_stack([np.full_like(ts, rgt_x), top_y + ts * (bot_y - top_y)]),
            np.column_stack([rgt_x - ts * (rgt_x - lft_x), np.full_like(ts, bot_y)]),
            np.column_stack([np.full_like(ts, lft_x), bot_y - ts * (bot_y - top_y)]),
        ]
    )
    pts_h = np.hstack([border_px, np.ones((len(border_px), 1), dtype=np.float64)])
    proj = (H_pos @ pts_h.T).T
    valid = proj[:, 2] > 1e-4
    if int(valid.sum()) < 4:
        return None
    xy = proj[valid, :2] / proj[valid, 2:3]
    if not np.isfinite(xy).all():
        return None
    xy[:, 0] = np.clip(xy[:, 0], 0.0, PITCH_LENGTH)
    xy[:, 1] = np.clip(xy[:, 1], 0.0, PITCH_WIDTH)
    hull = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2)
    if len(hull) < 3 or cv2.contourArea(hull) < 120.0:
        return None
    # Simplify gently to 4..8 vertices for crisp JSON & fast point-in-polygon
    approx = cv2.approxPolyDP(hull.reshape(-1, 1, 2), epsilon=1.2, closed=True).reshape(-1, 2)
    return approx.astype(np.float32) if len(approx) >= 3 else hull.astype(np.float32)


def point_in_viewport(x: float, y: float, poly: np.ndarray | None, shrink_m: float = 0.0) -> bool:
    """Return True if (x, y) lies inside the visible camera FOV polygon (with optional inward shrink margin)."""
    if poly is None or len(poly) < 3:
        return False
    dist = float(cv2.pointPolygonTest(poly.reshape(-1, 1, 2).astype(np.float32), (float(x), float(y)), True))
    return dist > shrink_m


def push_outside_viewport(
    x: float,
    y: float,
    poly: np.ndarray | None,
    margin_m: float = 1.5,
) -> tuple[float, float]:
    """If an inferred off-screen player drifts inside the visible camera FOV, clamp them just outside its nearest edge."""
    x = float(np.clip(x, 1.5, PITCH_LENGTH - 1.5))
    y = float(np.clip(y, 2.0, PITCH_WIDTH - 2.0))
    if poly is None or len(poly) < 3:
        return x, y
    dist = float(cv2.pointPolygonTest(poly.reshape(-1, 1, 2).astype(np.float32), (x, y), True))
    if dist <= 0.0:
        return x, y  # Already cleanly outside the visible viewport!

    # Find nearest edge on the FOV polygon and push just outside it
    best_pt = (x, y)
    best_d = 1e9
    n = len(poly)
    for i in range(n):
        ax, ay = float(poly[i, 0]), float(poly[i, 1])
        bx, by = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        ex, ey = bx - ax, by - ay
        elen2 = ex * ex + ey * ey
        if elen2 < 1e-6:
            continue
        t = float(np.clip(((x - ax) * ex + (y - ay) * ey) / elen2, 0.0, 1.0))
        px, py = ax + t * ex, ay + t * ey
        d = math.hypot(x - px, y - py)
        if d < best_d:
            # Push outward from (x, y) past edge point (px, py) by margin_m
            nx, ny = (px - x) / max(1e-4, d), (py - y) / max(1e-4, d)
            cand_x = float(np.clip(px + nx * margin_m, 1.5, PITCH_LENGTH - 1.5))
            cand_y = float(np.clip(py + ny * margin_m, 2.0, PITCH_WIDTH - 2.0))
            if float(cv2.pointPolygonTest(poly.reshape(-1, 1, 2).astype(np.float32), (cand_x, cand_y), True)) <= 0.2:
                best_d = d
                best_pt = (cand_x, cand_y)
    return best_pt


# =============================================================================
# LEVEL 2: Lightweight PyTorch Self-Supervised Off-Screen Ghost Transformer
# =============================================================================
def build_offscreen_transformer_model(in_dim: int = 11, d_model: int = 96, nhead: int = 4, num_layers: int = 3):
    """Construct the lightweight Transformer Encoder predicting (dx_m, dy_m) for off-screen players."""
    import torch
    import torch.nn as nn

    class OffScreenGhostTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 3,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 2),  # predicted (dx_m, dy_m) delta from last-seen position
            )

        def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            h = self.in_proj(x)
            h = self.encoder(h, src_key_padding_mask=pad_mask)
            return self.head(h)

    return OffScreenGhostTransformer()


def load_offscreen_transformer() -> Any:
    """Lazy-load trained `offscreen_imputation_net.pt` if installed in `match3d/models/`."""
    global _MODEL_SINGLETON, _MODEL_CHECKED
    if _MODEL_CHECKED:
        return _MODEL_SINGLETON
    with _MODEL_LOCK:
        if _MODEL_CHECKED:
            return _MODEL_SINGLETON
        _MODEL_CHECKED = True
        if not OFFSCREEN_MODEL_PATH.exists():
            return None
        try:
            import torch
            ckpt = torch.load(str(OFFSCREEN_MODEL_PATH), map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", {})
            model = build_offscreen_transformer_model(
                in_dim=int(cfg.get("in_dim", 11)),
                d_model=int(cfg.get("d_model", 96)),
                nhead=int(cfg.get("nhead", 4)),
                num_layers=int(cfg.get("num_layers", 3)),
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            _MODEL_SINGLETON = model
        except Exception:
            _MODEL_SINGLETON = None
        return _MODEL_SINGLETON


def _neural_predict_offscreen_deltas(
    model: Any,
    tokens: np.ndarray,
) -> np.ndarray:
    """Run one fast CPU forward pass (<1 ms) returning (N_tokens, 2) predicted (dx_m, dy_m)."""
    import torch
    with torch.no_grad():
        x = torch.from_numpy(tokens[None, :, :].astype(np.float32))
        out = model(x)[0].cpu().numpy()
    return np.clip(out, -32.0, 32.0)


def apply_offscreen_ghost_imputation(
    slot_x: np.ndarray,
    slot_y: np.ndarray,
    slot_v: np.ndarray,
    times: np.ndarray,
    segs: np.ndarray,
    viewports: Optional[list[np.ndarray | None]] = None,
    max_ghost_sec: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Infer smooth off-screen ghost positions for players who exited the camera FOV polygon.

    Args:
        slot_x, slot_y: (S, N) float32 smoothed positions
        slot_v: (S, N) bool observed validity mask
        times: (N,) float64 timestamps
        segs: (N,) int32 camera segment IDs
        viewports: optional list of N FIFA FOV polygons (each Kx2 float32 or None)
        max_ghost_sec: max duration to keep an inferred off-screen ghost alive

    Returns:
        out_x, out_y, out_v, out_ghost (where out_ghost[s, i] is True iff inferred off-screen!)
    """
    S, N = slot_x.shape
    out_x = slot_x.copy()
    out_y = slot_y.copy()
    out_v = slot_v.copy()
    out_ghost = np.zeros((S, N), dtype=bool)
    if N < 3 or viewports is None or len(viewports) != N:
        return out_x, out_y, out_v, out_ghost

    # Compute per-frame visible team centroid X & Y (for coherent team-block translation!)
    team_cx = np.full(N, np.nan, dtype=np.float64)
    team_cy = np.full(N, np.nan, dtype=np.float64)
    for i in range(N):
        vis = slot_v[:, i]
        if int(vis.sum()) >= 3:
            team_cx[i] = float(np.median(slot_x[vis, i]))
            team_cy[i] = float(np.median(slot_y[vis, i]))

    nn_model = load_offscreen_transformer()

    # Track per-slot exit state and propagate cleanly when slot leaves the camera viewport!
    for s in range(S):
        last_obs_i = -1
        exit_x = exit_y = exit_vx = exit_vy = 0.0
        exit_tcx = exit_tcy = float("nan")
        cur_gx = cur_gy = 0.0
        ghost_active = False

        for i in range(N):
            if i > 0 and (int(segs[i]) != int(segs[i - 1]) or float(times[i] - times[i - 1]) > 4.0):
                last_obs_i = -1
                ghost_active = False

            if slot_v[s, i]:
                last_obs_i = i
                ghost_active = False
                continue

            if last_obs_i < 0:
                continue

            age = float(times[i] - times[last_obs_i])
            if age > max_ghost_sec:
                ghost_active = False
                continue

            vp = viewports[i]
            if not ghost_active:
                # Only spawn an off-screen ghost if the player's last observed position was near or outside
                # the CURRENT camera viewport (meaning the camera panned away from them!)
                lx, ly = float(slot_x[s, last_obs_i]), float(slot_y[s, last_obs_i])
                if vp is not None and point_in_viewport(lx, ly, vp, shrink_m=3.8):
                    # Player is deep inside the currently visible camera frame -> occlusion, not off-screen
                    continue
                exit_x, exit_y = lx, ly
                # Estimate exit velocity from previous 2-3 observed frames
                if last_obs_i >= 1 and slot_v[s, last_obs_i - 1] and int(segs[last_obs_i]) == int(segs[last_obs_i - 1]):
                    dt0 = max(0.08, float(times[last_obs_i] - times[last_obs_i - 1]))
                    exit_vx = float(np.clip((lx - float(slot_x[s, last_obs_i - 1])) / dt0, -6.5, 6.5))
                    exit_vy = float(np.clip((ly - float(slot_y[s, last_obs_i - 1])) / dt0, -5.0, 5.0))
                else:
                    exit_vx, exit_vy = 0.0, 0.0
                exit_tcx, exit_tcy = team_cx[last_obs_i], team_cy[last_obs_i]
                cur_gx, cur_gy = exit_x, exit_y
                ghost_active = True

            # Compute physics + team-block baseline estimate
            damp = (1.0 - math.exp(-0.85 * age)) / 0.85
            pred_x = exit_x + exit_vx * min(damp, 1.4)
            pred_y = exit_y + exit_vy * min(damp, 1.1)

            if not math.isnan(exit_tcx) and not math.isnan(team_cx[i]):
                pred_x += 0.72 * (team_cx[i] - exit_tcx)
            if not math.isnan(exit_tcy) and not math.isnan(team_cy[i]):
                pred_y += 0.40 * (team_cy[i] - exit_tcy)

            # Optional Level-2 Transformer refinement when trained weights exist!
            if nn_model is not None:
                fov_cx = float(np.mean(vp[:, 0])) if (vp is not None and len(vp) >= 3) else 52.5
                fov_w = float(np.max(vp[:, 0]) - np.min(vp[:, 0])) if (vp is not None and len(vp) >= 3) else 65.0
                toks = []
                tgt_tok_idx = 0
                for k in range(S):
                    if slot_v[k, i]:
                        toks.append([
                            float(slot_x[k, i]) / PITCH_LENGTH,
                            float(slot_y[k, i]) / PITCH_WIDTH,
                            0.0,
                            0.0,
                            1.0,
                            1.0,
                            0.0,
                            0.0,
                            0.0,
                            fov_cx / PITCH_LENGTH,
                            fov_w / PITCH_LENGTH,
                        ])
                    elif k == s:
                        tgt_tok_idx = len(toks)
                        toks.append([
                            exit_x / PITCH_LENGTH,
                            exit_y / PITCH_WIDTH,
                            exit_vx / 10.0,
                            exit_vy / 10.0,
                            0.0,
                            1.0,
                            0.0,
                            0.0,
                            min(1.0, age / 15.0),
                            fov_cx / PITCH_LENGTH,
                            fov_w / PITCH_LENGTH,
                        ])
                if len(toks) >= 4:
                    deltas = _neural_predict_offscreen_deltas(nn_model, np.asarray(toks, dtype=np.float32))
                    nn_x = exit_x + float(deltas[tgt_tok_idx, 0])
                    nn_y = exit_y + float(deltas[tgt_tok_idx, 1])
                    # Blend neural Transformer prediction with physical team-block anchor
                    pred_x = 0.70 * nn_x + 0.30 * pred_x
                    pred_y = 0.70 * nn_y + 0.30 * pred_y

            # Enforce smooth human speed limit from previous ghost step + strict viewport exclusion!
            dt_step = max(0.05, float(times[i] - times[max(0, i - 1)]))
            max_step = 6.5 * dt_step
            dx, dy = pred_x - cur_gx, pred_y - cur_gy
            step_d = math.hypot(dx, dy)
            if step_d > max_step and step_d > 1e-6:
                pred_x = cur_gx + dx * (max_step / step_d)
                pred_y = cur_gy + dy * (max_step / step_d)

            pred_x, pred_y = push_outside_viewport(pred_x, pred_y, vp, margin_m=1.4)
            cur_gx, cur_gy = pred_x, pred_y
            out_x[s, i] = float(pred_x)
            out_y[s, i] = float(pred_y)
            out_v[s, i] = True
            out_ghost[s, i] = True

        # If a ghost smoothly reconnects to a real future observation within <= 12s, blend the last 2 ghost frames
        # gently toward the re-entry observation so there's zero pop when the camera pans back!
        for i in range(1, N):
            if slot_v[s, i] and out_ghost[s, i - 1] and int(segs[i]) == int(segs[i - 1]):
                rx, ry = float(slot_x[s, i]), float(slot_y[s, i])
                for back, w_blend in ((1, 0.55), (2, 0.25)):
                    bi = i - back
                    if bi >= 0 and out_ghost[s, bi] and int(segs[bi]) == int(segs[i]):
                        if math.hypot(rx - float(out_x[s, bi]), ry - float(out_y[s, bi])) <= 12.0:
                            out_x[s, bi] = float((1.0 - w_blend) * out_x[s, bi] + w_blend * rx)
                            out_y[s, bi] = float((1.0 - w_blend) * out_y[s, bi] + w_blend * ry)

    return out_x, out_y, out_v, out_ghost
