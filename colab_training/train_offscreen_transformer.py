"""Match3D Studio — Self-Supervised Off-Screen Ghost Transformer Trainer (Colab GPU / Local).

Trains `offscreen_imputation_net.pt` (~1.5 MB, <1 ms/frame CPU inference!) directly from wide
2D pitch snapshots extracted from your Tactical Cam matches on Google Drive:
  - Synthetically masks a broadcast camera viewport (`width 40..68m`) so 3..9 players become off-screen.
  - Simulates realistic team-block translation & off-screen drift since exit (`age 1..12s`).
  - Trains `OffScreenGhostTransformer` to predict exact `(dx_m, dy_m)` for every off-screen player
    from the visible teammates, ball, last-seen state, and camera viewport bounds!
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from match3d.offscreen_imputation import build_offscreen_transformer_model
from match3d.pitch_model import PITCH_LENGTH, PITCH_WIDTH


def _load_wide_frames(seq_dir: Path) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    if not seq_dir.exists():
        return frames
    for jf in sorted(seq_dir.glob("*.json")):
        try:
            recs = json.loads(jf.read_text(encoding="utf-8"))
            for r in recs:
                pts = r.get("pts") or []
                if len(pts) >= 12:
                    frames.append(r)
        except Exception:
            continue
    return frames


def _synthesize_sample(
    rec: dict[str, Any],
    rng: random.Random,
    max_tokens: int = 22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Create one self-supervised masked-viewport training example from a wide Tactical Cam frame."""
    pts = np.asarray(rec["pts"], dtype=np.float32)  # (K, 3) -> x, y, is_gk
    if len(pts) < 10:
        return None
    pts = pts[:max_tokens].copy()

    # Random pitch-symmetry augmentations (4x effective dataset size!)
    if rng.random() < 0.5:
        pts[:, 0] = PITCH_LENGTH - pts[:, 0]
    if rng.random() < 0.5:
        pts[:, 1] = PITCH_WIDTH - pts[:, 1]

    # Place a realistic broadcast camera viewport covering 42..68m of pitch length
    fov_w = rng.uniform(42.0, 68.0)
    fov_cx = rng.uniform(fov_w * 0.5, PITCH_LENGTH - fov_w * 0.5)
    fov_x0, fov_x1 = fov_cx - 0.5 * fov_w, fov_cx + 0.5 * fov_w

    is_vis = (pts[:, 0] >= fov_x0) & (pts[:, 0] <= fov_x1)
    n_vis = int(is_vis.sum())
    n_hid = len(pts) - n_vis
    if n_vis < 4 or n_hid < 1:
        return None

    # Simulate realistic elapsed time & global block shift since the hidden players exited the FOV
    age = rng.uniform(1.0, 12.0)
    block_dx = rng.gauss(0.0, min(11.0, 1.4 * age))
    block_dy = rng.gauss(0.0, min(5.5, 0.7 * age))

    tokens = np.zeros((max_tokens, 11), dtype=np.float32)
    targets = np.zeros((max_tokens, 2), dtype=np.float32)
    loss_mask = np.zeros((max_tokens,), dtype=np.float32)
    pad_mask = np.ones((max_tokens,), dtype=bool)  # True = padded/ignored

    for k in range(len(pts)):
        pad_mask[k] = False
        tx, ty, is_gk = float(pts[k, 0]), float(pts[k, 1]), float(pts[k, 2])
        if is_vis[k]:
            tokens[k] = [
                tx / PITCH_LENGTH,
                ty / PITCH_WIDTH,
                0.0,
                0.0,
                1.0,
                1.0,
                is_gk,
                0.0,
                0.0,
                fov_cx / PITCH_LENGTH,
                fov_w / PITCH_LENGTH,
            ]
        else:
            # Synthesize plausible last-seen exit position before team shifted
            indiv_dx = rng.gauss(0.0, min(4.5, 0.55 * age))
            indiv_dy = rng.gauss(0.0, min(3.5, 0.45 * age))
            exit_x = float(np.clip(tx - (0.75 * block_dx + indiv_dx), 1.0, PITCH_LENGTH - 1.0))
            exit_y = float(np.clip(ty - (0.45 * block_dy + indiv_dy), 1.5, PITCH_WIDTH - 1.5))
            vx = float(np.clip((tx - exit_x) / max(1.0, age) + rng.gauss(0.0, 0.8), -8.0, 8.0))
            vy = float(np.clip((ty - exit_y) / max(1.0, age) + rng.gauss(0.0, 0.6), -6.0, 6.0))
            tokens[k] = [
                exit_x / PITCH_LENGTH,
                exit_y / PITCH_WIDTH,
                vx / 10.0,
                vy / 10.0,
                0.0,
                1.0,
                is_gk,
                0.0,
                min(1.0, age / 15.0),
                fov_cx / PITCH_LENGTH,
                fov_w / PITCH_LENGTH,
            ]
            targets[k] = [tx - exit_x, ty - exit_y]
            loss_mask[k] = 1.0

    return tokens, targets, loss_mask, pad_mask


def train_offscreen_transformer(
    seq_dir: str | Path,
    out_pt: str | Path,
    epochs: int = 45,
    samples_per_epoch: int = 8000,
    batch_size: int = 128,
    lr: float = 1.5e-3,
) -> dict[str, Any]:
    """Train & save `offscreen_imputation_net.pt` on GPU/CPU in ~5-8 minutes."""
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = _load_wide_frames(Path(seq_dir))
    if len(frames) < 20:
        raise RuntimeError(f"Too few wide 2D frames in {seq_dir} ({len(frames)}) to train OffScreen Transformer.")

    rng = random.Random(2026)
    rng.shuffle(frames)
    n_val = max(10, int(0.15 * len(frames)))
    val_frames = frames[:n_val]
    tr_frames = frames[n_val:]

    # Build deterministic validation benchmark (~1000 masked scenarios)
    val_rng = random.Random(999)
    val_toks, val_tgts, val_lm, val_pm = [], [], [], []
    for _ in range(1200):
        ex = _synthesize_sample(val_rng.choice(val_frames), val_rng)
        if ex is not None:
            val_toks.append(ex[0]); val_tgts.append(ex[1]); val_lm.append(ex[2]); val_pm.append(ex[3])
    vt_x = torch.from_numpy(np.asarray(val_toks)).to(device)
    vt_y = torch.from_numpy(np.asarray(val_tgts)).to(device)
    vt_m = torch.from_numpy(np.asarray(val_lm)).to(device)
    vt_p = torch.from_numpy(np.asarray(val_pm)).to(device)

    # Naive baseline (staying at last-seen position -> dx=0, dy=0)
    base_err = float(
        (torch.linalg.norm(vt_y, dim=-1) * vt_m).sum().item() / max(1.0, vt_m.sum().item())
    )

    cfg = {"in_dim": 11, "d_model": 96, "nhead": 4, "num_layers": 3}
    model = build_offscreen_transformer_model(**cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    loss_fn = nn.SmoothL1Loss(reduction="none", beta=1.5)

    best_mae = 1e9
    best_state = None
    print(f"👻 Training OffScreen-Ghost-Transformer on {device} | wide_frames={len(frames)} | baseline_static_err={base_err:.2f}m", flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        toks, tgts, lms, pms = [], [], [], []
        for _ in range(samples_per_epoch):
            ex = _synthesize_sample(rng.choice(tr_frames), rng)
            if ex is not None:
                toks.append(ex[0]); tgts.append(ex[1]); lms.append(ex[2]); pms.append(ex[3])
        X = torch.from_numpy(np.asarray(toks))
        Y = torch.from_numpy(np.asarray(tgts))
        M = torch.from_numpy(np.asarray(lms))
        P = torch.from_numpy(np.asarray(pms))
        perm = torch.randperm(len(X))
        for b0 in range(0, len(X), batch_size):
            idx = perm[b0 : b0 + batch_size]
            bx, by, bm, bp = X[idx].to(device), Y[idx].to(device), M[idx].to(device), P[idx].to(device)
            pred = model(bx, pad_mask=bp)
            l_el = loss_fn(pred, by).mean(dim=-1)
            loss = (l_el * bm).sum() / bm.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(vt_x, pad_mask=vt_p)
            v_dist = torch.linalg.norm(vp - vt_y, dim=-1)
            val_mae = float((v_dist * vt_m).sum().item() / max(1.0, vt_m.sum().item()))
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"   Epoch {ep:2d}/{epochs} | val_MAE={val_mae:.2f}m (best={best_mae:.2f}m vs static={base_err:.2f}m)", flush=True)

    out_path = Path(out_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": best_state, "val_mae_m": round(best_mae, 3)}, str(out_path))
    return {
        "weights_path": str(out_path),
        "weights_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "wide_frames_used": len(frames),
        "baseline_static_mae_m": round(base_err, 2),
        "best_val_mae_m": round(best_mae, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 1),
    }
