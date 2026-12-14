"""Colab / Local GPU Training Script for Undefendable Spaces Predictive AI (`TacticalBreakthroughNet`).

Given a defending team's tactical state (formation, block height, line heights, gap Dif-Cen,
block width, compactness, defender pinning count, ball lane, weak-side attackers), trains a
multi-task PyTorch neural network to predict:
  1. Probability of EACH tactical Undefendable Zone breaking open (Top-1 & Top-3 accuracy!)
  2. Expected target breakthrough coordinates `(target_x, target_y)` & severity!

Dataset exported from your 1,500-match Tactical SQLite DB via:
    run_match3d.bat export-undefendable-dataset -o colab_training/undefendable_dataset

Usage on Colab (via VS Code) or Local PC:
    python colab_training/train_tactical_predictor.py \
        --dataset colab_training/undefendable_dataset.zip \
        --epochs 60 \
        --output match3d/models/tactical_predictor.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class TacticalBreakthroughNet(nn.Module):
    """Multi-task Residual MLP predicting Undefendable Zone probabilities + target (x, y, severity)."""

    def __init__(self, in_dim: int, num_zones: int, hidden: int = 192):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head_zone = nn.Linear(hidden, num_zones)
        self.head_reg = nn.Linear(hidden, 3)  # normalized (target_x/105, target_y/68, severity)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head_zone(h), self.head_reg(h)


def _resolve_npz(ds_arg: str, work_dir: Path) -> Path:
    p = Path(ds_arg).expanduser().resolve()
    if p.is_file() and p.suffix.lower() == ".zip":
        ext = work_dir / "extracted_tactical"
        if ext.exists():
            shutil.rmtree(ext)
        ext.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "r") as zf:
            zf.extractall(ext)
        npzs = list(ext.rglob("breakthrough_ml.npz"))
        if not npzs:
            raise FileNotFoundError(f"breakthrough_ml.npz non trovato in {p}")
        return npzs[0]
    if p.is_file() and p.suffix.lower() == ".npz":
        return p
    return p / "breakthrough_ml.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TacticalBreakthroughNet on Undefendable Spaces Dataset")
    parser.add_argument("--dataset", required=True, help="Path to undefendable_dataset.zip, folder, or breakthrough_ml.npz")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--output", default="match3d/models/tactical_predictor.pt")
    args = parser.parse_args()

    work = Path("colab_training/runs/_tactical_work").resolve()
    work.mkdir(parents=True, exist_ok=True)
    npz_p = _resolve_npz(args.dataset, work)
    data = np.load(npz_p, allow_pickle=True)

    X_tr = data["X_train"].astype(np.float32)
    y_tr = data["y_train"].astype(np.int64)
    r_tr = data["reg_train"].astype(np.float32)
    X_va = data["X_val"].astype(np.float32)
    y_va = data["y_val"].astype(np.int64)
    r_va = data["reg_val"].astype(np.float32)
    feat_names = [str(s) for s in data["feature_names"]]
    zone_vocab = [str(s) for s in data["zone_vocab"]]

    if len(X_tr) < 10:
        raise RuntimeError(f"Troppi pochi episodi ({len(X_tr)}) per il training! Indicizza piu' partite prima.")
    if len(X_va) == 0:
        split = max(1, int(0.8 * len(X_tr)))
        X_va, y_va, r_va = X_tr[split:], y_tr[split:], r_tr[split:]
        X_tr, y_tr, r_tr = X_tr[:split], y_tr[:split], r_tr[:split]

    # Standardize continuous features using train split only
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr_n = (X_tr - mu) / sd
    X_va_n = (X_va - mu) / sd

    # Normalize regression targets: [target_x/105, target_y/68, severity]
    norm_r = np.array([105.0, 68.0, 1.0], dtype=np.float32)
    r_tr_n = r_tr[:, :3] / norm_r
    r_va_n = r_va[:, :3] / norm_r

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    print(f"Training TacticalBreakthroughNet on {device} | train={len(X_tr)} | val={len(X_va)} | zones={len(zone_vocab)}", flush=True)

    tr_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr), torch.from_numpy(r_tr_n)),
        batch_size=min(args.batch, len(X_tr)),
        shuffle=True,
    )
    model = TacticalBreakthroughNet(in_dim=X_tr.shape[1], num_zones=len(zone_vocab)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    huber = nn.SmoothL1Loss()

    best_top3 = -1.0
    best_rep: dict[str, float] = {}
    out_p = Path(args.output).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    xv_t = torch.from_numpy(X_va_n).to(device)
    yv_t = torch.from_numpy(y_va).to(device)
    rv_t = torch.from_numpy(r_va_n).to(device)

    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb, rb in tr_dl:
            xb, yb, rb = xb.to(device), yb.to(device), rb.to(device)
            opt.zero_grad()
            logits, preg = model(xb)
            loss = ce(logits, yb) + 1.5 * huber(preg, rb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits, preg = model(xv_t)
            top1 = 100.0 * float((logits.argmax(dim=-1) == yv_t).float().mean().item())
            k_top = min(3, len(zone_vocab))
            top3_idx = torch.topk(logits, k=k_top, dim=-1).indices
            top3 = 100.0 * float((top3_idx == yv_t.unsqueeze(-1)).any(dim=-1).float().mean().item())
            xy_err_m = float(torch.hypot((preg[:, 0] - rv_t[:, 0]) * 105.0, (preg[:, 1] - rv_t[:, 1]) * 68.0).mean().item())

        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            print(f"Epoch {ep:02d}/{args.epochs} | val Top-1={top1:5.1f}% | Top-3={top3:5.1f}% | target_err={xy_err_m:4.1f}m", flush=True)

        if top3 + 0.5 * top1 > best_top3:
            best_top3 = top3 + 0.5 * top1
            best_rep = {"val_top1_pct": round(top1, 2), "val_top3_pct": round(top3, 2), "target_xy_mae_m": round(xy_err_m, 2), "best_epoch": ep}
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_dim": int(X_tr.shape[1]),
                    "num_zones": len(zone_vocab),
                    "feature_names": feat_names,
                    "zone_vocab": zone_vocab,
                    "norm_mean": mu.ravel().tolist(),
                    "norm_std": sd.ravel().tolist(),
                    "metrics": best_rep,
                },
                str(out_p),
            )

    # Permutation Feature Importance (so coaches see WHICH tactical factor opens the undefendable space most!)
    ckpt = torch.load(str(out_p), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        base_acc = float((model(xv_t)[0].argmax(dim=-1) == yv_t).float().mean().item())
    importances = []
    rng = np.random.default_rng(42)
    for fi, fname in enumerate(feat_names):
        X_perm = X_va_n.copy()
        X_perm[:, fi] = rng.permutation(X_perm[:, fi])
        with torch.no_grad():
            p_acc = float((model(torch.from_numpy(X_perm).to(device))[0].argmax(dim=-1) == yv_t).float().mean().item())
        importances.append({"feature": fname, "importance_drop_pct": round(100.0 * max(0.0, base_acc - p_acc), 2)})
    importances.sort(key=lambda d: -d["importance_drop_pct"])

    report = {"weights_path": str(out_p), **best_rep, "top_tactical_drivers": importances[:8]}
    (out_p.parent / "tactical_predictor_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== TACTICAL UNDEFENDABLE-SPACE PREDICTOR TRAINED ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
