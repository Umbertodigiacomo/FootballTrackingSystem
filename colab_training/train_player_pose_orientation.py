"""Colab / Local GPU Training Script for Broadcast Player Posture & Body Orientation (`PlayerOrientationNet`).

Trains a fast 64x128 CNN that predicts:
  1. Continuous body facing direction `(cos_yaw, sin_yaw)` with circular cosine loss (MAE in degrees!)
  2. 4-class athletic posture (`UPRIGHT_SCAN`, `DEFENSIVE_STANCE`, `SPRINT_LEAN`, `DUEL_KICK`)

Dataset exported locally via:
    run_match3d.bat export-pose-dataset "E:\\Partite" --max-matches 30 -o colab_training/pose_dataset

Usage on Colab (via VS Code Colab Kernel or terminal):
    python colab_training/train_player_pose_orientation.py \
        --dataset colab_training/pose_dataset.zip \
        --epochs 40 \
        --output match3d/models/player_pose_orientation.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from match3d.player_pose import POSTURE_CLASSES, PlayerOrientationNet


class PlayerPoseCropDataset(Dataset):
    def __init__(self, root_dir: Path, csv_path: Path, augment: bool = False):
        self.root_dir = root_dir
        self.augment = augment
        self.rows = []
        with csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.rows.append(
                    (
                        r["rel_path"],
                        float(r["cos_yaw"]),
                        float(r["sin_yaw"]),
                        int(r["posture_id"]),
                    )
                )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        rel_p, cy, sy, pid = self.rows[idx]
        img = cv2.imread(str(self.root_dir / rel_p))
        if img is None:
            img = np.zeros((128, 64, 3), dtype=np.uint8)
        elif img.shape[0] != 128 or img.shape[1] != 64:
            img = cv2.resize(img, (64, 128), interpolation=cv2.INTER_AREA)

        if self.augment:
            # Horizontal mirror: flips left/right facing -> negates cos(yaw), preserves sin(yaw)!
            if np.random.rand() < 0.5:
                img = cv2.flip(img, 1)
                cy = -cy
            # Stadium lighting / brightness / shadow jitter
            if np.random.rand() < 0.7:
                alpha = float(np.random.uniform(0.75, 1.25))
                beta = float(np.random.uniform(-18, 18))
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            # Mild motion blur to generalize to distant 35px far-side players!
            if np.random.rand() < 0.25:
                img = cv2.GaussianBlur(img, (3, 3), 0)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # ImageNet normalize
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb = (rgb - mean) / std
        x = torch.from_numpy(rgb.transpose(2, 0, 1))
        y_yaw = torch.tensor([cy, sy], dtype=torch.float32)
        y_cls = torch.tensor(pid, dtype=torch.long)
        return x, y_yaw, y_cls


def _resolve_root(ds_arg: str, work_dir: Path) -> Path:
    p = Path(ds_arg).expanduser().resolve()
    if p.is_file() and p.suffix.lower() == ".zip":
        ext = work_dir / "extracted_pose"
        if ext.exists():
            shutil.rmtree(ext)
        ext.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "r") as zf:
            zf.extractall(ext)
        csvs = list(ext.rglob("train.csv"))
        if not csvs:
            raise FileNotFoundError(f"train.csv non trovato dentro {p}")
        return csvs[0].parent
    return p


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PlayerOrientationNet on Colab / Local GPU")
    parser.add_argument("--dataset", required=True, help="Path to pose_dataset.zip or dataset folder")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--output", default="match3d/models/player_pose_orientation.pt")
    args = parser.parse_args()

    work = Path("colab_training/runs/_pose_work").resolve()
    work.mkdir(parents=True, exist_ok=True)
    ds_root = _resolve_root(args.dataset, work)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    print(f"Training PlayerOrientationNet on {device} | dataset={ds_root}", flush=True)

    train_ds = PlayerPoseCropDataset(ds_root, ds_root / "train.csv", augment=True)
    val_ds = PlayerPoseCropDataset(ds_root, ds_root / "val.csv", augment=False)
    print(f"Samples: train={len(train_ds)} | val={len(val_ds)}", flush=True)
    if len(train_ds) < 10:
        raise RuntimeError("Dataset troppo piccolo per il training (<10 campioni).")

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)

    model = PlayerOrientationNet(num_postures=len(POSTURE_CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1e9
    out_p = Path(args.output).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    best_metrics: dict[str, float] = {}

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y_yaw, y_cls in train_dl:
            x, y_yaw, y_cls = x.to(device), y_yaw.to(device), y_cls.to(device)
            opt.zero_grad()
            pred_yaw, pred_cls = model(x)
            # Circular cosine distance loss: 1 - cos(delta_theta)
            loss_ang = (1.0 - (pred_yaw * y_yaw).sum(dim=-1)).mean()
            loss_p = ce_loss(pred_cls, y_cls)
            loss = 1.6 * loss_ang + 0.8 * loss_p
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(x)
        sched.step()

        # Validation on unseen held-out matches
        model.eval()
        ang_errs = []
        correct, total = 0, 0
        with torch.no_grad():
            for x, y_yaw, y_cls in val_dl:
                x, y_yaw, y_cls = x.to(device), y_yaw.to(device), y_cls.to(device)
                pred_yaw, pred_cls = model(x)
                cos_sim = torch.clamp((pred_yaw * y_yaw).sum(dim=-1), -1.0, 1.0)
                errs_deg = torch.rad2deg(torch.acos(cos_sim))
                ang_errs.extend(errs_deg.cpu().numpy().tolist())
                correct += int((pred_cls.argmax(dim=-1) == y_cls).sum().item())
                total += len(x)

        mae_deg = float(np.mean(ang_errs)) if ang_errs else 90.0
        acc = 100.0 * correct / max(1, total)
        val_score = acc - 0.8 * mae_deg
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            print(f"Epoch {ep:02d}/{args.epochs} | tr_loss={tr_loss/len(train_ds):.4f} | val_yaw_MAE={mae_deg:5.1f} deg | val_posture_acc={acc:5.1f}%", flush=True)

        if val_score > best_score:
            best_score = val_score
            best_metrics = {"val_yaw_mae_deg": round(mae_deg, 2), "val_posture_acc_pct": round(acc, 2), "best_epoch": ep}
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "posture_classes": POSTURE_CLASSES,
                    "input_wh": [64, 128],
                    "metrics": best_metrics,
                },
                str(out_p),
            )

    print("\n=== PLAYER POSTURE & ORIENTATION TRAINING COMPLETE ===")
    print(json.dumps({"weights_path": str(out_p), **best_metrics}, indent=2))


if __name__ == "__main__":
    main()
