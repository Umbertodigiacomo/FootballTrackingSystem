"""Train End-to-End `OmniPitch-YOLO11s-Pose` (Players + 17-Keypoint Posture + Football in 1 Forward Pass).

Works identically on:
  - Apple Silicon Mac (MPS, Mac-safe batch=8, low RAM!)
  - Google Colab GPU (A100 / L4 / T4 — auto-scales batch size + FP16 AMP!)
  - Windows NVIDIA RTX GPU!

Outputs `match3d/models/omnipitch_yolo11s_pose.pt` (~19.5 MB).
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def _auto_device_and_batch() -> tuple[str, int, int]:
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram >= 35:
            return ("0", 48, 4)
        if vram >= 18:
            return ("0", 24, 4)
        return ("0", 12, 2)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Mac-safe batch=8 keeps MPS unified memory <= 3.5 GB (zero freeze!)
        return ("mps", 8, 2)
    return ("cpu", 4, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train End-to-End OmniPitch-YOLO11s-Pose (Players + Posture + Ball)")
    parser.add_argument("--data", default="colab_training/omnipitch_dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument("--base", default="match3d/models/yolo11s-pose.pt", help="Pretrained YOLO11-pose base weights")
    parser.add_argument("--epochs", type=int, default=24, help="Training epochs (default: 24)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    parser.add_argument("--batch", type=int, default=0, help="Batch size (0 = safe auto)")
    parser.add_argument("--output", default="match3d/models/omnipitch_yolo11s_pose.pt", help="Output weights path")
    parser.add_argument("--project", default="colab_training/runs", help="Ultralytics runs directory")
    parser.add_argument("--name", default="omnipitch_e2e_v1", help="Run name")
    args = parser.parse_args()

    device, auto_batch, workers = _auto_device_and_batch()
    batch = args.batch if args.batch > 0 else auto_batch
    data_yaml = Path(args.data).expanduser().resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml non trovato: {data_yaml}")

    print("=" * 74)
    print("Match3D Studio — End-to-End OmniPitch-YOLO11s-Pose Training")
    print(f"  Task    : Unified 0=player (+17 keypoints posture/yaw) + 1=ball")
    print(f"  Device  : {device} | batch={batch} | imgsz={args.imgsz} | epochs={args.epochs}")
    print(f"  Dataset : {data_yaml}")
    print("=" * 74, flush=True)

    model = YOLO(args.base)
    res = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=str(Path(args.project).expanduser().resolve()),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.0012,
        lrf=0.02,
        cos_lr=True,
        warmup_epochs=2.5,
        patience=10,
        # Balanced multi-task loss weights: crisp boxes + accurate 17-kpt skeletons + strong ball recall!
        box=7.5,
        pose=11.0,
        kobj=1.2,
        cls=1.4,
        # Strong anti-overfitting augmentations (kit colors, lighting, scale — NEVER flipud or tiny-ball erasing!)
        hsv_h=0.08,
        hsv_s=0.50,
        hsv_v=0.42,
        degrees=5.0,
        translate=0.14,
        scale=0.45,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.40,
        close_mosaic=6,
        erasing=0.0,
        amp=(device == "0"),
        plots=True,
    )

    save_dir = Path(res.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    out_pt = Path(args.output).expanduser().resolve()
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_pt)

    # Final evaluation on unseen held-out minutes
    gc.collect()
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    best_m = YOLO(str(out_pt))
    val_r = best_m.val(data=str(data_yaml), imgsz=args.imgsz, batch=batch, device=device, verbose=False)

    # Extract per-class box AP50 (class 0 = player, class 1 = ball) + true player-only 17-kpt pose AP50
    ap50_per_cls = val_r.box.ap50.tolist() if hasattr(val_r.box, "ap50") else []
    pose_ap50_cls = val_r.pose.ap50.tolist() if (hasattr(val_r, "pose") and hasattr(val_r.pose, "ap50")) else []
    pose_ap_cls = val_r.pose.ap.tolist() if (hasattr(val_r, "pose") and hasattr(val_r.pose, "ap")) else []
    summary = {
        "weights_path": str(out_pt),
        "weights_mb": round(out_pt.stat().st_size / (1024 * 1024), 2),
        "run_dir": str(save_dir),
        "box_mAP50_all": round(float(val_r.box.map50), 4),
        "box_mAP50_player": round(float(ap50_per_cls[0]), 4) if len(ap50_per_cls) > 0 else None,
        "box_mAP50_ball": round(float(ap50_per_cls[1]), 4) if len(ap50_per_cls) > 1 else None,
        "pose_mAP50_player_17kpts": round(float(pose_ap50_cls[0]), 4) if len(pose_ap50_cls) > 0 else None,
        "pose_mAP50_95_player_17kpts": round(float(pose_ap_cls[0]), 4) if len(pose_ap_cls) > 0 else None,
    }
    (save_dir / "omnipitch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== OMNIPITCH END-TO-END MODEL TRAINED ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
