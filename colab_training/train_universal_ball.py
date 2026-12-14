"""Universal Football Ball Fine-Tuning Script (Google Colab A100/L4/T4, RunPod, or Local GPU).

Trains a multi-stadium, multi-camera, multi-ball-color YOLO11 football ball detector using the
self-supervised positive + Hard Negative dataset exported by:
    python -m match3d.cli export-ball-dataset <folder> -o colab_training/ball_dataset

Usage (inside VS Code connected to Colab GPU, Colab terminal, or local NVIDIA PC):
    python colab_training/train_universal_ball.py \
        --dataset colab_training/ball_dataset.zip \
        --base nano \
        --epochs 50 \
        --output match3d/models/ball_yolo11_universal.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import torch
from ultralytics import YOLO


def _auto_batch_size(imgsz: int) -> int:
    if not torch.cuda.is_available():
        return 8
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    scale = 1.0 if imgsz <= 640 else (640.0 / imgsz) ** 2
    if vram_gb >= 35.0:  # A100 40GB / 80GB
        return max(16, int(64 * scale))
    if vram_gb >= 18.0:  # L4 24GB / RTX 3090 / 4090
        return max(12, int(32 * scale))
    if vram_gb >= 11.0:  # T4 16GB / RTX 3060 12GB / 4070
        return max(8, int(20 * scale))
    return 8


def _resolve_dataset_yaml(dataset_arg: str, work_dir: Path) -> Path:
    p = Path(dataset_arg).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Dataset non trovato: {p}")

    if p.is_file() and p.suffix.lower() == ".zip":
        extract_dir = work_dir / "extracted_dataset"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"Estrazione archivio {p.name} -> {extract_dir} ...", flush=True)
        with zipfile.ZipFile(p, "r") as zf:
            zf.extractall(extract_dir)
        # Handle either direct data.yaml or nested folder/data.yaml
        yamls = list(extract_dir.rglob("data.yaml"))
        if not yamls:
            raise FileNotFoundError(f"Nessun data.yaml trovato dentro {p}")
        data_yaml = yamls[0]
    elif p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
        data_yaml = p
    else:
        data_yaml = p / "data.yaml"
        if not data_yaml.exists():
            raise FileNotFoundError(f"data.yaml non trovato in {p}")

    # Rewrite `path:` to absolute dataset root so Ultralytics resolves train/val reliably everywhere
    ds_root = data_yaml.parent.resolve()
    resolved_yaml = work_dir / "data_resolved.yaml"
    resolved_yaml.parent.mkdir(parents=True, exist_ok=True)
    resolved_yaml.write_text(
        f"path: {ds_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: ball\n",
        encoding="utf-8",
    )
    return resolved_yaml


def _resolve_base_weights(base: str, repo_root: Path) -> str:
    if base == "nano":
        starter = repo_root / "match3d" / "models" / "ball_yolo11_martinjolif.pt"
        return str(starter) if starter.exists() else "yolo11n.pt"
    if base == "small":
        local_s = repo_root / "match3d" / "models" / "yolo11s.pt"
        return str(local_s) if local_s.exists() else "yolo11s.pt"
    if base == "medium":
        return "yolo11m.pt"
    return base  # explicit .pt path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Universal Football Ball YOLO11 model on Colab / Local GPU"
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to ball_dataset.zip, dataset folder, or data.yaml",
    )
    parser.add_argument(
        "--base",
        default="nano",
        help="Base checkpoint: 'nano' (starts from ball_yolo11_martinjolif.pt, fastest), 'small' (YOLO11s, max accuracy on tiny 3-5px balls), 'medium', or custom .pt path",
    )
    parser.add_argument("--epochs", type=int, default=55, help="Training epochs (default: 55)")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size (default: 640)")
    parser.add_argument("--batch", type=int, default=0, help="Batch size (0 = auto-detect from GPU VRAM)")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (default: 4)")
    parser.add_argument(
        "--output",
        default="match3d/models/ball_yolo11_universal.pt",
        help="Destination path for trained best weights (default: match3d/models/ball_yolo11_universal.pt)",
    )
    parser.add_argument("--project", default="colab_training/runs", help="Ultralytics runs directory")
    parser.add_argument("--name", default="universal_ball_v1", help="Experiment run name")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    work_dir = Path(args.project).expanduser().resolve() / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    device = "0" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else device.upper()
    batch = args.batch if args.batch > 0 else _auto_batch_size(args.imgsz)

    data_yaml = _resolve_dataset_yaml(args.dataset, work_dir)
    base_weights = _resolve_base_weights(args.base, repo_root)

    print("=" * 72)
    print("Match3D Studio — Universal Football Ball Fine-Tuning")
    print(f"  Device       : {gpu_name} (device={device})")
    print(f"  Base weights : {base_weights}")
    print(f"  Dataset YAML : {data_yaml}")
    print(f"  Epochs/Batch : {args.epochs} epochs | batch={batch} | imgsz={args.imgsz}")
    print("=" * 72, flush=True)

    model = YOLO(base_weights)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        workers=args.workers,
        project=str(Path(args.project).expanduser().resolve()),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.0012 if args.base == "nano" else 0.0018,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3.0,
        patience=15,
        # Soccer-specific augmentations (multi-stadium lighting, ball colors, scale — NEVER flipud!)
        hsv_h=0.045,
        hsv_s=0.55,
        hsv_v=0.45,
        degrees=6.0,
        translate=0.15,
        scale=0.42,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.45,
        close_mosaic=10,
        erasing=0.12,
        amp=(device == "0"),
        cache="ram" if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 20 * 1024**3) else False,
        plots=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completato ma best.pt non trovato in {save_dir}")

    out_pt = Path(args.output).expanduser().resolve()
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_pt)

    # Final validation report on unseen held-out matches
    best_model = YOLO(str(out_pt))
    val_metrics = best_model.val(data=str(data_yaml), imgsz=args.imgsz, device=device, verbose=False)
    summary = {
        "weights_path": str(out_pt),
        "weights_mb": round(out_pt.stat().st_size / (1024 * 1024), 2),
        "run_dir": str(save_dir),
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
    }
    (save_dir / "universal_ball_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRAINING COMPLETATO CON SUCCESSO ===")
    print(json.dumps(summary, indent=2))
    print(f"\nCopia '{out_pt.name}' dentro 'match3d/models/' sul PC locale: verra' usato automaticamente!")


if __name__ == "__main__":
    main()
