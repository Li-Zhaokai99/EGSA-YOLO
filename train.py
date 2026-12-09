"""Train EGSA-YOLO (or any ablation variant / baseline) with the paper's protocol.

Examples
  python train.py --data datasets/VisDrone/data.yaml                       # full EGSA-YOLO, 100 epochs
  python train.py --data datasets/VisDrone/data.yaml --variant baseline    # YOLO11s with the same recipe
  python train.py --data datasets/VisDrone/data.yaml --variant full --seed 1
Paper protocol: SGD, lr0 0.01, momentum 0.937, wd 5e-4, lrf 0.01, 100 epochs, batch 8, 640x640, from scratch.
"""
import argparse
import os
import re
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import YAML

ROOT = Path(__file__).resolve().parent


def average_box_size(data_yaml: str) -> float:
    """Mean sqrt(w*h) in pixels of the training boxes (image size read from the file), used for the NWD constant C."""
    from PIL import Image

    d = YAML.load(data_yaml)
    root = Path(d.get("path", Path(data_yaml).parent))
    imgs = root / d["train"]
    sizes = []
    for im in sorted(imgs.glob("*")):
        lab = Path(str(im).replace("images", "labels", 1)).with_suffix(".txt")
        if not lab.exists() or im.suffix.lower() not in {".jpg", ".png", ".jpeg"}:
            continue
        w, h = Image.open(im).size
        for line in lab.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                sizes.append((float(p[3]) * w * float(p[4]) * h) ** 0.5)
    return float(sum(sizes) / max(len(sizes), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--variant", default="full", choices=["full", "baseline"], help="full = EGSA-YOLO, baseline = YOLO11s")
    ap.add_argument("--cfg", default=None, help="explicit model yaml (overrides --variant)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--weights", default=None, help="optional pretrained .pt to start from (paper: from scratch)")
    ap.add_argument("--nwd-lambda", type=float, default=None, help="default 1.2 for variants with the NWD loss, 0 for baseline")
    ap.add_argument("--nwd-c", default="auto", help="'auto' = average GT box size of the training set, or a number (pixels)")
    ap.add_argument("--project", default="runs/train")
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    cfg = a.cfg or str(ROOT / f"ultralytics/cfg/models/egsa/egsa-yolo11s-{a.variant}.yaml")
    is_base = a.variant == "baseline" and a.cfg is None
    nwd_l = a.nwd_lambda if a.nwd_lambda is not None else (0.0 if is_base else 1.2)
    nwd_c = average_box_size(a.data) if (a.nwd_c == "auto" and nwd_l > 0) else (float(a.nwd_c) if a.nwd_c != "auto" else 12.8)
    if nwd_l > 0:
        print(f"[EGSA] NWD loss: lambda={nwd_l}  C={nwd_c:.2f}px")
    model = YOLO(cfg, task="detect")
    if a.weights:
        model.load(a.weights)
    model.train(
        data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, device=a.device, workers=a.workers, seed=a.seed,
        deterministic=True, optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=5e-4,
        pretrained=bool(a.weights), nwd_lambda=nwd_l, nwd_c=nwd_c, project=str(Path(a.project).resolve()),
        name=a.name or f"{a.variant}_s{a.seed}", exist_ok=a.resume, resume=a.resume, plots=True, val=True, patience=0,
    )


if __name__ == "__main__":
    main()
