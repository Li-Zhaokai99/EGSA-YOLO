"""Evaluate a trained checkpoint: P, R, mAP50, mAP50-95, per-class AP, params, GFLOPs. Writes a JSON next to the weights.

  python val.py --weights runs/train/full_s0/weights/best.pt --data datasets/VisDrone/data.yaml --split val
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO
from flops import gflops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.001)
    a = ap.parse_args()
    m = YOLO(a.weights)
    r = m.val(data=a.data, split=a.split, imgsz=a.imgsz, batch=a.batch, device=a.device, conf=a.conf, plots=True)
    out = {
        "weights": a.weights, "split": a.split,
        "precision": float(r.box.mp), "recall": float(r.box.mr), "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
        "params_M": sum(p.numel() for p in m.model.parameters()) / 1e6, "GFLOPs": gflops(m.model, a.imgsz)[0],
        "per_class_AP50": {r.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap50)},
    }
    print(json.dumps(out, indent=2))
    (Path(a.weights).parent.parent / f"metrics_{a.split}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
