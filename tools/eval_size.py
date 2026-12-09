"""COCO-style size-wise AP (tiny <16^2, small 16^2-32^2, medium 32^2-96^2, large >96^2 px, original resolution),
per-class AP@50 and the share of ground-truth boxes per size, with pycocotools.

  python tools/eval_size.py --weights runs/ablation/full_s0/weights/best.pt --data datasets/VisDrone/data.yaml --split val
Writes size_ap_<split>.json next to the run folder.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # use the repo's ultralytics (with egsa.py), not the installed one

import numpy as np
import yaml
from PIL import Image

SIZES = [("all", 0.0, 1e10), ("tiny", 0.0, 16.0**2), ("small", 16.0**2, 32.0**2), ("medium", 32.0**2, 96.0**2), ("large", 96.0**2, 1e10)]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def build_gt(data_yaml, split):
    cfg = yaml.safe_load(open(data_yaml, encoding="utf8"))
    root = Path(cfg["path"])
    img_dir = root / cfg[split]
    lbl_dir = root / cfg[split].replace("images", "labels")
    names = cfg["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    images, anns = [], []
    for i, p in enumerate(sorted(q for q in img_dir.iterdir() if q.suffix.lower() in IMG_EXT)):
        W, H = Image.open(p).size
        images.append({"id": i, "file_name": p.name, "width": W, "height": H})
        lf = lbl_dir / (p.stem + ".txt")
        if not lf.exists():
            continue
        for ln in lf.read_text().splitlines():
            v = ln.split()
            if len(v) < 5:
                continue
            c, cx, cy, w, h = int(v[0]), *map(float, v[1:5])
            bw, bh = w * W, h * H
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c, "bbox": [cx * W - bw / 2, cy * H - bh / 2, bw, bh],
                         "area": bw * bh, "iscrowd": 0})
    cats = [{"id": i, "name": n} for i, n in enumerate(names)]
    return {"images": images, "annotations": anns, "categories": cats}


def predict(weights, gt, data_yaml, split, device="0", imgsz=640, conf=0.001, iou=0.7, max_det=300, batch=8):
    from ultralytics import YOLO
    cfg = yaml.safe_load(open(data_yaml, encoding="utf8"))
    img_dir = Path(cfg["path"]) / cfg[split]
    id_of = {im["file_name"]: im["id"] for im in gt["images"]}
    paths = [str(img_dir / im["file_name"]) for im in gt["images"]]
    m = YOLO(weights)
    preds = []
    for i in range(0, len(paths), batch):  # explicit chunks: a list source is otherwise fed to the model as one huge batch
        for r in m.predict(source=paths[i:i + batch], imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, device=device, verbose=False):
            iid = id_of[Path(r.path).name]
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            xyxy, cf, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()
            for (x1, y1, x2, y2), s, c in zip(xyxy, cf, cl):
                preds.append({"image_id": iid, "category_id": int(c), "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
    return preds


def coco_size_eval(gt, preds):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    G = COCO()
    G.dataset = gt
    G.createIndex()
    if not preds:
        return None
    D = G.loadRes(preds)
    E = COCOeval(G, D, "bbox")
    E.params.areaRng = [[lo, hi] for _, lo, hi in SIZES]
    E.params.areaRngLbl = [n for n, _, _ in SIZES]
    E.params.maxDets = [1, 10, 300]
    E.evaluate(); E.accumulate()
    P = E.eval["precision"]  # [T, R, K, A, M]

    def mean(x):
        x = x[x > -1]
        return float(x.mean()) * 100 if x.size else float("nan")

    out = {"AP": {}, "AP50": {}, "per_class_AP50": {}, "gt_share_pct": {}}
    for a, (n, _, _) in enumerate(SIZES):
        out["AP"][n] = mean(P[:, :, :, a, -1])
        out["AP50"][n] = mean(P[0, :, :, a, -1])
    for k, c in enumerate(gt["categories"]):
        out["per_class_AP50"][c["name"]] = mean(P[0, :, k, 0, -1])
    areas = np.array([x["area"] for x in gt["annotations"]])
    for n, lo, hi in SIZES[1:]:
        out["gt_share_pct"][n] = float(((areas >= lo) & (areas < hi)).mean() * 100)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    gt = build_gt(a.data, a.split)
    preds = predict(a.weights, gt, a.data, a.split, device=a.device, batch=a.batch)
    res = coco_size_eval(gt, preds)
    res.update({"weights": a.weights, "split": a.split, "n_images": len(gt["images"]), "n_gt": len(gt["annotations"])})
    print(json.dumps(res, indent=2))
    (Path(a.weights).parent.parent / f"size_ap_{a.split}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
