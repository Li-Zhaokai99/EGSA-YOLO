"""Failure analysis on VisDrone val: miss rate by object group and size, and the cause of each miss.
  python tools/failure_analysis.py --data datasets/VisDrone/data.yaml --seeds 0 1 2 3 4
Writes runs/ablation/failure_analysis.json (mean over seeds) and prints the table values.
Cause of a missed GT box (operating threshold 0.25):
  detected     : same-class prediction, score>=0.25, IoU>=0.5
  localization : same-class prediction, score>=0.25, 0.1<=IoU<0.5   (box found but misaligned)
  low score    : same-class prediction, IoU>=0.5, score<0.25        (background confusion)
  vanished     : no same-class prediction with IoU>=0.1 at any score
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from eval_size import build_gt, predict

GROUPS = {"pedestrians": [0, 1], "two-wheelers": [2, 9], "cars": [3, 4], "heavy": [5, 8], "tricycles": [6, 7]}
SIZES = {"tiny": (0, 16**2), "small": (16**2, 32**2), "medium": (32**2, 96**2)}
OP = 0.25

def iou_mat(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]; bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2][:, None] * a[:, 3][:, None] + (b[:, 2] * b[:, 3])[None] - inter + 1e-9)

def classify(gt, preds):
    by_img = {}
    for p in preds: by_img.setdefault(p["image_id"], []).append(p)
    res = []
    for g in gt["annotations"]:
        P = [p for p in by_img.get(g["image_id"], []) if p["category_id"] == g["category_id"]]
        st = "vanished"
        if P:
            iou = iou_mat([g["bbox"]], [p["bbox"] for p in P])[0]; sc = np.array([p["score"] for p in P])
            if ((iou >= .5) & (sc >= OP)).any(): st = "detected"
            elif ((iou >= .1) & (iou < .5) & (sc >= OP)).any(): st = "localization"
            elif ((iou >= .5) & (sc < OP)).any(): st = "low score"
            elif (iou >= .1).any(): st = "localization"
        res.append((g["category_id"], g["area"], st))
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="0"); ap.add_argument("--split", default="val")
    a = ap.parse_args()
    gt = build_gt(a.data, a.split); runs = []
    for s in a.seeds:
        w = f"runs/ablation/full_s{s}/weights/best.pt"
        runs.append(classify(gt, predict(w, gt, a.data, a.split, device=a.device)))
        print("seed", s, "done", flush=True)
    out = {"miss_rate": {}, "cause_share": {}, "n_gt": {}}
    for gname, ids in GROUPS.items():
        for sname, (lo, hi) in SIZES.items():
            mr = []
            for r in runs:
                x = [st for c, ar, st in r if c in ids and lo <= ar < hi]
                if x: mr.append(100 * np.mean([t != "detected" for t in x])); n = len(x)
            out["miss_rate"][f"{gname}/{sname}"] = float(np.mean(mr)) if mr else None; out["n_gt"][f"{gname}/{sname}"] = n if mr else 0
        cs = {}
        for cause in ("localization", "low score", "vanished"):
            v = []
            for r in runs:
                m = [st for c, ar, st in r if c in ids and ar < 96**2 and st != "detected"]
                if m: v.append(100 * np.mean([t == cause for t in m]))
            cs[cause] = float(np.mean(v)) if v else None
        out["cause_share"][gname] = cs
    Path("runs/ablation/failure_analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
