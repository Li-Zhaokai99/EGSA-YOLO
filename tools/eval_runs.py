"""Stage 5: test-dev metrics (val.py --split test) and size-wise / per-class AP (tools/eval_size.py) for finished runs,
then mean/std over seeds -> runs/ablation/eval_summary.csv.

  python tools/eval_runs.py --data datasets/VisDrone/data.yaml                      # baseline + full, seeds 0-4
  python tools/eval_runs.py --data datasets/VisDrone/data.yaml --variants full --seeds 0 1
  python tools/eval_runs.py --aggregate-only
Resumable: a result file that already exists is not recomputed.
"""
import argparse
import csv
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "ablation"


def run(cmd):
    print(">>", " ".join(map(str, cmd)), flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], check=True, cwd=ROOT)


def aggregate():
    rows = []
    for v in sorted({p.name.rsplit("_s", 1)[0] for p in RUNS.glob("*_s*") if p.is_dir()}):
        files = sorted(RUNS.glob(f"{v}_s*"))
        for split, tag in (("test", "metrics_test.json"), ("val", "size_ap_val.json"), ("test", "size_ap_test.json")):
            vals = [json.loads((f / tag).read_text()) for f in files if (f / tag).exists()]
            if not vals:
                continue
            flat = []
            for d in vals:
                f1 = {}
                if tag.startswith("metrics"):
                    f1 = {k: 100 * d[k] for k in ("precision", "recall", "mAP50", "mAP50-95")}
                else:
                    for g in ("AP", "AP50"):
                        f1.update({f"{g}_{n}": x for n, x in d[g].items()})
                    f1.update({f"AP50_{n}": x for n, x in d["per_class_AP50"].items()})
                    f1.update({f"share_{n}": x for n, x in d["gt_share_pct"].items()})
                flat.append(f1)
            for k in flat[0]:
                xs = [f[k] for f in flat]
                rows.append([v, tag.replace(".json", ""), k, len(xs), round(st.mean(xs), 2), round(st.pstdev(xs), 2) if len(xs) > 1 else ""])
    out = RUNS / "eval_summary.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["variant", "source", "metric", "n_runs", "mean", "std"]); w.writerows(rows)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/VisDrone/data.yaml")
    ap.add_argument("--variants", nargs="+", default=["baseline", "full"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="0")
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    if not a.aggregate_only:
        for v in a.variants:
            for s in a.seeds:
                d = RUNS / f"{v}_s{s}"
                w = d / "weights" / "best.pt"
                if not w.exists() or not (d / "metrics_val.json").exists():
                    print("skip (not finished):", d.name); continue
                if not (d / "metrics_test.json").exists():
                    run(["val.py", "--weights", w, "--data", a.data, "--split", "test", "--device", a.device])
                for sp in ("val", "test"):
                    if not (d / f"size_ap_{sp}.json").exists():
                        run(["tools/eval_size.py", "--weights", w, "--data", a.data, "--split", sp, "--device", a.device])
    aggregate()


if __name__ == "__main__":
    main()
