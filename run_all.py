"""Run the whole experiment plan in priority order (resumable: finished runs are skipped).

  python run_all.py --data datasets/VisDrone/data.yaml --stage 1      # baseline + full, seed 0
  python run_all.py --data datasets/VisDrone/data.yaml --stage 2      # incremental ablation, seed 0
  python run_all.py --data datasets/VisDrone/data.yaml --stage 3      # extra seeds 1-4 for baseline & full (mean/std)
  python run_all.py --data datasets/VisDrone/data.yaml --stage 6      # sensitivity (Table 7): grids {6}, {3,6,9}, no edge residual, lambda 2.4 (seed 0)
  python run_all.py --data datasets/VisDrone/data.yaml --stage 7      # optional: lambda 0.6
  python run_all.py --data datasets/VisDrone/data.yaml --stage 5      # test-dev + size-wise/per-class AP of baseline & full (all seeds)
Add --epochs N for a shorter schedule (the paper protocol is 100). Everything goes to runs/ablation/<variant>_s<seed>.
After the stages:  python run_ablation.py --aggregate-only
"""
import argparse
import subprocess
import sys

STAGES = {
    1: (["baseline", "full"], [0]),
    # incremental ablation, seed 0: baseline -> +CSEAM -> +GLSA -> +P2 neck -> +EGSA-Head -> +NWD loss (= full)
    2: (["cseam", "cseam-glsa", "cseam-glsa-p2", "full-nonwd"], [0]),
    3: (["baseline", "full"], [1, 2, 3, 4]),                      # 5 seeds for the main comparison (mean/std)
    6: (["full-grid6", "full-grid369", "full-noresid", "full-lam2.4"], [0]),  # sensitivity study, Table 7
    7: (["full-lam0.6"], [0]),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stage", type=int, nargs="+", default=[1])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    for st in a.stage:
        if st == 5:  # evaluation only: needs finished baseline/full runs; skips unfinished ones; safe to repeat
            subprocess.run([sys.executable, "tools/eval_runs.py", "--data", a.data, "--device", a.device], check=True)
            continue
        v, s = STAGES[st]
        subprocess.run([sys.executable, "run_ablation.py", "--data", a.data, "--variants", *v, "--seeds", *map(str, s),
                        "--epochs", str(a.epochs), "--device", a.device], check=True)
