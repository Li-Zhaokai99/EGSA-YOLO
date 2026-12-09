"""Turn a stock Ultralytics 8.4.226 installation into EGSA-YOLO.

    pip install ultralytics==8.4.226
    python patch_ultralytics.py            # patch the installed package
    python patch_ultralytics.py --check    # only report whether it is patched
    python patch_ultralytics.py --path /path/to/ultralytics   # patch a specific folder (e.g. a git clone)

What it does (every step is idempotent, running it twice changes nothing):
  1. copies egsa_yolo/egsa.py            -> ultralytics/nn/modules/egsa.py   (CSEAM, GLSA, C3k2_CSEAM, EGSADetect)
  2. copies configs/*.yaml               -> ultralytics/cfg/models/egsa/
  3. nn/modules/__init__.py : exports the four new modules
  4. nn/tasks.py            : registers them in parse_model (C3k2_CSEAM like C3k2, GLSA channel-preserving, EGSADetect like Detect)
  5. utils/loss.py          : hybrid NWD + CIoU box loss (switched on by nwd_lambda > 0)
  6. cfg/__init__.py, cfg/default.yaml : two new training arguments, nwd_lambda and nwd_c
Original files are saved once as <file>.orig so that the patch can be undone with --revert.
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTED = "8.4.226"


def find_ultralytics() -> Path:
    spec = importlib.util.find_spec("ultralytics")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("ultralytics is not installed. Run:  pip install ultralytics==" + TESTED)
    return Path(list(spec.submodule_search_locations)[0])


def replace_once(text: str, old: str, new: str, name: str) -> str:
    if text.count(old) != 1:
        sys.exit(f"[patch] anchor for '{name}' not found exactly once (found {text.count(old)}). "
                 f"This script is written for ultralytics=={TESTED}.")
    return text.replace(old, new)


# --- the edits: (marker that shows the edit is already applied, [(anchor, replacement, name), ...]) -----------------
def edit_modules_init(t: str) -> str:
    if "from .egsa import" in t:
        return t
    t = replace_once(t, "from .head import (", "from .egsa import CSEAM, GLSA, C3k2_CSEAM, EGSADetect\nfrom .head import (", "modules import")
    return replace_once(t, "__all__ = (\n", '__all__ = (\n    "CSEAM",\n    "GLSA",\n    "C3k2_CSEAM",\n    "EGSADetect",\n', "modules __all__")


def edit_tasks(t: str) -> str:
    if "C3k2_CSEAM" in t:
        return t
    t = replace_once(t, "from ultralytics.nn.modules import (\n", "from ultralytics.nn.modules import (\n    CSEAM,\n    GLSA,\n    C3k2_CSEAM,\n    EGSADetect,\n", "tasks import")
    # C3k2_CSEAM is handled like C3k2 (both channel-scaling sets and the repeat-insertion set)
    n = t.count("            C3k2,\n")
    if n != 2:
        sys.exit(f"[patch] expected 2 'C3k2,' entries in parse_model, found {n}")
    t = t.replace("            C3k2,\n", "            C3k2,\n            C3k2_CSEAM,\n")
    t = replace_once(t, "        elif m is AIFI:\n", "        elif m is GLSA:  # channel-preserving attention block: GLSA(c)\n            c2 = ch[f]\n            args = [c2]\n        elif m is AIFI:\n", "GLSA branch")
    t = replace_once(t, "            {\n                Detect,\n", "            {\n                Detect,\n                EGSADetect,\n", "EGSADetect in head set")
    return replace_once(t, "if m in {Detect, YOLOEDetect,", "if m in {Detect, EGSADetect, YOLOEDetect,", "EGSADetect legacy flag")


LOSS_INIT_OLD = '''    def __init__(self, reg_max: int = 16):
        """Initialize the BboxLoss module; DFL is used when reg_max > 1, otherwise an L1 distance loss."""
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
'''
LOSS_INIT_NEW = '''    def __init__(self, reg_max: int = 16, nwd_lambda: float = 0.0, nwd_c: float = 12.8):
        """Initialize the BboxLoss module; DFL is used when reg_max > 1, otherwise an L1 distance loss.

        EGSA-YOLO: when nwd_lambda > 0 the box loss becomes  nwd_lambda * L_NWD + L_CIoU  (Normalized Wasserstein
        Distance, Wang et al. 2021; nwd_c is the normalising constant in pixels, normally the average GT box size).
        """
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        self.nwd_lambda = float(nwd_lambda)
        self.nwd_c = float(nwd_c)
'''
LOSS_FWD_OLD = (
    "        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)\n"
    "        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum\n"
)
LOSS_FWD_NEW = LOSS_FWD_OLD + '''        if self.nwd_lambda > 0:  # EGSA-YOLO hybrid box loss: lambda * L_NWD + L_CIoU
            pb, tb = pred_bboxes[fg_mask], target_bboxes[fg_mask]
            st = stride[fg_mask[1]]  # (n, 1): grid units -> pixels
            pc, tc = (pb[:, :2] + pb[:, 2:]) / 2 * st, (tb[:, :2] + tb[:, 2:]) / 2 * st
            pwh, twh = (pb[:, 2:] - pb[:, :2]) * st, (tb[:, 2:] - tb[:, :2]) * st
            w2 = ((pc - tc) ** 2).sum(-1) + ((pwh - twh) ** 2).sum(-1) / 4  # squared 2-Wasserstein distance
            nwd = torch.exp(-torch.sqrt(w2 + 1e-7) / self.nwd_c).unsqueeze(-1)
            loss_iou = loss_iou + self.nwd_lambda * ((1.0 - nwd) * weight).sum() / target_scores_sum
'''
LOSS_CALL_OLD = "        self.bbox_loss = BboxLoss(m.reg_max).to(device)\n"
LOSS_CALL_NEW = '''        self.bbox_loss = BboxLoss(
            m.reg_max, getattr(h, "nwd_lambda", 0.0), getattr(h, "nwd_c", 12.8)
        ).to(device)  # EGSA-YOLO: NWD+CIoU
'''


def edit_loss(t: str) -> str:
    if "nwd_lambda" in t:
        return t
    t = replace_once(t, LOSS_INIT_OLD, LOSS_INIT_NEW, "BboxLoss.__init__")
    t = replace_once(t, LOSS_FWD_OLD, LOSS_FWD_NEW, "BboxLoss.forward")
    return replace_once(t, LOSS_CALL_OLD, LOSS_CALL_NEW, "v8DetectionLoss bbox_loss")


def edit_cfg_init(t: str) -> str:
    if "nwd_lambda" in t:
        return t
    return replace_once(t, '        "dfl",\n', '        "dfl",\n        "nwd_lambda",\n        "nwd_c",\n', "cfg float args")


def edit_default_yaml(t: str) -> str:
    if "nwd_lambda" in t:
        return t
    anchor = "dfl: 1.5 #"
    new = ("nwd_lambda: 0.0 # (float) EGSA-YOLO: weight of the NWD box loss (0 = plain CIoU; paper uses 1.2)\n"
           "nwd_c: 12.8 # (float) EGSA-YOLO: NWD normalising constant in pixels (average GT box size of the dataset)\n")
    return replace_once(t, anchor, new + anchor, "default.yaml")


EDITS = {
    "nn/modules/__init__.py": edit_modules_init,
    "nn/tasks.py": edit_tasks,
    "utils/loss.py": edit_loss,
    "cfg/__init__.py": edit_cfg_init,
    "cfg/default.yaml": edit_default_yaml,
}


def installed_version(pkg: Path) -> str:
    for line in (pkg / "__init__.py").read_text().splitlines():
        if line.startswith("__version__"):
            return line.split("=")[1].strip().strip("\"'")
    return "unknown"


def is_patched(pkg: Path) -> bool:
    return (pkg / "nn/modules/egsa.py").exists() and all(
        marker in (pkg / f).read_text()
        for f, marker in [("nn/modules/__init__.py", "from .egsa import"), ("nn/tasks.py", "C3k2_CSEAM"),
                          ("utils/loss.py", "nwd_lambda"), ("cfg/__init__.py", "nwd_lambda"), ("cfg/default.yaml", "nwd_lambda")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", default=None, help="ultralytics package folder (default: the installed one)")
    ap.add_argument("--check", action="store_true", help="only report whether the package is patched")
    ap.add_argument("--revert", action="store_true", help="restore the original files saved as *.orig and remove the EGSA files")
    ap.add_argument("--force", action="store_true", help=f"patch even if the version is not {TESTED}")
    a = ap.parse_args()

    pkg = Path(a.path).resolve() if a.path else find_ultralytics()
    ver = installed_version(pkg)
    print(f"[patch] ultralytics {ver} at {pkg}")

    if a.check:
        print("[patch] patched" if is_patched(pkg) else "[patch] NOT patched")
        sys.exit(0 if is_patched(pkg) else 1)

    if a.revert:
        for rel in EDITS:
            orig = pkg / (rel + ".orig")
            if orig.exists():
                shutil.copy2(orig, pkg / rel)
                orig.unlink()
        (pkg / "nn/modules/egsa.py").unlink(missing_ok=True)
        shutil.rmtree(pkg / "cfg/models/egsa", ignore_errors=True)
        print("[patch] reverted")
        return

    if ver != TESTED and not a.force:
        sys.exit(f"[patch] this script is written for ultralytics=={TESTED} (found {ver}). "
                 f"Run  pip install ultralytics=={TESTED}  or pass --force at your own risk.")

    # 1-2: new files
    shutil.copy2(HERE / "egsa_yolo/egsa.py", pkg / "nn/modules/egsa.py")
    dst = pkg / "cfg/models/egsa"
    dst.mkdir(parents=True, exist_ok=True)
    for y in sorted((HERE / "configs").glob("*.yaml")):
        shutil.copy2(y, dst / y.name)
    # 3-6: edits to existing files
    planned = {rel: (f := pkg / rel, f.read_text(encoding="utf-8")) for rel in EDITS}
    results = {rel: EDITS[rel](old) for rel, (f, old) in planned.items()}  # all anchors are checked before anything is written
    for rel, (f, old) in planned.items():
        new = results[rel]
        if new != old:
            if not (pkg / (rel + ".orig")).exists():
                shutil.copy2(f, pkg / (rel + ".orig"))
            f.write_text(new, encoding="utf-8")
            print(f"[patch] edited  {rel}")
        else:
            print(f"[patch] already {rel}")
    print("[patch] done. Check with:  python tests/smoke_test.py")


if __name__ == "__main__":
    main()
