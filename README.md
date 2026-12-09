<div align="center">

# 🚁 EGSA-YOLO

### Edge-Guided High-Resolution Feature Fusion for Small Object Detection in UAV Imagery

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.226-00B4D8)](https://github.com/ultralytics/ultralytics)
[![Dataset](https://img.shields.io/badge/Dataset-VisDrone2019--DET-success)](https://github.com/VisDrone/VisDrone-Dataset)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue)](LICENSE)

<img src="assets/architecture.png" width="88%" alt="EGSA-YOLO architecture">

</div>

---

## 📖 Overview

**EGSA-YOLO** is a lightweight detector for tiny objects in UAV images, built on **YOLO11s**. It keeps the stride-4 (P2) level that carries most of the tiny-object evidence, drops the P5 branch, and adds edge-aware feature aggregation and an edge-guided detection head. This repository does **not** copy Ultralytics: you install the official package and apply a small, reversible patch (`patch_ultralytics.py`) that adds the EGSA-YOLO modules.

> 📄 *EGSA-YOLO: Edge-Guided High-Resolution Feature Fusion for Small Object Detection in UAV Imagery*, Sensors (MDPI), under review.

## ✨ Key Features

| Component | What it does |
|---|---|
| 🧩 **CSEAM** — Cross-Scale Edge Aggregation Module | Adaptive-pooling branches (3, 6, 9, 12), two 1×1 convolutions and an edge enhancer `f + σ(Conv1×1(f − AvgPool3×3(f)))`; replaces the bottleneck inside `C3k2` |
| 🌐 **GLSA** — Global-to-Local Spatial Aggregation (adapted from DuAT) | Splits channels into a global and a local spatial-attention path; applied after the stride-4, stride-8 and deepest backbone stages |
| 🔭 **High-resolution P2–P4 neck** | Adds the stride-4 level, removes the P5 detection branch (the SPPF / C2PSA context encoder is kept) |
| 🎯 **EGSA-Head** | Shared Conv-GroupNorm towers over P2–P4 with a single-channel edge gate on the class score |
| 📐 **Hybrid box loss** | `L_box = 1.2 · L_NWD + L_CIoU` (Normalized Wasserstein Distance + CIoU); DFL, assignment and other gains as in YOLO11 |

<details>
<summary>Module figures</summary>

<p align="center">
  <img src="assets/cseam.jpg" height="260" alt="CSEAM">
  <img src="assets/glsa.jpg" height="260" alt="GLSA">
  <img src="assets/egsa_head.png" height="260" alt="EGSA-Head">
</p>

</details>

## 📁 Repository Structure

```
EGSA-YOLO/
├── egsa_yolo/
│   └── egsa.py                  # CSEAM, GLSA, C3k2_CSEAM, EGSADetect (the only new model code)
├── configs/
│   ├── egsa-yolo11s-full.yaml       # EGSA-YOLO
│   └── egsa-yolo11s-baseline.yaml   # YOLO11s with the same recipe (for comparison)
├── data/visdrone.yaml           # dataset paths and class names
├── patch_ultralytics.py         # installs the modules into Ultralytics 8.4.226 (idempotent, reversible)
├── train.py  val.py  predict.py # training / evaluation / inference
├── benchmark.py  flops.py       # latency protocol and GFLOPs counter
├── tools/                       # prepare_visdrone.py, eval_size.py, model_summary.py
├── tests/smoke_test.py          # CPU sanity check, no dataset needed
├── datasets/                    # put the converted VisDrone here (see Data)
├── logs/                        # training / evaluation logs of the released checkpoints
├── weights/                     # released checkpoints (see Checkpoints)
├── assets/                      # figures
├── requirements.txt  LICENSE  CITATION.cff
```

## ⚙️ Installation

**1. Get the code and create an environment**
```bash
git clone https://github.com/Li-Zhaokai99/EGSA-YOLO.git
cd EGSA-YOLO
conda create -n egsa python=3.11 -y && conda activate egsa
# install PyTorch first (CUDA build recommended): https://pytorch.org/get-started/locally/
```

**2. Install Ultralytics (pinned) and the requirements**
```bash
pip install -r requirements.txt        # installs ultralytics==8.4.226
```

**3. Patch Ultralytics → EGSA-YOLO**
```bash
python patch_ultralytics.py
python patch_ultralytics.py --check    # prints "patched"
```
The script edits the *installed* package only. Run from the repository root; run it again after re-installing or upgrading Ultralytics. `--revert` restores the original files (they are saved once as `*.orig`).

<details>
<summary>What the patch changes (so you can also do it by hand)</summary>

| File in `site-packages/ultralytics/` | Change |
|---|---|
| `nn/modules/egsa.py` (new) | copy of `egsa_yolo/egsa.py` |
| `cfg/models/egsa/*.yaml` (new) | copy of `configs/*.yaml` |
| `nn/modules/__init__.py` | `from .egsa import CSEAM, GLSA, C3k2_CSEAM, EGSADetect` and the four names in `__all__` |
| `nn/tasks.py` | import the modules; `C3k2_CSEAM` handled like `C3k2` in `parse_model`; `GLSA` keeps the channel count; `EGSADetect` handled like `Detect` |
| `utils/loss.py` | `BboxLoss` gets `nwd_lambda`, `nwd_c` and the extra NWD term (active only when `nwd_lambda > 0`) |
| `cfg/__init__.py`, `cfg/default.yaml` | two new training arguments: `nwd_lambda` (default 0) and `nwd_c` (default 12.8) |

With `nwd_lambda = 0` the loss is the stock Ultralytics loss, so the patch does not change other models.
The checkpoints store class paths such as `ultralytics.nn.modules.egsa.EGSADetect`, which is why the module is installed inside the package.
</details>

**4. Check the installation** (CPU, about one minute, no dataset needed)
```bash
python tests/smoke_test.py
```

**Example usage**
```python
from ultralytics import YOLO

model = YOLO("weights/egsa-yolo11s_second-best.pt")
model.predict("image.jpg", imgsz=640, conf=0.25, save=True)
```

## 🗂️ Data

1. Download **VisDrone2019-DET** train, val and test-dev from the official [VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset) and place the three folders in one directory.
2. Convert to YOLO format (class ids 0–9 in the standard VisDrone order; ignored regions and "others" are dropped):
```bash
python tools/prepare_visdrone.py --src /path/to/VisDrone --out datasets/VisDrone
```
This writes `datasets/VisDrone/` and updates `data/visdrone.yaml` (6471 train / 548 val / 1610 test-dev images).

**Cross-dataset test:** [UAVDT](https://sites.google.com/view/grli-uavdt/) (map car/van → car, truck → truck, bus → bus).

## 🔧 Configurations

| Config | Model | Params (M) | GFLOPs | Box loss |
|---|---|---|---|---|
| `configs/egsa-yolo11s-full.yaml` | EGSA-YOLO | 7.62 | 35.1 | NWD + CIoU (`--nwd-lambda 1.2`, `C` = mean GT box size) |
| `configs/egsa-yolo11s-baseline.yaml` | YOLO11s (same recipe) | 9.43 | 21.3 | CIoU |

Params and GFLOPs are counted by `flops.py` (2 × multiply-accumulates at 640×640).

## 🏋️ Training and Evaluation

```bash
# EGSA-YOLO — SGD, lr0 0.01, momentum 0.937, weight decay 5e-4, lrf 0.01, 100 epochs, batch 8, 640×640, from scratch
python train.py --data data/visdrone.yaml --seed 0

# YOLO11s baseline, identical recipe (CIoU only)
python train.py --data data/visdrone.yaml --variant baseline --seed 0

# Evaluate (P, R, mAP50, mAP50-95, per-class AP, params, GFLOPs) on val or test-dev
python val.py --weights weights/egsa-yolo11s_second-best.pt --data data/visdrone.yaml --split val

# AP by object size, latency, layer summary
python tools/eval_size.py --weights weights/egsa-yolo11s_second-best.pt --data data/visdrone.yaml --split val
python benchmark.py --weights weights/egsa-yolo11s_second-best.pt weights/yolo11s-baseline_best.pt
python tools/model_summary.py
```
`benchmark.py` fixes the speed protocol (batch 1, 640×640, 50 warm-up + 300 timed iterations, GPU synchronisation; model-only and end-to-end latency). Run every model on the same machine.

## 📦 Checkpoints

| File | Model | Selection |
|---|---|---|
| `weights/egsa-yolo11s_second-best.pt` | EGSA-YOLO | second-best of five seeds (validation mAP@50:95) |
| `weights/yolo11s-baseline_best.pt` | YOLO11s baseline | best of five seeds |

🔒 **Release status:** the best EGSA-YOLO checkpoint will be released after the paper is accepted. SHA-256 sums are in [`weights/README.md`](weights/README.md).

**Measured with `val.py`** (VisDrone2019-DET, 640×640, conf 0.001, NMS IoU 0.7; from `logs/`):

| Model | Val P / R (%) | Val mAP@50 / mAP@50:95 (%) | Test-dev mAP@50 / mAP@50:95 (%) |
|---|---|---|---|
| YOLO11s baseline | 47.4 / 37.5 | 35.5 / 20.6 | 30.0 / 16.7 |
| EGSA-YOLO (second-best) | 51.6 / 41.0 | 40.4 / 23.9 | 33.8 / 19.3 |

Five-seed means and standard deviations: `logs/ablation_summary.csv`, `logs/eval_summary.csv`. These are the numbers obtained with the code and checkpoints in this repository.

## 🔍 Implementation details not fixed by the paper

* CSEAM replaces the bottleneck in all backbone `C3k2` units (the neck keeps plain `C3k2`); GLSA follows the backbone stages at stride 4, stride 8 and the SPPF + C2PSA output.
* Edge enhancer: 3×3 average pooling (stride 1, padding 1) and a 1×1 convolution with bias. The head gate is one channel shared by all classes, has no separate supervision, and is used in training and inference.
* EGSA-Head: per-level 1×1 projection to 64 channels, two shared 3×3 Conv-GroupNorm (16 groups)-SiLU layers per branch.
* NWD: `C` is the mean box size of the training set (36.4 px for VisDrone2019 train, computed by `train.py`); `1e-7` under the square root; normalised by the sum of the target scores.
* Training from scratch with Ultralytics default augmentation (mosaic off for the last 10 epochs).

## 🙏 Acknowledgements

Built on [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO11). GLSA is adapted from DuAT (Tang et al.); the NWD loss follows Wang et al., *A Normalized Gaussian Wasserstein Distance for Tiny Object Detection*. Data: [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) and [UAVDT](https://sites.google.com/view/grli-uavdt/).

## 📝 Citation

```bibtex
@article{zhang2026egsayolo,
  title   = {EGSA-YOLO: Edge-Guided High-Resolution Feature Fusion for Small Object Detection in UAV Imagery},
  author  = {Zhang, Jian and Lei, Bin and Li, Zhaokai and Jiao, Chun and Tang, Ming and Dai, Chuan},
  journal = {Sensors},
  year    = {2026},
  note    = {Under review}
}
```
Please also cite Ultralytics. A `CITATION.cff` file is provided.

## 📜 License

[AGPL-3.0](LICENSE), inherited from Ultralytics: the patched modules are derived from Ultralytics code. This repository contains only the added files and the patch script; Ultralytics itself is installed from PyPI. This is not legal advice.
