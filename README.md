# EGSA-YOLO

Code, configurations, logs and checkpoints for **EGSA-YOLO: Edge-Guided High-Resolution Feature Fusion for Small Object
Detection in UAV Imagery** (YOLO11s-based; vendored Ultralytics 8.4.226, AGPL-3.0).

| Component | File | Summary |
|---|---|---|
| **CSEAM** (Cross-Scale Edge Aggregation Module) | `ultralytics/nn/modules/egsa.py` | adaptive-pooling branches (3, 6, 9, 12), two 1x1 convolutions, edge enhancer `f + sigmoid(Conv1x1(f - AvgPool3x3(f)))`, bilinear up-sampling, concat, 3x3 convolution; replaces the bottleneck inside `C3k2` |
| **GLSA** (Global-to-Local Spatial Aggregation, adapted from DuAT) | same file | channel split into a global and a local spatial-attention path; applied after the stride-4, stride-8 and deepest backbone stages |
| **P2-P4 neck** | `ultralytics/cfg/models/egsa/*.yaml` | stride-4 level added, P5 detection branch removed (the SPPF/C2PSA context encoder is kept) |
| **EGSA-Head** | `EGSADetect` in `egsa.py` | shared 3x3 Conv-GroupNorm towers over P2-P4, single-channel edge gate that multiplies the class score, BCE on the gated score |
| **Hybrid box loss** | `ultralytics/utils/loss.py` | `L_box = 1.2 * L_NWD + L_CIoU`; DFL, assignment and other loss weights as in YOLO11 |

## Install

```bash
conda create -n egsa python=3.11 -y && conda activate egsa
# install PyTorch with CUDA first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
python tests/smoke_test.py      # builds both models, checks shapes, runs the loss; CPU is enough (about 1 minute)
```
Run everything from the repository root. The vendored `ultralytics/` folder is imported directly: do not `pip install ultralytics` into the same environment.

## Checkpoints

`weights/` contains the second-best EGSA-YOLO checkpoint (second-best of five seeds by validation mAP@50:95) and the best YOLO11s baseline checkpoint.
The best EGSA-YOLO checkpoint will be released after acceptance of the paper. See [`weights/README.md`](weights/README.md).

Evaluation of the released checkpoints with `val.py` (VisDrone2019-DET, 640x640, confidence 0.001, NMS IoU 0.7), from `logs/`:

| Model | Params (M) | GFLOPs | Val P / R (%) | Val mAP@50 / mAP@50:95 (%) | Test-dev mAP@50 / mAP@50:95 (%) |
|---|---|---|---|---|---|
| YOLO11s baseline (`yolo11s-baseline_best.pt`) | 9.43 | 21.3 | 47.4 / 37.5 | 35.5 / 20.6 | 30.0 / 16.7 |
| EGSA-YOLO (`egsa-yolo11s_second-best.pt`) | 7.62 | 35.1 | 51.6 / 41.0 | 40.4 / 23.9 | 33.8 / 19.3 |

Mean over the five seeds of each model: `logs/ablation_summary.csv` and `logs/eval_summary.csv`.

## Data

Download VisDrone2019-DET-train, -val and -test-dev from the official [VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset), put the three folders in one directory, then
```bash
python tools/prepare_visdrone.py --src /path/to/VisDrone --out datasets/VisDrone
```
This writes YOLO labels (class ids 0-9 in the standard VisDrone order; ignored regions and "others" are dropped) and `datasets/VisDrone/data.yaml`.
UAVDT (cross-dataset test): <https://sites.google.com/view/grli-uavdt/>; map car/van to car, truck to truck, bus to bus.

## Train and evaluate

```bash
# EGSA-YOLO: SGD, lr0 0.01, momentum 0.937, weight decay 5e-4, lrf 0.01, 100 epochs, batch 8, 640x640, from scratch, seed 0
python train.py --data datasets/VisDrone/data.yaml
# YOLO11s baseline with the identical recipe (CIoU only)
python train.py --data datasets/VisDrone/data.yaml --variant baseline
# evaluation (val or test-dev): P, R, mAP, per-class AP, parameters, GFLOPs
python val.py --weights weights/egsa-yolo11s_second-best.pt --data datasets/VisDrone/data.yaml --split val
```

## Size-wise AP, speed, model summary

```bash
python tools/eval_size.py --weights weights/egsa-yolo11s_second-best.pt --data datasets/VisDrone/data.yaml --split val   # AP by object size and per class
python benchmark.py --weights weights/egsa-yolo11s_second-best.pt weights/yolo11s-baseline_best.pt                      # latency / FPS
python tools/model_summary.py                                                                                         # layer-by-layer summary
```
`benchmark.py` fixes the speed protocol (batch size 1, 640x640, 50 warm-up and 300 timed iterations, GPU synchronization; model-only and end-to-end latency); run it for every model on the same machine.

## Repository layout

```
train.py  val.py  benchmark.py  flops.py
tools/        data preparation, size-wise AP, model summary
tests/        smoke test (no dataset needed)
datasets/     place of the converted dataset (see Data)
logs/         training and evaluation logs of the released checkpoints
weights/      released checkpoints
ultralytics/  vendored Ultralytics 8.4.226 with the EGSA modules and the two model YAMLs
```

## Implementation details that the paper does not fix
* CSEAM replaces the bottleneck in all backbone `C3k2` units (the neck keeps plain `C3k2`); GLSA follows the backbone stages at stride 4, stride 8 and the SPPF + C2PSA output.
* The edge enhancer uses average pooling (3x3, stride 1, padding 1) and a 1x1 convolution with bias; the head gate is a single-channel map shared by all classes, has no separate supervision, and the gated score is used in training and inference (BCE on its logit).
* EGSA-Head: per-level 1x1 projection to 64 channels, two shared 3x3 Conv-GroupNorm (16 groups)-SiLU layers per branch.
* NWD: `C` is the mean box size of the training set (36.4 px for VisDrone2019 train), computed by `train.py`; `1e-7` under the square root; normalized by the sum of the target scores; `L_box = 1.2 * L_NWD + L_CIoU`.
* From scratch, Ultralytics default augmentation (mosaic off for the last 10 epochs).
* GFLOPs: 2 x multiply-accumulates of Conv2d/Linear layers at 640x640 (`flops.py`).

## License and citation
AGPL-3.0, inherited from Ultralytics (see `LICENSE`). If you use this code, please cite the paper (`CITATION.cff`) and Ultralytics.
