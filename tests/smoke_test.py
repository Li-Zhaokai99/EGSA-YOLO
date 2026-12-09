"""Fast CPU sanity check (no dataset needed):  python tests/smoke_test.py
Builds every variant, checks strides / output shapes, reports params+GFLOPs, and runs one forward+backward pass of the loss."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

cfgs = sorted(Path(__file__).resolve().parents[1].glob("ultralytics/cfg/models/egsa/egsa-yolo11s-*.yaml"))
assert cfgs, "model YAMLs are missing"
for f in cfgs:
    m = YOLO(str(f), task="detect")
    net = m.model
    n = sum(p.numel() for p in net.parameters()) / 1e6
    net.eval()
    with torch.no_grad():
        y = net(torch.zeros(1, 3, 640, 640))[0]
    assert y.shape[1] == 4 + 10, y.shape
    print(f"{f.stem:38s} params {n:6.2f}M  GFLOPs {get_flops(net, 640):5.1f}  strides {[int(s) for s in net.model[-1].stride]}  out {tuple(y.shape)}")

# loss: forward/backward with the hybrid NWD+CIoU loss on a fake batch
m = YOLO(str(cfgs[0].parent / "egsa-yolo11s-full.yaml"), task="detect")
net = m.model
net.args = type("H", (), {"box": 7.5, "cls": 0.5, "dfl": 1.5, "nwd_lambda": 1.2, "nwd_c": 12.8})()
net.train()
batch = {"img": torch.rand(2, 3, 320, 320), "batch_idx": torch.tensor([0.0, 0, 1]), "cls": torch.tensor([[3.0], [0], [4]]),
         "bboxes": torch.tensor([[0.5, 0.5, 0.05, 0.05], [0.2, 0.3, 0.03, 0.04], [0.7, 0.6, 0.1, 0.08]])}
loss, items = net.loss(batch)
loss.sum().backward()
print("loss OK:", items)
print("ALL OK")
