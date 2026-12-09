"""Layer-by-layer summary of an EGSA-YOLO model (yaml or .pt), with output shapes, parameters and GFLOPs.

    python tools/model_summary.py                                   # full EGSA-YOLO
    python tools/model_summary.py --cfg ultralytics/cfg/models/egsa/egsa-yolo11s-baseline.yaml
    python tools/model_summary.py --weights runs/train/xxx/weights/best.pt
GFLOPs are counted here directly from the Conv2d/Linear layers (2 x MACs), so no extra package is needed.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn as nn
from flops import gflops
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="ultralytics/cfg/models/egsa/egsa-yolo11s-full.yaml")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    model = YOLO(a.weights if a.weights else a.cfg, task="detect")
    net = model.model.float().eval()
    seq = net.model
    rows = []
    shapes = {}

    def mk(i):
        def hook(m, inp, out):
            o = out[0] if isinstance(out, (list, tuple)) else out
            if isinstance(out, (list, tuple)) and not torch.is_tensor(o):
                o = None
            shapes[i] = tuple(o.shape[1:]) if torch.is_tensor(o) else "multi-scale"
            if isinstance(out, (list, tuple)) and all(torch.is_tensor(t) for t in out):
                shapes[i] = " + ".join(str(tuple(t.shape[1:])) for t in out)
        return hook

    hs = [m.register_forward_hook(mk(i)) for i, m in enumerate(seq)]
    # run in eval but make the detect head return its raw feature maps so every layer is visible
    with torch.no_grad():
        net(torch.zeros(1, 3, a.imgsz, a.imgsz))
    for h in hs:
        h.remove()
    print(f"{'idx':>3} {'from':>12} {'module':<18} {'params':>10}  output (C,H,W)")
    print("-" * 78)
    for i, m in enumerate(seq):
        p = sum(x.numel() for x in m.parameters())
        print(f"{i:>3} {str(m.f):>12} {type(m).__name__:<18} {p:>10,}  {shapes.get(i, '')}")
    n = sum(x.numel() for x in net.parameters())
    print("-" * 78)
    print(f"layers: {len(seq)}   params: {n:,} ({n/1e6:.2f} M)   GFLOPs @{a.imgsz}: {gflops(net, a.imgsz)[0]:.1f} ({gflops(net, a.imgsz)[1]})")
    det = seq[-1]
    print(f"head: {type(det).__name__}   strides: {[int(s) for s in det.stride]}   classes: {det.nc}")
    names = {type(m).__name__ for m in seq}
    for need in ("C3k2_CSEAM", "GLSA", "EGSADetect"):
        print(f"  {need:<12} {'present' if need in names else 'not in this variant'}")


if __name__ == "__main__":
    main()
