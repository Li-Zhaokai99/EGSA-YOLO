"""Speed benchmark with a fixed, documented protocol (answers the reviewers' FPS question).

Protocol: batch 1, imgsz 640, FP32 (or --half), 50 warm-up + 300 timed iterations on a fixed image, torch.cuda.synchronize()
around every timed call. Reports (a) model-only latency (forward pass) and (b) end-to-end latency (letterbox + forward + NMS).
Run it identically for every model (same machine, same power mode, nothing else running).

  python benchmark.py --weights runs/train/full_s0/weights/best.pt runs/train/baseline_s0/weights/best.pt
"""
import argparse
import time

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops


def bench(fn, n_warm=50, n=300, cuda=True):
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n):
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.mean(ts)), float(np.std(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    cuda = torch.cuda.is_available() and a.device != "cpu"
    dev = torch.device(f"cuda:{a.device}" if cuda else "cpu")
    img = (np.random.rand(a.imgsz, a.imgsz, 3) * 255).astype(np.uint8)
    print(f"device: {torch.cuda.get_device_name(dev) if cuda else 'cpu'} | torch {torch.__version__} | half={a.half}")
    print(f"{'model':45s} {'params(M)':>9s} {'GFLOPs':>7s} {'fwd ms':>14s} {'fwd FPS':>8s} {'e2e ms':>14s} {'e2e FPS':>8s}")
    for w in a.weights:
        y = YOLO(w)
        net = y.model.to(dev).eval().fuse() if hasattr(y.model, "fuse") else y.model.to(dev).eval()
        x = torch.zeros(1, 3, a.imgsz, a.imgsz, device=dev)
        if a.half and cuda:
            net, x = net.half(), x.half()
        with torch.inference_mode():
            f_m, f_s = bench(lambda: net(x), cuda=cuda)
        e_m, e_s = bench(lambda: y.predict(img, imgsz=a.imgsz, half=a.half and cuda, device=dev, verbose=False, conf=0.25), n_warm=20, n=100, cuda=cuda)
        p = sum(q.numel() for q in net.parameters()) / 1e6
        print(f"{w[-45:]:45s} {p:9.2f} {get_flops(net, a.imgsz):7.1f} {f_m:7.2f}±{f_s:4.2f} {1000 / f_m:8.1f} {e_m:7.2f}±{e_s:4.2f} {1000 / e_m:8.1f}")


if __name__ == "__main__":
    main()
