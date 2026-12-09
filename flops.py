"""GFLOPs helper: use the Ultralytics/thop counter when `ultralytics-thop` is installed, otherwise count Conv2d/Linear layers directly.
Both give FLOPs = 2 x multiply-accumulates for one image, so rows of a table must all use the same one (the script prints which)."""
import torch
import torch.nn as nn


def count_flops_direct(net, imgsz=640):
    total, hooks = [0], []

    def conv_hook(m, i, o):
        total[0] += 2 * o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, i, o):
        total[0] += 2 * o.numel() * m.in_features

    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    was = net.training
    net.eval()
    p = next(net.parameters())
    with torch.no_grad():
        net(torch.zeros(1, 3, imgsz, imgsz, device=p.device, dtype=p.dtype))
    net.train(was)
    for h in hooks:
        h.remove()
    return total[0] / 1e9


def gflops(net, imgsz=640):
    """Returns (GFLOPs, tool-name)."""
    try:
        from ultralytics.utils.torch_utils import get_flops

        g = float(get_flops(net, imgsz))
        if g > 0:
            return g, "thop"
    except Exception:
        pass
    return count_flops_direct(net, imgsz), "direct"
