# EGSA-YOLO modules (AGPL-3.0, derived from Ultralytics)
"""EGSA-YOLO building blocks: CSEAM, GLSA, C3k2_CSEAM and the edge-guided shared head EGSADetect.

Design choices that the paper does not fix are listed in the README.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import C2f, DFL
from .conv import Conv
from .head import Detect

__all__ = ("CSEAM", "GLSA", "C3k2_CSEAM", "EGSADetect")


def _cseam_sizes():
    """Pooling grids of CSEAM; the sensitivity study overrides them with EGSA_CSEAM_SIZES="6" or "3,6,9" (default 3,6,9,12)."""
    v = os.environ.get("EGSA_CSEAM_SIZES")
    return tuple(int(x) for x in v.split(",")) if v else (3, 6, 9, 12)


class _EdgeGate(nn.Module):
    """Edge residual e = f - AvgPool3x3(f) and gated add-back  f~ = f + sigmoid(Conv1x1(e)).

    With EGSA_NO_EDGE_RESIDUAL=1 (sensitivity study) the residual is removed and the branch passes f unchanged.
    """

    enabled = True  # class default so that checkpoints saved before this option existed still load

    def __init__(self, c: int):
        super().__init__()
        self.enabled = os.environ.get("EGSA_NO_EDGE_RESIDUAL", "0") != "1"
        if self.enabled:
            self.pool = nn.AvgPool2d(3, stride=1, padding=1)
            self.gate = nn.Conv2d(c, c, 1)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return f
        e = f - self.pool(f)
        return f + torch.sigmoid(self.gate(e))


class CSEAM(nn.Module):
    """Cross-Scale Edge Aggregation Module (adapted from CSEPNet, Ding et al. 2022).

    Four adaptive-average-pooling branches (output sizes 3, 6, 9, 12) are each processed by two 1x1 convolutions with an
    edge-residual gate in between, bilinearly up-sampled, concatenated with the input projection and fused by a 3x3 conv.
    A residual connection is used when c1 == c2 and `shortcut` is True (so it can replace a Bottleneck).
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True, e: float = 0.5, sizes=None):
        super().__init__()
        c_ = max(int(c2 * e), 8)
        cb = max(c_ // 4, 8)  # branch width
        self.sizes = tuple(sizes) if sizes is not None else _cseam_sizes()
        self.cv1 = Conv(c1, c_, 1, 1)
        self.reduce = nn.ModuleList(Conv(c_, cb, 1, 1) for _ in self.sizes)  # first 1x1
        self.edge = nn.ModuleList(_EdgeGate(cb) for _ in self.sizes)  # edge residual + gated add-back
        self.expand = nn.ModuleList(Conv(cb, cb, 1, 1) for _ in self.sizes)  # second 1x1
        self.cv2 = Conv(c_ + cb * len(self.sizes), c2, 3, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        h, w = y.shape[-2:]
        outs = [y]
        for s, r, g, ex in zip(self.sizes, self.reduce, self.edge, self.expand):
            b = ex(g(r(F.adaptive_avg_pool2d(y, s))))
            outs.append(F.interpolate(b, size=(h, w), mode="bilinear", align_corners=False))
        out = self.cv2(torch.cat(outs, 1))
        return x + out if self.add else out


class C3k2_CSEAM(C2f):
    """C3k2 block whose inner Bottlenecks are replaced by CSEAM. Signature mirrors C3k2(c1, c2, n, ...)."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, e: float = 0.5, g: int = 1):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CSEAM(self.c, self.c, shortcut) for _ in range(n))


class GLSA(nn.Module):
    """Global-to-Local Spatial Aggregation (after DuAT, Tang et al. 2022).

    Channels are split in two halves: a Global Spatial Attention branch (softmax spatial attention pooling + MLP with
    LayerNorm/ReLU, GCNet-style) and a Local Spatial Attention branch (three pointwise-depthwise pairs and an attention
    map A_L). The halves are concatenated, fused by a 1x1 conv and added to the input.
    """

    def __init__(self, c: int):
        super().__init__()
        assert c % 2 == 0, "GLSA needs an even channel count"
        h = c // 2
        r = max(h // 2, 8)
        # --- GSA
        self.attn = nn.Conv2d(h, 1, 1)
        self.mlp = nn.Sequential(nn.Conv2d(h, r, 1), nn.LayerNorm([r, 1, 1]), nn.ReLU(inplace=True), nn.Conv2d(r, h, 1))
        # --- LSA: three pointwise->depthwise pairs (kernel 3/5/7 depthwise)
        self.pairs = nn.ModuleList(
            nn.Sequential(nn.Conv2d(h, h, 1), nn.Conv2d(h, h, k, 1, k // 2, groups=h)) for k in (3, 5, 7)
        )
        self.att_l = nn.Conv2d(h, h, 1)
        self.fuse = Conv(c, c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, 1)
        # global branch
        B, C, H, W = a.shape
        w = self.attn(a).view(B, 1, H * W).softmax(-1)  # (B,1,HW)
        ctx = torch.bmm(a.view(B, C, H * W), w.transpose(1, 2)).view(B, C, 1, 1)
        g = a + self.mlp(ctx)
        # local branch
        s = sum(p(b) for p in self.pairs)
        loc = b * torch.sigmoid(self.att_l(s)) + b
        return x + self.fuse(torch.cat([g, loc], 1))


class _Scale(nn.Module):
    def __init__(self, v: float = 1.0):
        super().__init__()
        self.s = nn.Parameter(torch.tensor(float(v)))

    def forward(self, x):
        return x * self.s


class EGSADetect(Detect):
    """Edge-Guided Shared-Aware head.

    * Per-level 1x1 projection to a common width, then **shared** 3x3 Conv+GroupNorm towers for box and class branches.
    * Edge gate M_i = sigmoid(Conv1x1(E_Pi)), E_Pi = P_i - AvgPool3x3(P_i); the class probability is multiplied by M_i and
      the loss is the BCE on the gated score (returned as logits so that Ultralytics' loss / inference code is unchanged).
    """

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch=()):
        nn.Module.__init__(self)
        self.nc, self.nl, self.reg_max = nc, len(ch), reg_max
        self.no = nc + reg_max * 4
        self.stride = torch.zeros(self.nl)
        c = max(ch[0], 64)
        c = min(c, 256)
        self.proj = nn.ModuleList(Conv(x, c, 1) for x in ch)
        gn = lambda: nn.GroupNorm(16 if c % 16 == 0 else 8, c)  # noqa: E731
        tower = lambda: nn.Sequential(  # noqa: E731
            nn.Conv2d(c, c, 3, 1, 1, bias=False), gn(), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1, bias=False), gn(), nn.SiLU()
        )
        self.box_tower, self.cls_tower = tower(), tower()  # shared across levels
        self.box_out = nn.Conv2d(c, 4 * reg_max, 1)
        self.cls_out = nn.Conv2d(c, nc, 1)
        self.scales = nn.ModuleList(_Scale(1.0) for _ in ch)
        self.cls_b = nn.Parameter(torch.zeros(self.nl))  # per-level class-logit offset (stride-dependent prior)
        self.edge_pool = nn.AvgPool2d(3, 1, 1)
        self.edge_gate = nn.ModuleList(nn.Conv2d(x, 1, 1) for x in ch)  # per level: channels differ
        self.dfl = nn.Identity() if reg_max <= 1 else DFL(reg_max)
        # placeholders so Ultralytics' generic Detect-aware code (fuse/transfer/stride init) keeps working
        self.cv2, self.cv3 = nn.ModuleList(), nn.ModuleList()

    @property
    def one2many(self):
        return {}

    @property
    def end2end(self):
        return False

    @end2end.setter
    def end2end(self, value):
        pass

    def forward_head(self, x, box_head=None, cls_head=None):
        bs = x[0].shape[0]
        boxes, scores = [], []
        for i, xi in enumerate(x):
            p = self.proj[i](xi)
            box = self.scales[i](self.box_out(self.box_tower(p)))
            logit = self.cls_out(self.cls_tower(p)) + self.cls_b[i]
            m = torch.sigmoid(self.edge_gate[i](xi - self.edge_pool(xi)))  # (B,1,H,W) edge gate on raw level features
            boxes.append(box.view(bs, 4 * self.reg_max, -1))
            scores.append(self._gate_logits(logit, m).view(bs, self.nc, -1))
        return {"boxes": torch.cat(boxes, -1), "scores": torch.cat(scores, -1), "feats": x}

    @staticmethod
    def _gate_logits(logit: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Return logit(sigmoid(logit) * m) computed stably in fp32 so BCEWithLogits sees the gated score."""
        l, m = logit.float(), m.float().clamp(1e-6, 1.0)
        logp = F.logsigmoid(l) + torch.log(m)  # log of gated probability
        logp = logp.clamp(max=-1e-6)
        return (logp - torch.log1p(-torch.exp(logp))).to(logit.dtype)

    def bias_init(self):
        self.box_out.bias.data[:] = 2.0
        self.cls_out.bias.data[: self.nc] = 0.0
        for i, s in enumerate(self.stride):  # same prior as Detect.bias_init, but per level
            self.cls_b.data[i] = math.log(5 / self.nc / (640 / float(s)) ** 2)
        for g in self.edge_gate:  # start with the gate (almost) open so training starts as plain YOLO
            g.bias.data[:] = 3.0
