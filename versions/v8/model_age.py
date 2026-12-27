# -*- coding: utf-8 -*-
"""v8：v6 + 三路多尺度拼接。

    输入 (B,1,121,145,121)
        │
    HybridEncoder
        ├─ Conv 3×3 ×2 → (B,64, 30,36,30)   ── Conv1×1 → 32  ┐
        ├─ GSC + Mamba×2 → (B,96, 30,36,30) ── Conv1×1 → 48  ├ 拼接 = 272
        └─ Down + Mamba×2 + Down + Mamba×2 → (B,192, 7,9,7) ─┘
        │
    Conv1×1(272→272) 混合 → AdaptiveAvgPool3d(1) → Dropout(0.5) → Conv1×1(272→84)
        │
    log_softmax → (B,84) → 期望解码

与 v6 的唯一差别：分类头同时看到浅层（30³）和深层（7³）的特征。
浅层两路先用 1×1 卷积压缩，避免拼接维度过高。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from config import MS_CONV_DIM, MS_STAGE0_DIM
from models.head import SFCNHead
from models.hybrid_encoder import HybridEncoder


class MultiScaleFusion(nn.Module):
    """三路特征：各自全局池化 → 拼接 → 1×1 卷积混合。"""

    def __init__(self, conv_dim, stage0_dim, deep_dim, out_dim):
        super().__init__()
        self.reduce_conv = nn.Sequential(
            nn.Conv3d(conv_dim, MS_CONV_DIM, 1, bias=False),
            nn.InstanceNorm3d(MS_CONV_DIM), nn.GELU())
        self.reduce_s0 = nn.Sequential(
            nn.Conv3d(stage0_dim, MS_STAGE0_DIM, 1, bias=False),
            nn.InstanceNorm3d(MS_STAGE0_DIM), nn.GELU())
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fuse = nn.Sequential(
            nn.Conv3d(MS_CONV_DIM + MS_STAGE0_DIM + deep_dim, out_dim, 1, bias=False),
            nn.GELU())

    def forward(self, conv_feat, s0_feat, deep_feat):
        a = self.pool(self.reduce_conv(conv_feat))   # (B,32,1,1,1)
        b = self.pool(self.reduce_s0(s0_feat))       # (B,48,1,1,1)
        c = self.pool(deep_feat)                     # (B,192,1,1,1)
        return self.fuse(torch.cat([a, b, c], dim=1))  # (B,272,1,1,1)


class SegMambaAge(nn.Module):
    def __init__(
        self,
        in_chans: int = 1,
        n_bins: int = 84,
        conv_dims=(32, 64),
        mamba_dims=(96, 128, 192),
        depths=(2, 2, 2),
        vol_shape=(121, 145, 121),
        dropout: float = 0.5,
        num_slices_list=None,
    ):
        super().__init__()
        self.encoder = HybridEncoder(
            in_chans=in_chans, conv_dims=conv_dims, mamba_dims=mamba_dims,
            depths=depths, vol_shape=vol_shape, num_slices_list=num_slices_list,
        )
        fused = MS_CONV_DIM + MS_STAGE0_DIM + int(mamba_dims[-1])
        self.fusion = MultiScaleFusion(
            int(conv_dims[-1]), int(mamba_dims[0]), int(mamba_dims[-1]), fused)
        # SFCNHead 内部会再池化一次，输入已是 1³ 时为恒等
        self.head = SFCNHead(in_dim=fused, n_bins=n_bins, dropout=dropout)

    @property
    def num_slices_list(self):
        return self.encoder.num_slices_list

    def forward(self, x):
        conv_feat, outs = self.encoder(x)
        return self.head(self.fusion(conv_feat, outs[0], outs[-1]))
