# -*- coding: utf-8 -*-
"""v5：卷积前端 + Mamba 深层 + SFCN 年龄分桶头。

    输入 (B,1,121,145,121)
        │
    HybridEncoder
        ├─ Conv 3×3 /s2  1→32      → (B,32, 61,73,61)
        ├─ Conv 3×3 /s2  32→64     → (B,64, 30,36,30)
        ├─ GSC + Mamba×2 → 96      → (B,96, 30,36,30)
        ├─ Down + GSC + Mamba×2 → 128 → (B,128,15,18,15)
        └─ Down + GSC + Mamba×2 → 192 → (B,192, 7, 9, 7)
        │
    AdaptiveAvgPool3d(1) → (B,192)
        │
    Dropout(0.5) → Conv3d(192,84,1)
        │
    log_softmax → (B,84) → 期望解码 → 年龄

与 v1 的差别：卷积前端代替了 7×7 大核 stem，Mamba 从 30³ 开始。
GSC / MambaLayer / MlpChannel 三个模块完全沿用官方实现。
"""
from __future__ import annotations

import torch.nn as nn

from models.head import SFCNHead
from models.hybrid_encoder import HybridEncoder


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
            in_chans=in_chans,
            conv_dims=conv_dims,
            mamba_dims=mamba_dims,
            depths=depths,
            vol_shape=vol_shape,
            num_slices_list=num_slices_list,
        )
        self.head = SFCNHead(in_dim=int(mamba_dims[-1]), n_bins=n_bins, dropout=dropout)

    @property
    def num_slices_list(self):
        return self.encoder.num_slices_list

    def forward(self, x):
        outs = self.encoder(x)          # 单尺度：(B, 192, 7, 9, 7)
        return self.head(outs[-1])
