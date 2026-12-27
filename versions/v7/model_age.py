# -*- coding: utf-8 -*-
"""v7：混合编码器 + 池化前的特征压缩（信息瓶颈）。

    输入 (B,1,121,145,121)
        │
    HybridEncoder
        ├─ Conv 3×3 /s2  1→32      → (B,32, 61,73,61)
        ├─ Conv 3×3 /s2  32→64     → (B,64, 30,36,30)
        ├─ GSC + Mamba×2 → 96      → (B,96, 30,36,30)
        ├─ Down + GSC + Mamba×2 → 128 → (B,128,15,18,15)
        └─ Down + GSC + Mamba×2 → 192 → (B,192, 7, 9, 7)
        │
    FeatureBottleneck          ← v7 新增
        Conv3d(192→64, 1×1) + InstanceNorm + GELU → (B,64, 7, 9, 7)
        │
    AdaptiveAvgPool3d(1) → (B,64)
        │
    Dropout(0.5) → Conv3d(64,84,1) → log_softmax → 期望解码

与 v5 的唯一差别：池化前先把 192 维压到 64 维（NECK_DIM）。
与 SFCN 第 6 个块的做法一致（Conv1×1 256→64 后再全局池化）。
"""
from __future__ import annotations

import torch.nn as nn

from config import NECK_DIM
from models.head import SFCNHead
from models.hybrid_encoder import HybridEncoder


class FeatureBottleneck(nn.Module):
    """池化前的 1×1 卷积瓶颈：压缩通道、不改空间尺寸。"""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_dim, out_dim, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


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
        neck_dim=NECK_DIM,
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
        feat_dim = int(mamba_dims[-1])
        if neck_dim:
            self.neck = FeatureBottleneck(feat_dim, int(neck_dim))
            feat_dim = int(neck_dim)
        else:
            self.neck = None

        self.head = SFCNHead(in_dim=feat_dim, n_bins=n_bins, dropout=dropout)

    @property
    def num_slices_list(self):
        return self.encoder.num_slices_list

    def forward(self, x):
        feat = self.encoder(x)[-1]        # (B,192,7,9,7)
        if self.neck is not None:
            feat = self.neck(feat)        # (B,64,7,9,7)
        return self.head(feat)            # (B,84)
