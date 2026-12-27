# -*- coding: utf-8 -*-
"""v10：v6 + 池化前压缩对照。

与 v7 的唯一差别是分类头的 Dropout 从 0.5 降到 0.2：
    v7  = 64 维瓶颈 + Dropout 0.5   → 训练集 MAE 3.19，欠拟合
    v10 = 64 维瓶颈 + Dropout 0.2   → 检验"压缩 + 低 dropout"能否学动

其余结构与 v6 相同（混合编码器 + 对比度增强）。
"""
from __future__ import annotations

import torch.nn as nn

from models.head import SFCNHead
from models.hybrid_encoder import HybridEncoder


class FeatureBottleneck(nn.Module):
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
        neck_dim=64,
    ):
        super().__init__()
        self.encoder = HybridEncoder(
            in_chans=in_chans, conv_dims=conv_dims, mamba_dims=mamba_dims,
            depths=depths, vol_shape=vol_shape, num_slices_list=num_slices_list,
        )
        self.neck = FeatureBottleneck(int(mamba_dims[-1]), int(neck_dim))
        self.head = SFCNHead(in_dim=int(neck_dim), n_bins=n_bins, dropout=0.2)

    @property
    def num_slices_list(self):
        return self.encoder.num_slices_list

    def forward(self, x):
        feat = self.encoder(x)[-1]        # (B,192,7,9,7)
        feat = self.neck(feat)            # (B,64,7,9,7)
        return self.head(feat)            # (B,84)
