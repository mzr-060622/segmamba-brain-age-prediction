# -*- coding: utf-8 -*-
"""SegMamba-Encoder + SFCN 年龄分桶头。

结构（自上而下）：

    输入 (B,1,121,145,121)
        │
    MambaEncoder            ← 复制自 segmamba.py L134-193，权重与原文一致
        ├─ outs[0] (B,48, 61,73,61)
        ├─ outs[1] (B,96, 30,36,30)
        ├─ outs[2] (B,192,15,18,15)
        └─ outs[3] (B,384, 7, 9, 7)   ← 默认取这一层
        │
    AdaptiveAvgPool3d(1) → (B,384)
        │
    Dropout(0.5) → Linear(384,84)
        │
    log_softmax → (B,84) 的全年龄分布
        │
    predict_age: 对桶中心取期望 → (B,) 的年龄

与 SFCN 基线（SFCN 基线\\models.py）的差别只有"特征提取器"：
SFCN 用 6 个 conv-BN-ReLU 块，这里换成 SegMamba 编码器；头、损失、解码方式不变。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.head import SFCNHead
from models.segmamba_encoder import MambaEncoder


class SegMambaAge(nn.Module):
    def __init__(
        self,
        in_chans: int = 1,
        n_bins: int = 84,
        feat_size=(48, 96, 192, 384),
        depths=(2, 2, 2, 2),
        vol_shape=(121, 145, 121),
        multi_scale: bool = False,
        dropout: float = 0.5,
        num_slices_list=None,
    ):
        super().__init__()
        self.multi_scale = multi_scale
        # 只为需要的尺度构造输出投影：默认只用最深层 → [3]；多尺度才要四个
        out_indices = [0, 1, 2, 3] if multi_scale else [3]
        self.encoder = MambaEncoder(
            in_chans=in_chans,
            depths=list(depths),
            dims=list(feat_size),
            vol_shape=vol_shape,
            num_slices_list=num_slices_list,
            out_indices=out_indices,
        )
        in_dim = int(sum(feat_size)) if multi_scale else int(feat_size[-1])
        self.head = SFCNHead(in_dim=in_dim, n_bins=n_bins, dropout=dropout)

    # 便于日志/自检读取
    @property
    def num_slices_list(self):
        return self.encoder.num_slices_list

    def forward(self, x):
        outs = self.encoder(x)                       # 4 个尺度的 tuple

        if self.multi_scale:
            # 逐尺度池化到 1³，再沿通道拼接：(B,48+96+192+384=720,1,1,1)
            z = torch.cat([self.head.pool(o) for o in outs], dim=1)
            return self.head(z)                      # 已池化，head 内部 pool 为恒等

        return self.head(outs[-1])                   # (B,384,7,9,7) → (B,84)
