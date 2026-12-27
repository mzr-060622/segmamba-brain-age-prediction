# -*- coding: utf-8 -*-
"""v5 混合编码器：卷积前端 + SegMamba 的 Mamba 深层。

其中 GSC / MambaLayer / MlpChannel 来自 SegMamba 仓库的
model_segmamba/segmamba.py（文件头为 MONAI Consortium, Apache-2.0），
本仓库在 models/segmamba_encoder.py 中保留了原始版权声明。

数据流（默认输入 121×145×121）：

    (1,121,145,121)
      │ Conv3×3 /s2, p=1  1→32      → (32, 61,73,61)
      │ Conv3×3 /s2, p=0  32→64     → (64, 30,36,30)
      │ GSC + Mamba×2 → 96          → (96, 30,36,30)
      │ Down 2³/s2                  → (96, 15,18,15)
      │ GSC + Mamba×2 → 128         → (128,15,18,15)
      │ Down 2³/s2                  → (128, 7, 9, 7)
      │ GSC + Mamba×2 → 192         → (192, 7, 9, 7)
      └ GlobalAvgPool → (192,) → 分桶头

与 v1 的差别只有两处：
  1. 121³ 上先做 32 通道 3×3 卷积（v1 是一个 7×7 卷积一步跳到 61³）
  2. Mamba 从 30³（约 3.2 万 token）开始，把 61³（27 万 token）交给卷积

GSC / MambaLayer / MlpChannel 三个模块本身一行未改，全部来自
models/segmamba_encoder.py 的官方实现。
"""
from __future__ import annotations

import torch.nn as nn

from models.segmamba_encoder import MambaEncoder


def _conv_out(n: int, k: int, s: int, p: int) -> int:
    return (n + 2 * p - k) // s + 1


class ConvStem(nn.Module):
    """121×145×121 → 61×73×61 → 30×36×30（两层级联的 3×3 卷积）。"""

    def __init__(self, in_chans: int = 1, dims=(32, 64)):
        super().__init__()
        c0, c1 = dims
        # 121 → 61：与官方 stem（k=7, s=2, p=3）输出尺寸一致
        self.block1 = nn.Sequential(
            nn.Conv3d(in_chans, c0, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm3d(c0),
            nn.GELU(),
        )
        # 61 → 30：与官方后续 k=2,s=2 的 floor(n/2) 规则一致
        self.block2 = nn.Sequential(
            nn.Conv3d(c0, c1, 3, stride=2, padding=0, bias=False),
            nn.InstanceNorm3d(c1),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block2(self.block1(x))


class HybridEncoder(nn.Module):
    def __init__(
        self,
        in_chans: int = 1,
        conv_dims=(32, 64),
        mamba_dims=(96, 128, 192),
        depths=(2, 2, 2),
        vol_shape=(121, 145, 121),
        num_slices_list=None,
        out_indices=None,
    ):
        super().__init__()
        self.conv_dims = tuple(conv_dims)
        self.mamba_dims = tuple(mamba_dims)

        self.conv_stem = ConvStem(in_chans=in_chans, dims=self.conv_dims)

        # 卷积前端的输出尺寸 → 作为 MambaEncoder 的输入
        s1 = tuple(_conv_out(int(n), 3, 2, 1) for n in vol_shape)
        s2 = tuple(_conv_out(int(n), 3, 2, 0) for n in s1)
        self.mamba_in_shape = s2

        self.mamba = MambaEncoder(
            in_chans=self.conv_dims[-1],
            depths=list(depths),
            dims=list(self.mamba_dims),
            vol_shape=s2,
            num_slices_list=num_slices_list,
            out_indices=out_indices if out_indices is not None else [0, len(depths) - 1],
            stem_kernel=1,      # 不再下采样，只做通道投影
            stem_stride=1,
        )

    @property
    def num_slices_list(self):
        return self.mamba.num_slices_list

    @property
    def stages(self):
        """供 smoke_test 挂 hook 使用。"""
        return self.mamba.stages

    def forward(self, x):
        """返回 (conv_feat, mamba_outs)：conv_feat 为卷积前端输出 (B,64,30,36,30)，
        mamba_outs 为 MambaEncoder 的输出 tuple（默认 [stage0, 最深层]）。"""
        conv_feat = self.conv_stem(x)
        mamba_outs = self.mamba(conv_feat)
        return conv_feat, mamba_outs
