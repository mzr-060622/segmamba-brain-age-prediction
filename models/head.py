# -*- coding: utf-8 -*-
"""SFCN 风格的年龄分桶头。

来源说明：分桶头结构与预测解码来自 UKBiobank_deep_pretrain
（MIT License, Copyright (c) 2020 Han Peng，
https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain），详见 THIRD_PARTY_NOTICES.md。

官方定义出处（逐层对应）：
    UKBiobank_deep_pretrain/dp_model/model_files/sfcn.py
        L29-L40  classifier = AvgPool3d([5,6,5]) → Dropout(0.5)
                             → Conv3d(64, output_dim, kernel_size=1)
        L62-L66  forward: x = classifier(x); x = log_softmax(x, dim=1)
        L42-L59  conv_layer: Conv3d → BatchNorm3d → MaxPool3d(2) → ReLU

本文件与官方的**两点差异**（都是为了适配不同的特征提取器，不改语义）：
    1. AvgPool3d([5,6,5]) 是给 160×192×160 输入写死的 → 换成 AdaptiveAvgPool3d(1)
        （SFCN 基线代码做了同样的改动）
    2. 编码器输出通道从 64 换成 SegMamba 的 384（或多尺度拼接的 720）
其余完全保持官方形式：**仍然是 Conv3d(kernel_size=1)，不是 Linear**。
在 (B,C,1,1,1) 上二者参数与计算完全等价，但保留 Conv3d 可以与源码逐行对照。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SFCNHead(nn.Module):
    """全局池化 → Dropout → Conv3d(1×1×1) → log_softmax。

    forward 输入 (B, C, d, h, w)（或已池化到 1³ 的张量），
    输出 (B, n_bins) 的 **log 概率**，与 SFCN 官方实现一致。
    """

    def __init__(self, in_dim: int, n_bins: int = 84, dropout: float = 0.5):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d(1)

        self.classifier = nn.Sequential()
        if dropout:
            self.classifier.add_module("dropout", nn.Dropout(p=dropout))
        # 官方 sfcn.py L38-L40：Conv3d(in_channel=64, out_channel=output_dim, kernel_size=1)
        self.classifier.add_module("conv_1x1x1", nn.Conv3d(in_dim, n_bins, padding=0, kernel_size=1))

    def forward(self, x):
        x = self.pool(x)              # (B,C,1,1,1)；输入已是 1³ 时为恒等
        x = self.classifier(x)        # (B,n_bins,1,1,1)
        x = x.flatten(1)              # (B,n_bins)
        return F.log_softmax(x, dim=1)


def predict_age(log_prob: torch.Tensor, bin_centers: torch.Tensor) -> torch.Tensor:
    """log 概率 → 年龄标量：softmax 后对桶中心取期望。

    出处：SFCN 基线 models.py 的加权期望解码。
    等价于官方 BrainAge_Estimator 里的 `(output.exp() * bin_centers).sum(1)`。
    """
    return (log_prob.exp() * bin_centers).sum(dim=1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
