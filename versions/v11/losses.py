# -*- coding: utf-8 -*-
# 来源说明：部分实现源自 UKBiobank_deep_pretrain（MIT License, Copyright (c) 2020 Han Peng）；详见根目录 THIRD_PARTY_NOTICES.md。
"""损失函数：与官方 SFCN 完全一致的 KL 散度。

出处：UKBiobank_deep_pretrain\\dp_model\\dp_loss.py 的 my_KLDivLoss：
    loss = nn.KLDivLoss(reduction='sum')(log_prob, soft_label + 1e-16) / B

本地实现与它**数学等价**，但做了两点工程处理：
  1. 不再原地修改 target（官方实现有 `y += 1e-16` 的副作用，会污染传入的张量）
  2. 提供 use_official=True 时走官方实现，便于逐位对齐验证
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def kl_div_loss(log_prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-16) -> torch.Tensor:
    """KL(target || softmax(log_prob))，按 batch 求平均。

    log_prob: (B, n_bins) 的 log 概率（模型输出已做 log_softmax）
    target:   (B, n_bins) 的软标签，和为 1
    """
    return F.kl_div(log_prob, target + eps, reduction="sum") / target.size(0)


class SoftLabelKL(nn.Module):
    """nn.Module 包装，便于在训练脚本里统一调用。"""

    def __init__(self, use_official: bool = False):
        super().__init__()
        self.use_official = use_official
        self._official = None
        if use_official:
            from config import SFCN_REPO  # 延迟导入，避免无谓的 sys.path 改动

            import sys

            sys.path.insert(0, str(SFCN_REPO))
            from dp_model.dp_loss import my_KLDivLoss  # noqa: WPS433

            self._official = my_KLDivLoss

    def forward(self, log_prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self._official is not None:
            # 官方实现会原地加 1e-16，这里先克隆，避免污染调用方的张量
            return self._official(log_prob, target.clone())
        return kl_div_loss(log_prob, target)


if __name__ == "__main__":
    # 自检：本地实现与官方实现的数值应完全一致
    torch.manual_seed(0)
    log_prob = torch.log_softmax(torch.randn(4, 84), dim=1)
    target = torch.rand(4, 84)
    target = target / target.sum(dim=1, keepdim=True)

    mine = kl_div_loss(log_prob, target)
    official = SoftLabelKL(use_official=True)(log_prob, target)
    print(f"local   = {mine.item():.10f}")
    print(f"official= {official.item():.10f}")
    print(f"diff    = {abs(mine.item() - official.item()):.3e}")
