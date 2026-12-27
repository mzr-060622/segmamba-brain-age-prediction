# -*- coding: utf-8 -*-
# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# 本文件修改自 SegMamba（https://github.com/ge-xing/SegMamba，
# model_segmamba/segmamba.py 等），修改内容为按输入尺寸推导 num_slices_list、
# 仅为 out_indices 构造输出层，见下方说明。原文件版权头保留于上。
"""SegMamba 编码器的只读副本（用于脑龄回归）。

来源与出处（逐类标注，均复制自 SegMamba 仓库，未改动任何原始文件）：
    SegMamba/model_segmamba/segmamba.py
        LayerNorm   L22-L47  → 未复制（原文件中即为死代码，从未实例化）
        MambaLayer  L49-L76  → 逐行复制
        MlpChannel  L78-L89  → 逐行复制
        GSC         L91-L132 → 逐行复制
        MambaEncoder L134-L193 → 复制，仅改一处：num_slices_list 由输入尺寸推导
    SegMamba/mamba/mamba_ssm/modules/mamba_simple.py
        bimamba_type="v3"（三向扫描）→ 通过 import mamba_ssm 使用，不复制

本文件相对原实现的功能性改动有两处：
    1. 原 L154  num_slices_list = [64, 32, 16, 8]     # 写死，只适用 128³ 输入
       本文件  由 vol_shape 按真实卷积公式推导（121×145×121 → [61, 30, 15, 7]），并做合法性校验
    2. 原 L169-L174 无条件构造 4 组 InstanceNorm + MlpChannel
       本文件  只为 out_indices 用到的尺度构造（默认只用最深一层，省 0.19 M 参数与对应前向）

其余（GSC 的相加融合、每 stage 只跑一次 GSC、MlpChannel 位置、下采样结构）
与原始代码完全一致——包括原实现与论文不一致的地方，保持原样以便公平对比。
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba as _Mamba
except ImportError:                                        # pragma: no cover
    _Mamba = None


def _require_mamba():
    """惰性获取 Mamba。

    刻意不做模块级强制导入：`infer_stage_depths` / `check_slices` 是纯函数，
    应当在任何机器上都能 import（用于离线推算 num_slices）。只有真正建模型时
    才需要编译好的 mamba_ssm。
    """
    if _Mamba is None:
        raise ImportError(
            "未找到 mamba_ssm。本项目依赖 SegMamba 仓库内编译的私有版本"
            "（支持 bimamba_type='v3'，pip 版没有这个参数）。\n"
            "编译步骤（把 <SegMamba> 换成你 clone 下来的 SegMamba 仓库路径）：\n"
            "  cd <SegMamba>/causal-conv1d && python setup.py install\n"
            "  cd <SegMamba>/mamba && python setup.py install\n"
            "当前解释器：" + __import__("sys").executable
        )
    return _Mamba


# --------------------------------------------------------------------------- #
# 尺寸推导：把"输入体积 → 每个 stage 沿 D 轴的深度"算出来
# --------------------------------------------------------------------------- #
def infer_stage_shapes(vol_shape, num_stages: int = 4, stem=(7, 2, 3)):
    """按真实卷积公式推导每个 stage 的 (D, H, W)。

    MambaEncoder 有两种下采样层，必须分别处理：
        stage 0（stem）: Conv3d(kernel=7, stride=2, padding=3)
                         out = floor((n + 2*3 - 7) / 2) + 1 = floor((n - 1) / 2) + 1
        其余 stage     : Conv3d(kernel=2, stride=2, padding=0)
                         out = floor((n - 2) / 2) + 1 = floor(n / 2)

    ⚠️ 两者在 n 为偶数时结果相同，n 为奇数时差 1。
       121×145×121 是奇数，stem 输出为 (61,73,61) 而不是 (60,72,60)。

    121×145×121 → [(61,73,61), (30,36,30), (15,18,15), (7,9,7)]
    128×128×128 → [(64,64,64), (32,32,32), (16,16,16), (8,8,8)]   （与原硬编码值一致）
    """
    if len(vol_shape) != 3:
        raise ValueError(f"vol_shape 必须是 (D,H,W)，收到 {vol_shape}")
    if num_stages < 1:
        raise ValueError("num_stages 必须大于等于 1")

    shape = tuple(int(v) for v in vol_shape)
    if any(v < 1 for v in shape):
        raise ValueError(f"输入尺寸必须为正数，收到 {vol_shape}")

    shapes = []
    stem_k, stem_s, stem_p = stem
    for stage in range(num_stages):
        if stage == 0:
            kernel, stride, padding = stem_k, stem_s, stem_p
        else:
            kernel, stride, padding = 2, 2, 0
        shape = tuple((n + 2 * padding - kernel) // stride + 1 for n in shape)
        if any(n < 1 for n in shape):
            raise ValueError(f"输入 {tuple(vol_shape)} 太小，无法支撑 {num_stages} 个 stage")
        shapes.append(shape)
    return shapes


def infer_stage_depths(vol_shape, num_stages: int = 4, stem=(7, 2, 3)):
    """返回每个 stage 沿 D 轴的深度，直接作为 num_slices_list 使用。

    121×145×121 → [61, 30, 15, 7]
    """
    return [s[0] for s in infer_stage_shapes(vol_shape, num_stages, stem)]


def check_slices(vol_shape, num_slices_list, num_stages: int = 4, stem=(7, 2, 3)):
    """校验 nslices 与各 stage 真实深度一致。

    mamba_simple.py L245 用 chunk(nslices) 切序列，只检查能否整除，
    不检查"每段是否恰好是一个切片"。因此这里提前拦住。
    """
    if len(num_slices_list) != num_stages:
        raise ValueError(
            f"num_slices_list 长度应为 {num_stages}，收到 {len(num_slices_list)}")

    stage_shapes = infer_stage_shapes(vol_shape, num_stages, stem)

    for i, ((d, h, w), ns) in enumerate(zip(stage_shapes, num_slices_list)):
        ns = int(ns)
        tokens = d * h * w
        if ns != d:
            raise ValueError(
                f"stage {i}: 真实深度为 {d}，但 num_slices={ns}。"
                f"正确取值 num_slices_list={infer_stage_depths(vol_shape, num_stages, stem)}"
            )
        if tokens % ns != 0:
            raise ValueError(f"stage {i}: token 数 {tokens} 不能被 num_slices={ns} 整除")
        if tokens // ns != h * w:
            raise ValueError(f"stage {i}: chunk 长度 {tokens // ns} != H×W={h * w}")
    return True


# --------------------------------------------------------------------------- #
# 以下四个类为 segmamba.py 的逐行副本（仅 MambaEncoder 的 nslices 有改动）
# --------------------------------------------------------------------------- #
class MambaLayer(nn.Module):
    """来源：segmamba.py L49-L76（逐行复制，未改）。

    注意：这一层只有 LayerNorm → 三向 Mamba → 残差，
    没有论文 Eq.(1) 里的 GSC 与 MLP（原实现如此）。
    """

    def __init__(self, dim, d_state=16, d_conv=4, expand=2, num_slices=None):
        super().__init__()
        Mamba = _require_mamba()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            bimamba_type="v3",
            nslices=num_slices,
        )

    def forward(self, x):
        B, C = x.shape[:2]
        x_skip = x
        assert C == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)

        out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)
        out = out + x_skip

        return out


class MlpChannel(nn.Module):
    """来源：segmamba.py L78-L89（逐行复制，未改）。

    逐体素的通道变换，等价于 Linear(C→2C) → GELU → Linear(2C→C)。
    论文图里没有这个模块，但原实现有，保留以保证与论文数值可比。
    """

    def __init__(self, hidden_size, mlp_dim):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class GSC(nn.Module):
    """来源：segmamba.py L91-L132（逐行复制，未改）。

    注意：原实现是 x1 + x2（相加），论文 Eq.(2) 写的是逐像素相乘。
    此处保持原实现，不改。
    """

    def __init__(self, in_channles) -> None:
        super().__init__()

        self.proj = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm = nn.InstanceNorm3d(in_channles)
        self.nonliner = nn.ReLU()

        self.proj2 = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm2 = nn.InstanceNorm3d(in_channles)
        self.nonliner2 = nn.ReLU()

        self.proj3 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm3 = nn.InstanceNorm3d(in_channles)
        self.nonliner3 = nn.ReLU()

        self.proj4 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm4 = nn.InstanceNorm3d(in_channles)
        self.nonliner4 = nn.ReLU()

    def forward(self, x):

        x_residual = x

        x1 = self.proj(x)
        x1 = self.norm(x1)
        x1 = self.nonliner(x1)

        x1 = self.proj2(x1)
        x1 = self.norm2(x1)
        x1 = self.nonliner2(x1)

        x2 = self.proj3(x)
        x2 = self.norm3(x2)
        x2 = self.nonliner3(x2)

        x = x1 + x2
        x = self.proj4(x)
        x = self.norm4(x)
        x = self.nonliner4(x)

        return x + x_residual


class MambaEncoder(nn.Module):
    """来源：segmamba.py L134-L193。

    改动（唯一一处）：
        原 L154  num_slices_list = [64, 32, 16, 8]
        本实现  由 vol_shape 推导，并在构造时校验
    其余结构逐行保持一致：stem(7³,s2) + 3×(IN+Conv3d(2,2)) + 4×(GSC + depths[i]×MambaLayer
    + IN + MlpChannel)。
    """

    def __init__(
        self,
        in_chans=1,
        depths=[2, 2, 2, 2],
        dims=[48, 96, 192, 384],
        vol_shape=(121, 145, 121),
        num_slices_list=None,
        out_indices=[0, 1, 2, 3],
        stem_kernel=7,
        stem_stride=2,
    ):
        super().__init__()

        # v5：stage 数由 dims 长度决定（v1–v4 为 4 段，混合编码器为 3 段）
        if len(depths) != len(dims):
            raise ValueError(f"depths 与 dims 长度必须一致，收到 {len(depths)} / {len(dims)}")
        n_stages = len(dims)
        stem_spec = (stem_kernel, stem_stride, stem_kernel // 2)

        if num_slices_list is None:
            num_slices_list = infer_stage_depths(vol_shape, n_stages, stem_spec)
        num_slices_list = list(num_slices_list)
        check_slices(vol_shape, num_slices_list, n_stages, stem_spec)

        self.vol_shape = tuple(vol_shape)
        self.num_slices_list = num_slices_list

        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv3d(in_chans, dims[0], kernel_size=stem_kernel,
                      stride=stem_stride, padding=stem_kernel // 2),
        )
        self.downsample_layers.append(stem)
        for i in range(n_stages - 1):
            downsample_layer = nn.Sequential(
                nn.InstanceNorm3d(dims[i]),
                nn.Conv3d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        self.gscs = nn.ModuleList()
        for i in range(n_stages):
            gsc = GSC(dims[i])
            stage = nn.Sequential(
                *[MambaLayer(dim=dims[i], num_slices=num_slices_list[i]) for _ in range(depths[i])]
            )
            self.stages.append(stage)
            self.gscs.append(gsc)

        self.out_indices = sorted({int(i) for i in out_indices})
        if not self.out_indices or self.out_indices[0] < 0 or self.out_indices[-1] > n_stages - 1:
            raise ValueError(f"out_indices 必须落在 0..{n_stages - 1} 之间，收到 {out_indices}")

        # 只为用到的尺度构造 InstanceNorm + MlpChannel。
        # 原实现无条件构造 4 组（segmamba.py L169-L174）；本基线默认只用最深一层，
        # 前三个 mlp 既拿不到梯度、也白算前向，故按 out_indices 裁剪。
        # 代价：state_dict 的键随 out_indices 变化，--multi-scale 开关两侧权重不能互载。
        self.mlps = nn.ModuleDict()
        for i in self.out_indices:
            self.add_module(f"norm{i}", nn.InstanceNorm3d(dims[i]))
            self.mlps[str(i)] = MlpChannel(dims[i], 2 * dims[i])

    def forward_features(self, x):
        outs = []
        for i in range(len(self.stages)):
            x = self.downsample_layers[i](x)
            x = self.gscs[i](x)
            x = self.stages[i](x)

            if i in self.out_indices:
                norm_layer = getattr(self, f"norm{i}")
                x_out = norm_layer(x)
                x_out = self.mlps[str(i)](x_out)
                outs.append(x_out)

        return tuple(outs)

    def forward(self, x):
        return self.forward_features(x)


if __name__ == "__main__":
    # ---- 回归测试：不需要 mamba_ssm，纯尺寸推导 ----
    assert infer_stage_shapes((121, 145, 121)) == [
        (61, 73, 61), (30, 36, 30), (15, 18, 15), (7, 9, 7)], "121 的尺寸推导错误"
    assert infer_stage_depths((121, 145, 121)) == [61, 30, 15, 7]
    assert check_slices((121, 145, 121), [61, 30, 15, 7])

    # 防止把 128³ / 96³ 的原有行为改坏（这两组是偶数尺寸，与原硬编码值一致）
    assert infer_stage_depths((128, 128, 128)) == [64, 32, 16, 8]
    assert infer_stage_depths((96, 96, 96)) == [48, 24, 12, 6]

    # 旧的错误值必须被主动拒绝
    try:
        check_slices((121, 145, 121), [60, 30, 15, 7])
    except ValueError as e:
        assert "stage 0" in str(e), f"报错信息不含 stage 0：{e}"
    else:
        raise AssertionError("错误的 num_slices=60 没有被检出")

    print("回归测试通过：")
    for shape in [(121, 145, 121), (128, 128, 128), (160, 192, 160), (96, 112, 96)]:
        shapes = infer_stage_shapes(shape, 4)
        check_slices(shape, [s[0] for s in shapes], 4)
        print(f"  {shape} → {shapes}  num_slices={[s[0] for s in shapes]}")
