# -*- coding: utf-8 -*-
"""SegMamba-encoder 脑龄回归基线 —— 配置（v16）。

【零配置版】路径不再需要 export 环境变量：启动时按「环境变量 → 目录布局 → 本机默认」
的顺序自动探测，日志里会打印最终用了哪一个（见 describe_paths）。

目录布局约定（本机 / pod 通用）：

    <root>/env/bin/python                       conda prefix 环境
    <root>/code/segmamba_brainage_baseline/     ← 本文件所在目录
    <root>/data/OpenBHB/data/participants.tsv   ← 数据根
    <root>/ckpt/                                ← 输出（自动被识别）

仍然可以用环境变量强制覆盖，优先级最高：

    OPENBHB_ROOT=/path/to/OpenBHB/data       数据根（该目录下要有 participants.tsv）
    OPENMIND_ROOT=/path/to/OpenMind_merged_4ds   额外数据根（可选，见 README）
    SEGMAMBA_OUT=/path/to/ckpt               输出根（train.py 的 --out 默认是它下面的 segmamba_age）
    SFCN_REPO=/path/to/UKBiobank_deep_pretrain   可选，只影响软标签走官方实现

来源说明：
  * 年龄分桶与训练超参沿用 SFCN 脑龄回归基线（Peng et al., Medical Image Analysis 2021）；
  * 输入规格：沿用 SFCN 基线的 (121,145,121)，保证两模型比对同一份输入。
"""
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent      # <root>/code/segmamba_brainage_baseline


def _path(env_key: str, default: str) -> Path:
    """纯环境变量读取（不探测），用于 SFCN_REPO 这类可选路径。"""
    return Path(os.environ.get(env_key, default)).expanduser()


def _search_dirs():
    """从小到大的候选祖先目录：代码目录 → code/ → <root> → <root> 的上一级。

    代码既可能放在 <root>/code/xxx/ 下，也可能直接放在 <root>/xxx/ 下，
    所以两个层级都试，不写死"上一级"。
    """
    out, p = [], _HERE
    for _ in range(4):
        out.append(p)
        p = p.parent
    return out


def _pick_data_root():
    """返回 (数据根, 来源说明)。数据根的定义是：该目录下存在 participants.tsv。"""
    cands = []
    if os.environ.get("OPENBHB_ROOT"):
        cands.append(("环境变量 OPENBHB_ROOT", Path(os.environ["OPENBHB_ROOT"]).expanduser()))
    for base in _search_dirs():
        for parts in (("data", "OpenBHB", "data"), ("data", "OpenBHB"), ("data",)):
            cands.append((f"自动探测（在 {base} 下）", base.joinpath(*parts)))
    cands.append(("用户目录默认", Path.home() / "data" / "OpenBHB" / "data"))

    for tag, p in cands:
        try:
            if (p / "participants.tsv").exists():
                return p, tag
        except OSError:                       # 网络盘偶发 EIO 不应该让整个程序挂掉
            continue
    # 一个都没找到：返回第一个候选，让 describe_paths 里显示「不存在」，便于排错
    return cands[0][1], cands[0][0] + "（未找到！）"


def _pick_exp_root():
    """返回 (输出根, 来源说明)。train.py 的 --out 默认是 <输出根>/segmamba_age。"""
    if os.environ.get("SEGMAMBA_OUT"):
        return Path(os.environ["SEGMAMBA_OUT"]).expanduser(), "环境变量 SEGMAMBA_OUT"
    for base in _search_dirs():
        for name in ("ckpt", "runs"):
            p = base / name
            try:
                if p.is_dir():
                    return p, f"自动探测（在 {base} 下）"
            except OSError:
                continue
    return _HERE, "默认（代码目录）"


# ---------- 路径（自动探测，可用环境变量覆盖） ----------
DATA_ROOT, DATA_ROOT_SOURCE = _pick_data_root()
EXP_ROOT, EXP_ROOT_SOURCE = _pick_exp_root()
SEGMAMBA_REPO = _path("SEGMAMBA_REPO", str(_HERE.parent / "SegMamba-main"))      # 仅记录用，不参与运行
SFCN_REPO = _path("SFCN_REPO", str(_HERE.parent / "UKBiobank_deep_pretrain"))    # 可选
OUT_NAME = "segmamba_age"                    # 单次实验的子目录名

# ---------- 运行平台 ----------
IS_WINDOWS = sys.platform.startswith("win")
# Windows 上 DataLoader 每进程都要复制数据，4 已够；Linux（A6000）可以开更高
DEFAULT_WORKERS = 4 if IS_WINDOWS else 8

# ---------- 输入规格 ----------
# cat12vbm 灰质图，单通道，1.5mm，与 SFCN 基线完全一致
VOL_SHAPE = (121, 145, 121)
IN_CHANNELS = 1

# 可选中心裁剪（显存不足时使用）。None = 用完整体积。
# 给值时三维都要能被 2 连续除 4 次且与 nslices 一致，代码自动推导并校验。
PATCH_SIZE = None

# ---------- SegMamba 编码器 ----------
# ---------- v5：混合结构（卷积前端 + Mamba 深层）----------
CONV_STEM_DIMS = (32, 64)          # 121³ → 61³(32ch) → 30³(64ch)
MAMBA_DIMS = (96, 128, 192)        # Mamba 三级：30³ → 15³ → 7³
FEAT_SIZE = list(MAMBA_DIMS)       # 兼容旧字段，供日志/自检读取
DEPTHS = [2, 2, 2]                 # 每个 Mamba stage 的层数
MULTI_SCALE = True                 # v8：三路多尺度拼接
MS_CONV_DIM = 32                   # 卷积前端压缩到的维度
MS_STAGE0_DIM = 48                 # Mamba 第 0 级压缩到的维度
# num_slices 不硬编码，由输入尺寸按真实卷积公式推导：121×145×121 → [61,30,15,7]
# 注意 stem 是 k=7,s=2,p=3（floor((n-1)/2)+1），与后续 k=2,s=2（floor(n/2)）不同

# ---------- 年龄分桶（与 SFCN 基线一致，保证损失口径可比） ----------
BIN_START = 5
BIN_END = 89
BIN_STEP = 1
SIGMA = 1.0
N_BINS = (BIN_END - BIN_START) // BIN_STEP          # 84
BIN_CENTERS = BIN_START + BIN_STEP / 2 + BIN_STEP * np.arange(N_BINS)

# ---------- 数据划分 ----------
SPLIT_TRAIN = ("train",)
SPLIT_INTERNAL = ("internal_test",)
SPLIT_EXTERNAL = ("external_test",)

# ---------- 额外数据：OpenMind 四数据集合并 ----------
# AgeRisk / AOMIC-ID1000 / DallasLifespan / NeurocognitiveAging，共 1845 行，
# 按年龄 5–88 岁过滤后 1843 个有效样本；格式与 OpenBHB 相同（cat12 灰质图，121×145×121）。
# 布局约定见 README 的 Data 一节；也可用环境变量 OPENMIND_ROOT 覆盖。
EXTRA_ROOT = Path(os.environ.get(
    "OPENMIND_ROOT", str(DATA_ROOT.parent.parent / "OpenMind_merged_4ds"))).expanduser()
EXTRA_MAX_AGE = 88.9

AGE_MIN, AGE_MAX = 5.9, 88.0

# ---------- 训练超参 ----------
# 与 SFCN 基线一致的项（Peng et al., MedIA 2021）：
PAPER_OPTIMIZER = "sgd"
PAPER_LR = 0.01
PAPER_WEIGHT_DECAY = 1e-3
PAPER_BATCH_SIZE = 8       # SFCN 的值；SegMamba 受显存限制，见下方 SEGMAMBA_*
PAPER_LR_STEP = 30
PAPER_LR_GAMMA = 0.3
PAPER_EPOCHS = 150

# 显存相关默认值（A6000 48GB）：
#   121×145×121 ≈ 2.12M 体素，与论文 128³（2.10M）相同，
#   故训练显存约 18 GB @ batch 2（论文 Table 5 为 17976 MB）。
#   A6000 48GB → batch 4 约 30 GB；开 AMP 后可试 6~8。
SEGMAMBA_BATCH_SIZE = 4
SEGMAMBA_DEFAULT_AMP = False       # 先关；mamba kernel 与 autocast 的兼容性需实测
# 梯度裁剪阈值：与 SegMamba 原实现一致（light_training/trainer.py L464/L469 均为 12）
# 设为 0 可关闭；日志里的 grad_norm 可用于判断裁剪是否真的触发
CLIP_GRAD = 12.0

# ---------- 数据增强（与 SFCN 基线一致） ----------
SHIFT_MAX_VOXELS = 2
MIRROR_PROB = 0.5
MIRROR_AXIS = 0

# ---------- v4：强度增强（模拟不同扫描仪/协议的对比度差异）----------
# 输入已按 vol/vol.mean() 标准化，全局亮度差异在预处理阶段已消除，
# 因此这里只改「对比度」，并在变换后重新归一化到均值 1，保持输入分布恒定。
INT_GAMMA_RANGE = (0.85, 1.18)     # v6：开启对比度增强（在 v5 混合结构上叠加）
INT_SCALE_RANGE = None             # 全局亮度缩放；默认关闭（与均值归一化重复）
INT_NOISE_PROB = 0.0               # 加高斯噪声的概率；0 = 关闭（会让近 0 体素变负，故关闭）
INT_NOISE_SIGMA = 0.02             # 噪声标准差（只加在非零体素上）


def effective_vol_shape():
    """实际喂给网络的体积尺寸：有 PATCH_SIZE 就用它，否则用 VOL_SHAPE。"""
    return tuple(PATCH_SIZE) if PATCH_SIZE else tuple(VOL_SHAPE)


def out_dir():
    """本次实验的输出目录。

    默认是 <EXP_ROOT>/segmamba_age；如果你已经把 SEGMAMBA_OUT 直接指到那个目录，
    就原样用它，避免出现 segmamba_age/segmamba_age 这种套两层的路径。
    """
    root = Path(EXP_ROOT)
    return root if root.name == OUT_NAME else root / OUT_NAME


def describe_paths() -> str:
    """启动时打印一次，便于核对服务器上的路径是否正确。"""
    return "\n".join([
        f"  DATA_ROOT = {DATA_ROOT}  [{DATA_ROOT_SOURCE}]  "
        f"({'存在' if DATA_ROOT.exists() else '不存在'})",
        f"  SFCN_REPO = {SFCN_REPO}  "
        f"({'存在' if SFCN_REPO.exists() else '不存在，软标签走本地实现'})",
        f"  EXP_ROOT  = {EXP_ROOT}  [{EXP_ROOT_SOURCE}]  →  本次写到 {out_dir()}",
        f"  平台={sys.platform}  workers={DEFAULT_WORKERS}  "
        f"输入={effective_vol_shape()}  桶数={N_BINS}",
    ])


if __name__ == "__main__":
    print(describe_paths())
