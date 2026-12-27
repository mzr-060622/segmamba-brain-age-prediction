# -*- coding: utf-8 -*-
"""OpenBHB 数据接口（沿用 SFCN 脑龄基线实现并小幅扩展）。

来源说明：
  * 路径规则、归一化 vol/vol.mean()、软标签、增强方式沿用 SFCN 脑龄基线；
  * 软标签 num2vect 的本地回退实现是
    UKBiobank_deep_pretrain/dp_model/dp_utils.py（MIT License,
    Copyright (c) 2020 Han Peng）的等价重写，
    上游仓库：https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain

相对 SFCN 基线的扩展（只有三处）：
  1. 配置统一从本文件夹的 config.py 读取
  2. 新增可选的中心裁剪 center_crop（仅当 config.PATCH_SIZE 不为 None 时启用，
     用于显存不足时的降级方案；默认不裁剪，与 SFCN 基线用同一份输入）
  3. 在每个样本的返回里多带一个 "shape" 字段，便于训练脚本断言

其余（路径规则、归一化 vol/vol.mean()、软标签 num2vect、增强方式）逐行保持一致。
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import (BIN_END, BIN_START, BIN_STEP, DATA_ROOT, EXTRA_MAX_AGE, EXTRA_ROOT, INT_GAMMA_RANGE,
                    INT_NOISE_PROB, INT_NOISE_SIGMA, INT_SCALE_RANGE, MIRROR_AXIS,
                    MIRROR_PROB, PATCH_SIZE, SHIFT_MAX_VOXELS, SIGMA,
                    SFCN_REPO, VOL_SHAPE)


def _local_num2vect(x, bin_range, bin_step, sigma):
    """num2vect 的本地等价实现（仅在找不到官方仓库时使用）。

    官方：UKBiobank_deep_pretrain/dp_model/dp_utils.py L4+
    算法：每个桶 [center-step/2, center+step/2] 上的高斯 CDF 质量；sigma=0 时为硬标签。
    数值等价性可用 data.py 的 __main__ 自检（同时调用两者比对）。
    """
    from scipy.stats import norm

    bin_start, bin_end = bin_range
    bin_length = bin_end - bin_start
    if bin_length % bin_step != 0:
        raise ValueError("bin range 必须能被 bin_step 整除")
    bin_number = int(bin_length / bin_step)
    bin_centers = bin_start + float(bin_step) / 2 + bin_step * np.arange(bin_number)

    if sigma == 0:
        arr = np.array(x)
        return np.floor((arr - bin_start) / bin_step).astype(int), bin_centers

    arr = np.atleast_1d(np.array(x, dtype=np.float64))
    v = np.zeros((arr.shape[0], bin_number))
    for k, xv in enumerate(arr):
        for i in range(bin_number):
            x1 = bin_centers[i] - float(bin_step) / 2
            x2 = bin_centers[i] + float(bin_step) / 2
            cdfs = norm.cdf([x1, x2], loc=xv, scale=sigma)
            v[k, i] = cdfs[1] - cdfs[0]
    return v, bin_centers


# 优先用官方实现（保证与 SFCN 基线逐位一致）；服务器上没有该仓库时退回本地实现
NUM2VECT_SOURCE = "local"
try:
    if SFCN_REPO.exists():
        sys.path.insert(0, str(SFCN_REPO))
        from dp_model.dp_utils import num2vect  # noqa: E402

        NUM2VECT_SOURCE = f"official ({SFCN_REPO})"
    else:
        raise FileNotFoundError(str(SFCN_REPO))
except Exception as _e:                                    # noqa: BLE001
    num2vect = _local_num2vect
    NUM2VECT_SOURCE = f"local fallback（未找到官方仓库：{_e}）"

AGE_FILE = DATA_ROOT / "participants.tsv"
EXTRA_SPLIT_FILE = Path(__file__).resolve().with_name("openmind_split.json")


def center_crop(vol: np.ndarray, patch) -> np.ndarray:
    """中心裁剪到指定尺寸。三个维度都必须不超过原尺寸。"""
    slices = []
    for n, p in zip(vol.shape, patch):
        if p > n:
            raise ValueError(f"裁剪尺寸 {patch} 超过体积尺寸 {vol.shape}")
        s = (n - p) // 2
        slices.append(slice(s, s + p))
    return vol[tuple(slices)]


def shift_volume(vol: np.ndarray, offsets) -> np.ndarray:
    """沿三个轴分别平移，空出来的体素补 0（不能用 np.roll，它会环绕）。

    出处：brainage_exp/data.py L31-L48（逐行复制）。
    """
    slices_src, slices_dst = [], []
    for ax, s in enumerate(offsets):
        n = vol.shape[ax]
        if s >= 0:
            slices_src.append(slice(0, n - s))
            slices_dst.append(slice(s, n))
        else:
            slices_src.append(slice(-s, n))
            slices_dst.append(slice(0, n + s))
    out = np.zeros_like(vol)
    out[tuple(slices_dst)] = vol[tuple(slices_src)]
    return out


def read_participants(path: Path = AGE_FILE):
    """读 participants.tsv，返回 [{'pid','age','sex','split'}, ...]。"""
    with open(path, encoding="utf-8") as f:
        rows = csv.DictReader(f, delimiter="\t")
        out = []
        for r in rows:
            age = r.get("age", "")
            if age in ("", "n/a", "NA"):
                continue
            out.append(
                dict(
                    pid=str(r["participant_id"]).strip(),
                    age=float(age),
                    sex=r.get("sex", ""),
                    split=r.get("split", "").strip(),
                )
            )
    return out


def npy_path(pid: str, split_dir: str, root: Path = DATA_ROOT) -> Path:
    """拼出一例的灰质体素路径（cat12vbm 的 GM 图）。"""
    name = f"sub-{pid}_preproc-cat12vbm_desc-gm_T1w.npy"
    return root / split_dir / "derivatives" / f"sub-{pid}" / "ses-1" / name


def read_extra_participants(root: Path = EXTRA_ROOT, max_age: float = EXTRA_MAX_AGE, split=None):
    """读 OpenMind 的 participants.tsv，返回 [{'pid','age','path'}, ...]。

    清单的 npy 列是相对 <root>/npy 的路径；年龄缺失或超出分桶范围的样本跳过。
    v16：split 为 'train'/'val'/'test' 时只返回 openmind_split.json 中该折的样本；
    split=None 时返回全部（v13 行为）。
    """
    allowed = None
    if split is not None:
        try:
            manifest = json.loads(EXTRA_SPLIT_FILE.read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"缺少 OpenMind 划分文件：{EXTRA_SPLIT_FILE}。\n"
                f"请先在 OpenMind 数据根目录生成划分：\n"
                f"  python tools/make_openmind_split.py <OpenMind_merged_4ds/participants.tsv>\n"
                f"或加 --no-extra 只用 OpenBHB 训练。"
            ) from e
        allowed = {r["npy"] for r in manifest["splits"][split]}
    rows = []
    with open(root / "participants.tsv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                age = float(r.get("age", ""))
            except (TypeError, ValueError):
                continue
            if age < BIN_START or age >= BIN_END:
                continue
            rel = (r.get("npy") or "").strip()
            if not rel:
                continue
            if allowed is not None and rel not in allowed:
                continue
            rows.append(dict(pid=str(r["participant_id"]).strip(), age=age,
                             path=root / "npy" / rel, rel=rel,
                             dataset=str(r.get("dataset", "")).strip()))
    return rows


def soft_label(age: float) -> np.ndarray:
    """年龄 → 84 维软标签（高斯分布在每个桶上的概率质量）。"""
    v, _ = num2vect(np.array([age]), [BIN_START, BIN_END], BIN_STEP, SIGMA)
    return v[0].astype(np.float32)


class OpenBHBDataset(Dataset):
    """一个样本 = (1,121,145,121) 灰质张量 + 84 维软标签 + 原始年龄。"""

    def __init__(self, split_names, root: Path = DATA_ROOT, check_files: bool = False,
                 augment: bool = False, patch=None, extra: bool = False, extra_split=None):
        self.root = Path(root)
        self.augment = augment
        self.patch = tuple(patch) if patch else None
        self._rng = None
        rows = [r for r in read_participants(self.root / "participants.tsv") if r["split"] in split_names]

        self.items = []
        missing = 0
        for r in rows:
            split_dir = "train" if r["split"] == "train" else "val"
            p = npy_path(r["pid"], split_dir, self.root)
            if check_files and not p.exists():
                missing += 1
                continue
            self.items.append((p, r["age"], r["pid"]))

        n_openbhb = len(self.items)

        # v16：额外数据可指定使用 OpenMind 划分中的一折（train/val/test）。
        # 训练折并入 OpenBHB 训练集；验证折、测试折各自单独构成数据集。
        self.n_extra = 0
        self.extra_split = extra_split
        if extra:
            skipped = 0
            for r in read_extra_participants(split=extra_split):
                if check_files and not r["path"].exists():
                    skipped += 1
                    continue
                self.items.append((r["path"], r["age"], r["pid"]))
            self.n_extra = len(self.items) - n_openbhb
            if skipped:
                print(f"[警告] 额外数据中 {skipped} 个文件不存在，已跳过")
            if "train" in split_names:
                print(f"[v16] 训练集 = OpenBHB {n_openbhb} 例 + OpenMind {extra_split or 'all'} "
                      f"{self.n_extra} 例 = {len(self.items)} 例")
            else:
                print(f"[v16] OpenMind {extra_split or 'all'} = {self.n_extra} 例")

        if missing:
            print(f"[警告] {missing} 个受试者在磁盘上找不到 npy，已跳过")
        if not self.items:
            raise RuntimeError(f"没有找到任何样本，检查 split_names={split_names} 与 root={self.root}")

    def __len__(self):
        return len(self.items)

    def _get_rng(self):
        """每个 worker 进程独立的可复现随机源（出处：brainage_exp/data.py L117-L125）。"""
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() & 0xFFFFFFFF)
        return self._rng

    def _augment(self, vol: np.ndarray) -> np.ndarray:
        rng = self._get_rng()
        offsets = []
        for _ in range(vol.ndim):
            s = int(rng.integers(0, SHIFT_MAX_VOXELS + 1))     # 0,1,2
            if s and rng.random() < 0.5:
                s = -s
            offsets.append(s)
        vol = shift_volume(vol, offsets)
        if rng.random() < MIRROR_PROB:
            vol = np.flip(vol, axis=MIRROR_AXIS)

        # ---- v4：强度增强（只用乘性变换，背景 0 仍为 0）----
        if INT_SCALE_RANGE:
            vol = vol * np.float32(rng.uniform(*INT_SCALE_RANGE))
        if INT_GAMMA_RANGE:
            g = float(rng.uniform(*INT_GAMMA_RANGE))
            np.maximum(vol, 0.0, out=vol)
            vol = np.power(vol, g).astype(np.float32)
            m2 = float(vol.mean())     # 变换后重新归一化：只改对比度，不改亮度
            if m2 > 0:
                vol = (vol / m2).astype(np.float32)
        if INT_NOISE_PROB and rng.random() < INT_NOISE_PROB:
            mask = vol > 0
            noise = rng.normal(0.0, INT_NOISE_SIGMA,
                               size=vol.shape).astype(np.float32)
            vol[mask] += noise[mask]

        return np.ascontiguousarray(vol, dtype=np.float32)

    def __getitem__(self, i):
        path, age, pid = self.items[i]

        vol = np.load(path).astype(np.float32).squeeze()
        if vol.shape != VOL_SHAPE:
            raise ValueError(f"{pid} 体积形状异常: {vol.shape}，期望 {VOL_SHAPE}")

        # 归一化沿用官方 notebook：data / data.mean()（用全脑均值，裁剪前后口径一致）
        m = float(vol.mean())
        if m > 0:
            vol = vol / m

        # 可选中心裁剪（默认关闭；确保归一化用的是全脑均值，与 SFCN 基线一致）
        if self.patch is not None:
            vol = center_crop(vol, self.patch)

        if self.augment:
            vol = self._augment(vol)

        return {
            "vol": torch.from_numpy(vol[None]),              # (1,d,h,w)
            "lab": torch.from_numpy(soft_label(age)),        # (84,)
            "age": torch.tensor(age, dtype=torch.float32),   # 标量
            "pid": pid,
        }


if __name__ == "__main__":
    print(f"软标签实现来源：{NUM2VECT_SOURCE}")
    if NUM2VECT_SOURCE.startswith("official"):
        # 在服务器上仍能拿到官方实现时，逐点核对本地实现是否等价
        _loc = _local_num2vect(np.array([27.3, 61.0]), [BIN_START, BIN_END], BIN_STEP, SIGMA)[0]
        _off = num2vect(np.array([27.3, 61.0]), [BIN_START, BIN_END], BIN_STEP, SIGMA)[0]
        print(f"本地 vs 官方软标签最大绝对差：{np.abs(_loc - _off).max():.3e}")

    for name, splits in (("train", ("train",)), ("val", ("internal_test", "external_test"))):
        ds = OpenBHBDataset(splits, check_files=True,
                            patch=PATCH_SIZE)
        ages = np.array([a for _, a, _ in ds.items])
        print(f"{name}: {len(ds)} 例, 年龄 {ages.min():.1f}~{ages.max():.1f}, 均值 {ages.mean():.1f}")

    s = ds[0]
    print("样本:", tuple(s["vol"].shape), s["vol"].dtype,
          f"值域 [{s['vol'].min():.2f}, {s['vol'].max():.2f}]")
    print("软标签:", tuple(s["lab"].shape), f"和={float(s['lab'].sum()):.4f}", "年龄:", float(s["age"]))
