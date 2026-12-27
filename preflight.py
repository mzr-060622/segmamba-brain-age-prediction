#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SegMamba 脑龄基线 —— pod 部署自检（只读，不改任何文件）。

用法：
    python preflight.py                                   # 自动找 ../data 或 ./data
    python preflight.py --data-root /path/to/OpenBHB/data  # 显式指定数据根目录
    python preflight.py --skip-data                       # 只查运行环境，不碰数据
    python preflight.py --data-root /path/to/OpenBHB/data --skip-size  # 跳过全量体积遍历

退出码：0 = 无 FAIL；1 = 有 FAIL。

检查项：
    1. Python / torch / CUDA / GPU（含按显存给出的 batch 建议）
    2. mamba_ssm 是否支持 bimamba_type="v3"（真的前向一次，不是只看 import）
    3. causal_conv1d、einops、transformers、numpy、scipy
    4. nvcc / gcc / ninja（之后若要重新编译才需要）
    5. 数据：participants.tsv、split 计数、每个 sub 的 npy 是否存在、形状/dtype、总体积
    6. 输出目录可写、剩余磁盘
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent

NPY_TMPL = "sub-{pid}_preproc-cat12vbm_desc-gm_T1w.npy"
VOL_SHAPE = (121, 145, 121)
SPLITS = [("train", "train"), ("internal_test", "val"), ("external_test", "val")]

SYM = {"OK": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]", "SKIP": "[SKIP]"}


class Report:
    def __init__(self) -> None:
        self.items = []

    def add(self, level, name, detail="", fix=""):
        self.items.append((level, name, detail, fix))
        line = f"{SYM[level]} {name}"
        if detail:
            line += f"  |  {detail}"
        print(line)
        if fix and level in ("WARN", "FAIL"):
            for ln in str(fix).splitlines():
                print(f"          -> {ln}")

    def n(self, level):
        return sum(1 for i in self.items if i[0] == level)


# --------------------------------------------------------------------------- #
# 运行环境
# --------------------------------------------------------------------------- #
def check_python(rep: Report):
    v = sys.version_info
    if v >= (3, 9):
        rep.add("OK", "Python", f"{sys.version.split()[0]}  ({sys.executable})")
    else:
        rep.add("FAIL", "Python", sys.version.split()[0],
                "需要 >=3.9（train.py 用了 argparse.BooleanOptionalAction）")
    if v >= (3, 12):
        rep.add("WARN", "Python 版本偏新", sys.version.split()[0],
                "2024 年初的 mamba 代码没在 3.12 上验证过；py3.10 最稳")


def check_torch(rep: Report):
    try:
        import torch
    except Exception as e:                                   # noqa: BLE001
        rep.add("FAIL", "import torch", f"{type(e).__name__}: {e}",
                "先装 torch（见 requirements.txt）")
        return None

    ok = bool(torch.cuda.is_available())
    rep.add("OK" if ok else "FAIL", "torch",
            f"{torch.__version__} | 编译用 CUDA {torch.version.cuda} | cuda 可用 {ok}",
            "" if ok else "CPU 上跑 150 轮不现实；检查驱动、容器是否 --gpus all、CUDA_VISIBLE_DEVICES")

    try:
        cv = torch.version.cuda or ""
        if cv.startswith("12") and tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 1):
            rep.add("WARN", "torch/CUDA 组合", f"torch {torch.__version__} + cu{cv}", "")
    except Exception:                                        # noqa: BLE001
        pass
    return torch


def check_gpu(rep: Report, torch):
    if torch is None:
        return
    if not torch.cuda.is_available():
        return
    try:
        props = torch.cuda.get_device_properties(0)
        gb = props.total_memory / 1024 ** 3
        bf16 = torch.cuda.is_bf16_supported()
        ndev = torch.cuda.device_count()
        sm = f"sm_{props.major}{props.minor}"
    except Exception as e:                                   # noqa: BLE001
        rep.add("FAIL", "读取 GPU 属性", f"{type(e).__name__}: {e}", "")
        return

    if gb >= 40:
        advice = "batch 4 是默认值，显存够可试 6"
    elif gb >= 20:
        advice = "用 --batch-size 2"
    else:
        advice = "用 --batch-size 1，并加 --patch-size 96"

    rep.add("OK", "GPU", f"{props.name} | {gb:.1f} GB | {sm} | bf16 {bf16} | 卡数 {ndev} | 建议 {advice}")

    if ndev > 1:
        rep.add("WARN", "多卡", f"检测到 {ndev} 张卡",
                "本基线没有实现 DDP/DataParallel，只会用 0 号卡（其余闲置）")
    if props.major == 8 and props.minor >= 9:                # 4090 / L40 之类
        rep.add("WARN", "算力与预编译 kernel", sm,
                "mamba 的 setup.py 只生成 sm_70/80，首次前向会 JIT 编译 PTX，等几十秒属正常")


def check_torch_ext(rep: Report):
    """nvcc / gcc / ninja —— 只有需要重新编译 mamba 时才用得上。"""
    try:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception:                                        # noqa: BLE001
        rep.add("SKIP", "nvcc", "torch 不可用")
        return

    if CUDA_HOME is None:
        rep.add("WARN", "nvcc", "未找到（CUDA_HOME 为空）",
                "若还要编译 mamba：conda install -c nvidia cuda-toolkit=11.7（版本要与 torch 匹配），"
                "或 module load cuda/11.7")
    else:
        try:
            out = subprocess.check_output([str(Path(CUDA_HOME) / "bin" / "nvcc"), "-V"],
                                          text=True, stderr=subprocess.STDOUT)
            line = [l for l in out.splitlines() if "release" in l]
            rep.add("OK", "nvcc", (line[-1].strip() if line else out.strip()[:80]) + f"  ({CUDA_HOME})")
            if torch.version.cuda:
                nv_major = 0
                if line:
                    tail = line[-1].split("release")[-1].strip()
                    nv_major = int(tail.split(".")[0])
                t_major = int(torch.version.cuda.split(".")[0])
                if nv_major and nv_major != t_major:
                    rep.add("FAIL", "nvcc 与 torch 不匹配",
                            f"nvcc CUDA {nv_major}.x vs torch 编译用 {torch.version.cuda}",
                            "大版本必须一致，否则编译出的 .so import 时会报 undefined symbol")
        except Exception as e:                               # noqa: BLE001
            rep.add("WARN", "nvcc", f"调用失败: {e}", "")

    gcc = shutil.which("gcc")
    if gcc:
        try:
            ver = subprocess.check_output([gcc, "-dumpversion"], text=True).strip()
        except Exception:                                    # noqa: BLE001
            ver = "?"
        rep.add("OK", "gcc", ver)
        if ver != "?" and torch.version.cuda and torch.version.cuda.startswith("11"):
            try:
                if int(ver.split(".")[0]) >= 12:
                    rep.add("WARN", "gcc 版本偏高", f"gcc {ver} + CUDA 11.x",
                            "CUDA 11.7 官方只支持到 gcc 11；可能需要在编译时加 -allow-unsupported-compiler")
            except ValueError:
                pass
    else:
        rep.add("WARN", "gcc", "未找到", "编译 mamba 需要 g++（yum/apt install gcc gcc-c++）")

    try:
        import ninja
        rep.add("OK", "ninja", getattr(ninja, "BIN_DIR", "已安装"))
    except Exception:                                        # noqa: BLE001
        rep.add("WARN", "ninja", "未安装", "pip install ninja（不装也能编，但慢很多）")


def check_deps(rep: Report, torch):
    mods = [
        ("numpy", "数据读取"),
        ("scipy", "找不到官方 num2vect 时的回退实现"),
        ("einops", "mamba_ssm 直接依赖"),
        ("transformers", "mamba_ssm/__init__.py 顶层会 import 它，缺了 import mamba_ssm 就失败"),
    ]
    for name, why in mods:
        try:
            m = __import__(name)
            ver = getattr(m, "__version__", "?")
            rep.add("OK", name, f"{ver}  ({why})")
        except Exception as e:                               # noqa: BLE001
            rep.add("FAIL", name, f"{type(e).__name__}: {e}", f"{why}；pip install {name}")

    # numpy 2.x 与 torch<2.3 的 C-ABI 不兼容
    try:
        import numpy as np
        if torch is not None:
            tver = tuple(int(x) for x in torch.__version__.split(".")[:2])
            if int(np.__version__.split(".")[0]) >= 2 and tver < (2, 3):
                rep.add("FAIL", "numpy 2.x 与 torch", f"numpy {np.__version__} + torch {torch.__version__}",
                        "装 numpy<2（pip install 'numpy<2'），否则 import torch 会报 _ARRAY_API not found")
    except Exception:                                        # noqa: BLE001
        pass


def check_causal_conv1d(rep: Report):
    """causal_conv1d 不是可选项。

    mamba_ssm/ops/selective_scan_interface.py 第 9-11 行是顶层硬 import：
        from causal_conv1d import causal_conv1d_fn
        import causal_conv1d_cuda
    （mamba_simple.py 里那个 try/except 只是第二道包装，救不了这条链。）
    所以缺了它，`import mamba_ssm` 会直接 ImportError。
    """
    try:
        import causal_conv1d
        import causal_conv1d_cuda  # noqa: F401
        rep.add("OK", "causal_conv1d",
                f"{getattr(causal_conv1d, '__version__', '?')}（含 causal_conv1d_cuda 扩展）")
    except Exception as e:                                   # noqa: BLE001
        rep.add("FAIL", "causal_conv1d", f"{type(e).__name__}: {e}",
                "硬依赖，不是可选：selective_scan_interface.py 顶层 import 它和 causal_conv1d_cuda。\n"
                "编译：bash setup_mamba.sh <SegMamba-main 路径>")


def check_mamba(rep: Report):
    try:
        import torch
    except Exception:                                        # noqa: BLE001
        rep.add("SKIP", "mamba_ssm", "torch 不可用，跳过")
        return

    try:
        import mamba_ssm
        from mamba_ssm import Mamba
    except Exception as e:                                   # noqa: BLE001
        msg = str(e)
        fix = "未安装或未编译。用 setup_mamba.sh 编译仓库内那份（官方 pip 版没有 v3）。"
        if "causal_conv1d" in msg:
            fix = "缺 causal_conv1d（selective_scan_interface 顶层硬 import），先编译它。"
        elif "transformers" in msg:
            fix = "缺 transformers（mamba_ssm/__init__.py -> utils/hf.py 顶层 import）。"
        elif "einops" in msg:
            fix = "缺 einops（mamba_ssm 各处 rearrange 都要用）。"
        rep.add("FAIL", "import mamba_ssm", f"{type(e).__name__}: {msg[:200]}", fix)
        return

    src = str(getattr(mamba_ssm, "__file__", "?"))
    ver = str(getattr(mamba_ssm, "__version__", "?"))
    try:
        import inspect
        params = inspect.signature(Mamba.__init__).parameters
    except Exception:                                        # noqa: BLE001
        params = {}

    if "bimamba_type" not in params:
        rep.add("FAIL", "mamba_ssm 版本", f"v{ver} @ {src}",
                "这是官方版（没有 bimamba_type）。pip 会优先下载官方预编译 wheel，"
                "必须 MAMBA_FORCE_BUILD=TRUE 且删掉旧包后重装")
        return
    rep.add("OK", "mamba_ssm", f"v{ver} @ {src}（含 bimamba_type）")

    if not torch.cuda.is_available():
        rep.add("SKIP", "v3 前向", "无 CUDA")
        return

    t0 = time.time()
    try:
        m = Mamba(d_model=48, d_state=16, d_conv=4, expand=2,
                  bimamba_type="v3", nslices=61).cuda()
        x = torch.randn(1, 61 * 73, 48, device="cuda")
        with torch.no_grad():
            y = m(x)
        assert tuple(y.shape) == tuple(x.shape), f"输出形状 {tuple(y.shape)} != 输入 {tuple(x.shape)}"
        rep.add("OK", "v3 三向扫描前向",
                f"(1,{61 * 73},48) -> {tuple(y.shape)}，{time.time() - t0:.1f}s")
        del m, x, y
        torch.cuda.empty_cache()
    except Exception as e:                                   # noqa: BLE001
        rep.add("FAIL", "v3 三向扫描前向", f"{type(e).__name__}: {str(e)[:400]}",
                "说明装的是旧 kernel 或 kernel 与 GPU 架构不匹配；看完整 traceback")


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def _guess_data_root(explicit: str) -> Path | None:
    cands = []
    if explicit:
        cands.append(Path(explicit))
    if os.environ.get("OPENBHB_ROOT"):
        cands.append(Path(os.environ["OPENBHB_ROOT"]))
    cands += [CODE_DIR.parent / "data", CODE_DIR / "data", Path.cwd() / "data"]
    for c in cands:
        try:
            if (c / "participants.tsv").exists():
                return c.resolve()
        except OSError:
            continue
    return None


def _npy(root: Path, pid: str, split_dir: str) -> Path:
    return root / split_dir / "derivatives" / f"sub-{pid}" / "ses-1" / NPY_TMPL.format(pid=pid)


def check_data(rep: Report, root: Path, skip_size: bool):
    tsv = root / "participants.tsv"
    if not tsv.exists():
        rep.add("FAIL", "participants.tsv", f"缺失: {tsv}",
                "年龄标签和 split 都在这个文件里（3984 行）。只传 npy 不传它 = 无法训练")
        return

    try:
        with open(tsv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    except Exception as e:                                   # noqa: BLE001
        rep.add("FAIL", "读取 participants.tsv", f"{type(e).__name__}: {e}", "")
        return

    if not rows:
        rep.add("FAIL", "participants.tsv", "0 行", "")
        return
    cols = set(rows[0].keys())
    need = {"participant_id", "age", "split"}
    if not need <= cols:
        rep.add("FAIL", "participants.tsv 列名", f"缺少 {sorted(need - cols)}；实际 {sorted(cols)}",
                "列名必须与 OpenBHB 原始文件一致（tab 分隔）")
        return
    rep.add("OK", "participants.tsv", f"{len(rows)} 例 | {tsv}")

    cnt = Counter(r.get("split", "").strip() for r in rows)
    known = {s for s, _ in SPLITS}
    rep.add("OK", "split 计数", "  ".join(f"{k}={v}" for k, v in sorted(cnt.items())))
    unknown = set(cnt) - known
    if unknown:
        rep.add("FAIL", "未知 split 值", str(sorted(unknown)),
                f"代码只认 {sorted(known)}；注意内部/外部测试的 npy 都放在 val/ 目录下")

    # 年龄可解析
    bad_age = 0
    for r in rows:
        try:
            float(r["age"])
        except Exception:                                    # noqa: BLE001
            bad_age += 1
    if bad_age:
        rep.add("WARN", "年龄缺失", f"{bad_age} 例无有效 age（会被跳过）", "")

    # 每个受试者的 npy
    for split, sub in SPLITS:
        pids = [r["participant_id"].strip() for r in rows if r["split"].strip() == split]
        if not pids:
            rep.add("FAIL", f"npy [{split}]", "该 split 没有样本", "")
            continue
        missing = [p for p in pids if not _npy(root, p, sub).exists()]
        if missing:
            sample = _npy(root, missing[0], sub)
            rep.add("FAIL", f"npy [{split}]", f"{len(missing)}/{len(pids)} 个缺失，例: {sample}",
                    "上传中断或只传了部分受试者；data.py 会静默跳过缺失样本，"
                    "训练会悄悄变少，务必先补齐")
        else:
            rep.add("OK", f"npy [{split}]", f"{len(pids)}/{len(pids)} 全部存在（{sub}/derivatives/...）")

    # 抽查一个体积
    probe = None
    for split, sub in SPLITS:
        for r in rows:
            if r["split"].strip() == split:
                p = _npy(root, r["participant_id"].strip(), sub)
                if p.exists():
                    probe = p
                    break
        if probe:
            break
    if probe:
        try:
            import numpy as np
            a = np.load(probe, mmap_mode="r")
            shp, dt = tuple(a.shape), str(a.dtype)
            if tuple(a.squeeze().shape) == VOL_SHAPE:
                rep.add("OK", "单例形状", f"{shp} {dt}（squeeze 后 {VOL_SHAPE}）")
            else:
                rep.add("FAIL", "单例形状", f"{shp} {dt}，squeeze 后 {tuple(a.squeeze().shape)}",
                        f"期望 {VOL_SHAPE}；若拿到的是 *_ROI.npy 或 1.5mm 之外的模板就错了")
            if dt == "float64":
                rep.add("WARN", "dtype=float64", f"{probe.name}",
                        "data.py 会转 float32，能跑；但读盘量翻倍。可选：一次性转成 float32，"
                        "63GB -> 约 31GB，DataLoader 快一倍")
            del a
        except Exception as e:                               # noqa: BLE001
            rep.add("FAIL", "读取单例 npy", f"{type(e).__name__}: {e}", str(probe))
    else:
        rep.add("FAIL", "单例形状", "找不到任何一个 npy", "")

    if skip_size:
        rep.add("SKIP", "数据体积", "已跳过（--skip-size）")
        return

    t0 = time.time()
    total = 0
    n = 0
    for p in root.glob("*/derivatives/*/ses-1/*_T1w.npy"):
        try:
            total += p.stat().st_size
            n += 1
        except OSError:
            pass
    rep.add("OK" if n else "FAIL", "数据体积",
            f"{n} 个 *_T1w.npy，{total / 1024 ** 3:.1f} GB（{time.time() - t0:.1f}s 统计）",
            "" if n else "一个都没找到：目录层级应为 data/{train,val}/derivatives/sub-*/ses-1/*.npy")

    roi = sum(1 for _ in root.glob("*/derivatives/*/ses-1/*_ROI.npy"))
    if roi:
        rep.add("WARN", "多余的 ROI 文件", f"{roi} 个 *_ROI.npy",
                "本基线只用 *_T1w.npy；ROI 文件白占空间（约是 T1w 的 3 倍），"
                "若不是别的实验要用可以删")


def check_output(rep: Report, out_dir: Path):
    p = out_dir
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        free = shutil.disk_usage(str(p)).free / 1024 ** 3
        ok = os.access(str(p), os.W_OK)
        rep.add("OK" if ok else "FAIL", "输出目录", f"{out_dir}（最近已存在: {p}，可写 {ok}，剩余 {free:.0f} GB）",
                "" if ok else "换一个 --out 路径")
        if ok and free < 20:
            rep.add("WARN", "剩余空间", f"{free:.0f} GB",
                    "last.pt 每轮重写约 110MB，快照每 5 轮 53MB；建议留 20GB 以上")
    except OSError as e:
        rep.add("WARN", "磁盘", str(e), "")


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser("SegMamba brain-age pod preflight")
    p.add_argument("--data-root", default="", help="OpenBHB data 目录（含 participants.tsv）")
    p.add_argument("--out", default="", help="训练输出目录，用于检查可写与剩余空间")
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--skip-size", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    rep = Report()

    print("=" * 78)
    print(f"SegMamba 脑龄基线 · pod 自检  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"代码目录 {CODE_DIR}")
    print(f"工作目录 {Path.cwd()}    平台 {sys.platform}")
    print("=" * 78)

    check_python(rep)
    torch = check_torch(rep)
    check_gpu(rep, torch)
    check_deps(rep, torch)
    check_causal_conv1d(rep)
    check_mamba(rep)
    check_torch_ext(rep)

    data_root = None
    if args.skip_data:
        rep.add("SKIP", "数据", "--skip-data")
    else:
        data_root = _guess_data_root(args.data_root)
        if data_root is None:
            rep.add("FAIL", "数据根目录", "找不到含 participants.tsv 的目录",
                    "用 --data-root 指定，或 export OPENBHB_ROOT=/xxx/data")
        else:
            check_data(rep, data_root, args.skip_size)

    out_dir = Path(args.out) if args.out else (CODE_DIR.parent / "runs" / "segmamba_age")
    check_output(rep, out_dir)

    print("-" * 78)
    fails, warns = rep.n("FAIL"), rep.n("WARN")
    if fails:
        print(f"结论：{fails} 项 FAIL / {warns} 项 WARN —— 按上面的 -> 逐项修，先别开训。")
    else:
        print(f"结论：环境可用（{warns} 项 WARN）。建议先小样本试跑：")
        print("  python train.py --limit 40 --epochs 2 --batch-size 1 --workers 0 "
              f"--out {out_dir}")

    print()
    print("训练前建议 export（按你的 env/code/data 布局）：")
    if data_root:
        print(f"  export OPENBHB_ROOT={data_root}")
    print(f"  export SEGMAMBA_OUT={CODE_DIR.parent}")
    print("  # 注意：train.py 的 --out 默认是 $SEGMAMBA_OUT/runs/segmamba_age，")
    print("  # 所以 SEGMAMBA_OUT 给到 code 的上一级，别再给到 runs/segmamba_age（会套两层）")
    print("  export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8")
    print("=" * 78)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
