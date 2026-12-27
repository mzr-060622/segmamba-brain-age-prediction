#!/usr/bin/env bash
# 在 pod 上编译 SegMamba 私有版 mamba_ssm（支持 bimamba_type="v3"）+ causal_conv1d
#
# 用法：
#   bash setup_mamba.sh /path/to/code/SegMamba-main
#   PY=/path/to/env/seg/bin/python bash setup_mamba.sh /path/to/code/SegMamba-main
#   MAX_JOBS=4 bash setup_mamba.sh ...        # 内存/核数紧张时降到 4
#
# 关键点（踩过的坑写在注释里）：
#   1. 必须 MAMBA_FORCE_BUILD=TRUE。否则 pip 走 bdist_wheel，会优先去 GitHub
#      releases 下官方 1.0.1 的预编译 wheel —— 那个没有 v3，装完 import 成功但
#      一建模型就 TypeError: unexpected keyword 'bimamba_type'。
#   2. 必须 --no-build-isolation：setup.py 顶层 import torch，隔离环境里没有 torch。
#   3. 必须 --no-deps：否则 pip 可能顺手把 torch 换成别的版本。
#   4. 先装 causal_conv1d，再装 mamba。causal_conv1d 不是"快路径可选"：
#      mamba_ssm/ops/selective_scan_interface.py 第 9-11 行是顶层硬 import
#      （from causal_conv1d import causal_conv1d_fn / import causal_conv1d_cuda），
#      缺了它 `import mamba_ssm` 直接失败。
#   5. transformers / einops 必须手动装：mamba_ssm/__init__.py 顶层 import 了
#      MambaLMHeadModel -> transformers，缺了连 import mamba_ssm 都过不去。
set -euo pipefail

REPO="${1:-$HOME/code/SegMamba-main}"
PY="${PY:-python}"
MAX_JOBS="${MAX_JOBS:-8}"
export MAX_JOBS

die() { echo "[错误] $*" >&2; exit 1; }
say() { echo; echo "==================== $* ===================="; }

say "0/6 解释器"
$PY - <<'EOF'
import sys
print("python", sys.version.split()[0], "|", sys.executable)
EOF

say "1/6 编译前置检查"
$PY - <<'EOF'
import os, re, shutil, subprocess, sys
import torch
from torch.utils.cpp_extension import CUDA_HOME

print("torch", torch.__version__, "| torch 编译用 CUDA", torch.version.cuda)
if CUDA_HOME is None:
    print("[FAIL] 找不到 nvcc（CUDA_HOME=None）。")
    print("       方案：conda install -c nvidia cuda-toolkit=11.7  （或 module load cuda/11.7）")
    sys.exit(1)
nvcc = os.path.join(str(CUDA_HOME), "bin", "nvcc")
out = subprocess.check_output([nvcc, "-V"], text=True, stderr=subprocess.STDOUT)
m = re.search(r"release (\d+)\.(\d+)", out)
nv = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
tc = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
print("nvcc", f"{nv[0]}.{nv[1]}", "| CUDA_HOME", CUDA_HOME)
if nv[0] != tc[0]:
    print(f"[FAIL] nvcc 大版本 {nv[0]} != torch 编译用 CUDA {tc[0]}")
    print("       混用会在 import 扩展时报 undefined symbol。装一个与 torch 同大版本的 CUDA Toolkit。")
    sys.exit(1)

gcc = shutil.which("gcc")
print("gcc", subprocess.check_output([gcc, "-dumpversion"], text=True).strip() if gcc else "缺失")
if not gcc:
    print("[WARN] 没有 gcc，编译会失败")
if gcc and tc[0] == 11:
    ver = subprocess.check_output([gcc, "-dumpversion"], text=True).strip()
    if ver and int(ver.split(".")[0]) >= 12:
        print("[WARN] gcc>=12 对 CUDA 11.x 不受官方支持；若报 unsupported GNU version，")
        print("       装 gcc-11 并把 CC/CXX 指向它，或在 nvcc 参数里加 -allow-unsupported-compiler")
try:
    import ninja  # noqa: F401
    print("ninja ok")
except ImportError:
    print("[WARN] ninja 缺失，下一步会装")
print("MAX_JOBS =", os.environ.get("MAX_JOBS"))
EOF

say "2/6 安装编译依赖（不动 torch）"
$PY -m pip install -q --upgrade pip setuptools wheel packaging ninja
$PY -m pip install -q "einops>=0.7" "transformers==4.39.3"

say "3/6 编译 causal_conv1d（约 3-8 分钟）"
cd "$REPO/causal-conv1d"
CAUSAL_CONV1D_FORCE_BUILD=TRUE \
  $PY -m pip install --no-build-isolation --no-deps --force-reinstall .

say "4/6 编译 mamba_ssm（约 8-20 分钟，nvcc 会吃满 CPU）"
cd "$REPO/mamba"
MAMBA_FORCE_BUILD=TRUE \
  $PY -m pip install --no-build-isolation --no-deps --force-reinstall .

say "5/6 校验（含一次真实的 v3 前向）"
cd "$REPO/.."
$PY - <<'EOF'
import inspect
import torch
import mamba_ssm
from mamba_ssm import Mamba

print("mamba_ssm", getattr(mamba_ssm, "__version__", "?"), mamba_ssm.__file__)
if "bimamba_type" not in inspect.signature(Mamba.__init__).parameters:
    raise SystemExit(
        "[FAIL] 装成了官方版：没有 bimamba_type。\n"
        "       pip 下载了预编译 wheel。清理后重建：\n"
        "       pip uninstall -y mamba_ssm causal_conv1d\n"
        "       然后确认 MAMBA_FORCE_BUILD=TRUE 再跑本脚本")
print("bimamba_type 参数 OK")

if torch.cuda.is_available():
    m = Mamba(d_model=48, d_state=16, d_conv=4, expand=2,
              bimamba_type="v3", nslices=61).cuda()
    x = torch.randn(1, 61 * 73, 48, device="cuda")
    y = m(x)
    assert tuple(y.shape) == tuple(x.shape), (x.shape, y.shape)
    print("v3 前向 OK:", tuple(x.shape), "->", tuple(y.shape))
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("[WARN] 没有 CUDA，跳过前向验证")
EOF

say "6/6 完成"
echo "接下来："
echo "  cd <你的 code 目录> && $PY preflight.py --data-root <你的 data 目录>"
echo "  $PY train.py --limit 40 --epochs 2 --batch-size 1 --workers 0"
echo
echo "提示：若报 'unsupported GNU version' / 'no matching function for call to ...'，"
echo "      大概率是 torch 版本太新，回退到 py3.10 + torch2.0.1+cu117 再编译最省事。"
