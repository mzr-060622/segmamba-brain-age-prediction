#!/usr/bin/env bash
# SegMamba 脑龄基线 —— Linux 启动脚本（零配置：路径由 config.py 自动探测）
#
# 用法：
#   bash run_server.sh              # 后台正式训练（150 轮，batch 4）
#   bash run_server.sh test         # 前台小样本（40 例 2 轮，batch 1）
#   bash run_server.sh smoke        # 形状自检，不需要数据
#   bash run_server.sh data         # 数据接口自检，不需要模型
#   bash run_server.sh resume       # 从 last.pt 续训
#
# 目录约定（传上去之后应该是这样）：
#   <root>/env/bin/python                         conda prefix 环境
#   <root>/code/segmamba_brainage_baseline/       ← 本脚本所在目录
#   <root>/data/OpenBHB/data/participants.tsv     数据根
#   <root>/ckpt/                                  输出（自动识别）
#
# 需要覆盖时（不改代码）：
#   OPENBHB_ROOT=/xxx/data  SEGMAMBA_OUT=/xxx/ckpt  PY=/xxx/python  bash run_server.sh
#   BATCH=2 WORKERS=4 bash run_server.sh          # 显存/IO 不够时降
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

# ---------------- 解释器：优先 ../env/bin/python ----------------
if [ -z "${PY:-}" ]; then
  if [ -x "$ROOT/env/bin/python" ]; then PY="$ROOT/env/bin/python"; else PY="python"; fi
fi

# ---------------- 路径：只在显式给值时导出，否则交给 config.py 自动探测 ----------------
if [ -n "${OPENBHB_ROOT:-}" ]; then export OPENBHB_ROOT; fi
if [ -n "${SEGMAMBA_OUT:-}" ]; then export SEGMAMBA_OUT; fi

export PYTHONUNBUFFERED=1                  # nohup 的日志实时刷出
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
MODE="${1:-train}"
BATCH="${BATCH:-4}"
WORKERS="${WORKERS:-8}"

echo "=== 解释器 ==="
echo "  $PY"
"$PY" -V

echo "=== 环境检查 ==="
"$PY" - <<'EOF'
import sys
import torch
print(f"  python {sys.version.split()[0]} | torch {torch.__version__} | "
      f"cuda {torch.version.cuda} | available {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(f"  GPU {p.name} | 总显存 {total / 1024 ** 3:.1f} GB | "
          f"当前空闲 {free / 1024 ** 3:.1f} GB | bf16 {torch.cuda.is_bf16_supported()}")
    if free / 1024 ** 3 < 16:
        print("  [警告] 空闲显存不足 16 GB：batch 4 大概要 30 GB，先降到 BATCH=2 或 1")
try:
    import mamba_ssm
    import causal_conv1d
    print("  mamba_ssm OK:", mamba_ssm.__file__)
except Exception as e:                                     # noqa: BLE001
    print("  [错误] mamba_ssm / causal_conv1d 未就绪：", e)
    print("         先编译：bash setup_mamba.sh <SegMamba-main 路径>")
    sys.exit(1)
EOF

case "$MODE" in
  smoke)
    "$PY" smoke_test.py --batch 1
    ;;
  data)
    "$PY" data.py
    ;;
  test)
    # 40 例 2 轮：确认数据、损失、反传链路，不追求精度
    "$PY" train.py --limit 40 --epochs 2 --batch-size 1 --workers 0
    ;;
  resume)
    "$PY" train.py --resume auto --batch-size "$BATCH" --workers "$WORKERS"
    ;;
  train)
    OUT="$("$PY" -c 'import config; print(config.out_dir())')"
    mkdir -p "$OUT"
    LOG="$OUT/nohup.$(date +%Y%m%d_%H%M%S).log"
    echo "=== 后台训练 ==="
    echo "  输出 $OUT"
    echo "  日志 $LOG"
    nohup "$PY" train.py --epochs 150 --batch-size "$BATCH" --workers "$WORKERS" \
        > "$LOG" 2>&1 &
    echo "  PID $!   跟踪： tail -f \"$LOG\""
    ;;
  *)
    echo "未知模式：$MODE（可用 smoke / data / test / resume / train）"
    exit 1
    ;;
esac
