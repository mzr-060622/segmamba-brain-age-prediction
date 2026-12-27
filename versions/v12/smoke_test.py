# -*- coding: utf-8 -*-
"""冒烟测试：不需要数据，验证「编码器 + 分桶头」的形状链路与显存占用。

用途：装完 mamba_ssm 后第一时间跑这个，确认三件事
    1. mamba_ssm 的 bimamba_type="v3" 可用（编译成功）
    2. num_slices 与输入尺寸匹配（不匹配会在构造时报错，而不是训练中途崩）
    3. 前向输出是 (B,84) 的 log 概率，且能解码成年龄

用法：
    python smoke_test.py                      # 默认 (121,145,121)
    python smoke_test.py --shape 96,96,96     # 试其他尺寸
    python smoke_test.py --batch 2 --amp      # 试 batch 与混合精度
"""
import argparse
import time

import torch

from config import CONV_STEM_DIMS, DEPTHS, MAMBA_DIMS, N_BINS, VOL_SHAPE


def parse_args():
    p = argparse.ArgumentParser("SegMamba-encoder brain-age smoke test")
    p.add_argument("--shape", default=",".join(map(str, VOL_SHAPE)),
                   help="输入体积尺寸，逗号分隔，如 121,145,121")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--multi-scale", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    shape = tuple(int(s) for s in args.shape.split(","))
    device = torch.device(args.device)

    from model_age import SegMambaAge
    from models.head import n_params, predict_age
    from models.segmamba_encoder import infer_stage_depths

    print(f"设备 {device} | torch {torch.__version__} | 输入 {shape} | batch {args.batch}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU {torch.cuda.get_device_name(0)} | {props.total_memory / 1024 ** 3:.1f} GB | "
              f"capability {props.major}.{props.minor} | bf16 {torch.cuda.is_bf16_supported()}")
    # v5：Mamba 的输入是卷积前端的输出（121→61→30），深度按 30³ 推导
    mamba_shape = tuple((n + 2 * 1 - 3) // 2 + 1 for n in shape)
    mamba_shape = tuple((n + 0 - 3) // 2 + 1 for n in mamba_shape)
    print(f"Mamba 输入 {mamba_shape} | 各 stage 深度："
          f"{infer_stage_depths(mamba_shape, len(DEPTHS), stem=(1, 1, 0))}")

    model = SegMambaAge(
        in_chans=1, n_bins=N_BINS, conv_dims=CONV_STEM_DIMS, mamba_dims=MAMBA_DIMS,
        depths=DEPTHS, vol_shape=shape,
    ).to(device).eval()

    print(f"模型实际 num_slices_list：{model.num_slices_list}")
    print(f"参数量：{n_params(model) / 1e6:.2f} M")

    # 逐尺度打印形状（hook 挂在每个 stage 的 Sequential 上）
    shapes = []

    def hook(_m, _inp, out):
        shapes.append(tuple(out.shape))

    for st in model.encoder.stages:
        st.register_forward_hook(hook)

    x = torch.randn(args.batch, 1, *shape, device=device)
    amp_dtype = None
    if args.amp and device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            log_prob = model(x)
    dt = time.time() - t0

    for i, s in enumerate(shapes):
        print(f"  stage {i}: {s}")
    print(f"输出 log_prob: {tuple(log_prob.shape)}  和={log_prob.exp().sum(1).mean().item():.4f}（应接近 1）")

    centers = torch.arange(N_BINS, dtype=torch.float32, device=device) + 5.5
    age = predict_age(log_prob.float(), centers)
    print(f"解码年龄示例：{age.tolist()}")
    print(f"单次前向 {dt * 1000:.0f} ms")
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1024 ** 2
        total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
        print(f"峰值显存 {peak:.0f} MB / 总显存 {total:.0f} MB")
        # 训练时还有梯度与优化器状态，经验约为前向峰值的 2.5~3 倍（SGD 无动量缓存时偏低）
        budget = 0.85 * total
        print(f"按训练≈3×前向粗估，batch={args.batch} 训练约需 {peak * 3 / 1024:.1f} GB，"
              f"该卡可容纳约 {int(budget / (peak * 3)) * args.batch} 的 batch")
    print("\n[OK] 形状链路打通")


if __name__ == "__main__":
    main()
