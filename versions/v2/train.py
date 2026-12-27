# -*- coding: utf-8 -*-
"""SegMamba-Encoder 脑龄基线 —— 训练脚本（服务器版）。

改自 SFCN 基线\\train.py，替换/新增的部分：
    1. 模型：SFCNBaseline → SegMambaAge
    2. 损失：官方 my_KLDivLoss → 等价本地实现（--loss-official 可切回）
    3. 【新增】断点续训：每轮写 last.pt（含 optimizer/scheduler/epoch/best），
       --resume 自动恢复；集群抢占后不用从头再来
    4. 【新增】日志同时写 <out>/train.log，便于 nohup 后台运行时 tail
    5. 【新增】启动时打印路径/设备/显存，便于核对服务器环境
    6. 【调整】batch 默认 4（A6000 48GB）、workers 按平台、AMP 用 --amp/--no-amp

保持不变（为了与 SFCN 基线可比）：数据划分、SGD+step 调度、增强、评估指标。

常用命令（Linux 服务器）：
    # 前台试跑
    python train.py --limit 40 --epochs 2 --batch-size 2 --workers 0
    # 后台正式训练（断连不中断）
    nohup python train.py --epochs 150 --batch-size 4 > run.out 2>&1 &
    # 被抢占后续训
    python train.py --resume auto
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import (BIN_CENTERS, BIN_START, CLIP_GRAD, DATA_ROOT, DEFAULT_WORKERS, DEPTHS,
                    EXP_ROOT, FEAT_SIZE, MULTI_SCALE, N_BINS, PAPER_BATCH_SIZE,
                    PAPER_EPOCHS, PAPER_LR, PAPER_LR_GAMMA, PAPER_LR_STEP,
                    PAPER_OPTIMIZER, PAPER_WEIGHT_DECAY, PATCH_SIZE,
                    SEGMAMBA_BATCH_SIZE, SEGMAMBA_DEFAULT_AMP, VOL_SHAPE,
                    describe_paths, out_dir)
from data import NUM2VECT_SOURCE, OpenBHBDataset
from losses import SoftLabelKL
from model_age import SegMambaAge
from models.head import n_params, predict_age


def parse_args():
    p = argparse.ArgumentParser("SegMamba-encoder brain-age baseline on OpenBHB")
    p.add_argument("--data-root", default=str(DATA_ROOT), help="OpenBHB data 目录")
    p.add_argument("--out", default=str(out_dir()))
    p.add_argument("--epochs", type=int, default=PAPER_EPOCHS)
    p.add_argument("--batch-size", type=int, default=SEGMAMBA_BATCH_SIZE,
                   help="A6000 48GB 建议 4；开 AMP 后可试 6~8")
    p.add_argument("--lr", type=float, default=PAPER_LR)
    p.add_argument("--optimizer", default=PAPER_OPTIMIZER, choices=["adam", "sgd"])
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=PAPER_WEIGHT_DECAY)
    p.add_argument("--sched", default="step", choices=["step", "cosine"])
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=SEGMAMBA_DEFAULT_AMP,
                   help="bf16/fp16 混合精度。mamba kernel 与 autocast 的兼容性需实测，"
                        "若报 dtype 相关错误就加 --no-amp")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--patch-size", type=int, default=(PATCH_SIZE[0] if PATCH_SIZE else 0),
                   help="中心裁剪边长，0=完整体积")
    p.add_argument("--multi-scale", action="store_true", default=MULTI_SCALE)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--loss-official", action="store_true")
    p.add_argument("--clip", type=float, default=CLIP_GRAD,
                   help="梯度全局 L2 范数上限，与 SegMamba 原实现一致为 12；0 表示关闭")
    # ---- 服务器相关 ----
    p.add_argument("--resume", default="",
                   help="'auto' 或 ckpt 路径；从 last.pt 恢复 epoch/优化器/调度器/最优值")
    p.add_argument("--save-every", type=int, default=5, help="每 N 轮额外存一份快照，0=不存")
    # ---- v2：年龄均衡加权 ----
    p.add_argument("--age-alpha", type=float, default=0.0,
                   help="年龄桶反向频率权重指数；0=关闭（v1），v2 用 0.5")
    p.add_argument("--age-min-count", type=int, default=10,
                   help="每桶最小计数，防止稀疏桶权重放大过猛")
    return p.parse_args()


def make_age_weights(items, alpha, min_count):
    """按 84 个年龄桶的反向频率计算每样本损失权重，归一化到均值 1。

    alpha=0 返回 None（v1 行为）；alpha=0.5 为温和补偿。
    稀疏桶的计数先抬到 min_count，避免 1~2 例的桶被放大几十倍。
    """
    if alpha <= 0:
        return None
    ages = np.array([a for _, a, _ in items], dtype=np.float64)
    bins = np.clip(np.floor(ages - BIN_START).astype(int), 0, N_BINS - 1)
    cnt = np.bincount(bins, minlength=N_BINS).astype(np.float64)
    cnt = np.maximum(cnt, float(min_count))
    w = (len(ages) / (N_BINS * cnt[bins])) ** alpha
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def make_loader(args, split_names, shuffle, augment=False):
    patch = (args.patch_size,) * 3 if args.patch_size else None
    ds = OpenBHBDataset(split_names, root=Path(args.data_root), check_files=True,
                        augment=augment, patch=patch)
    if args.limit:
        ds.items = ds.items[: args.limit]
    g = torch.Generator().manual_seed(args.seed)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=(args.device == "cuda"),
        drop_last=shuffle,
        persistent_workers=args.workers > 0,
        prefetch_factor=(2 if args.workers > 0 else None),
        generator=g,
    )


def run_epoch(model, loader, device, amp_dtype, bin_centers, criterion,
              optimizer=None, clip=0.0, scaler=None, weights=None):
    """optimizer 为 None 时是评估模式。返回指标字典（含 grad_norm）。

    clip:   梯度全局 L2 范数上限，<=0 表示不裁剪。与 SegMamba 原实现一致取 12
            （light_training/trainer.py L464/L469）。
    scaler: 仅 fp16 AMP 需要；bf16 动态范围足够，不需要 GradScaler。
    """
    train = optimizer is not None
    model.train(train)

    total_loss, n_seen = 0.0, 0
    preds, gts, grad_norms = [], [], []

    for batch in loader:
        vol = batch["vol"].to(device, non_blocking=True)
        lab = batch["lab"].to(device, non_blocking=True)
        age = batch["age"].to(device, non_blocking=True)
        idx = batch["idx"].to(device, non_blocking=True)      # v2：按样本取权重

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                log_prob = model(vol)
            if train and weights is not None:
                # v2：每样本 KL，再按年龄权重加权平均
                per = F.kl_div(log_prob.float(), lab, reduction="none").sum(dim=1)
                wb = weights[idx]
                loss = (per * wb).sum() / wb.sum()
            else:
                loss = criterion(log_prob.float(), lab)
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if clip > 0:
                        # 必须先反缩放：否则范数是在放大后的梯度上算的，裁剪会每步都触发
                        scaler.unscale_(optimizer)
                        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(
                            model.parameters(), clip)))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if clip > 0:
                        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(
                            model.parameters(), clip)))
                    optimizer.step()

        total_loss += loss.item() * vol.size(0)
        n_seen += vol.size(0)
        with torch.no_grad():
            preds.append(predict_age(log_prob.float(), bin_centers).cpu())
            gts.append(age.cpu())

    pred = torch.cat(preds).numpy()
    gt = torch.cat(gts).numpy()
    err = pred - gt
    return {
        "loss": total_loss / max(n_seen, 1),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r": float(np.corrcoef(pred, gt)[0, 1]) if len(pred) > 2 else float("nan"),
        "gap_mean": float(err.mean()),
        "gap_std": float(err.std()),
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else float("nan"),
    }


def save_ckpt(path, model, opt, sched, epoch, best, args, vol_shape):
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict() if opt is not None else None,
        "scheduler": sched.state_dict() if sched is not None else None,
        "epoch": epoch,
        "best": best,
        "args": vars(args),
        "n_bins": N_BINS,
        "vol_shape": list(vol_shape),
        "num_slices_list": model.num_slices_list,
    }, path)


def load_ckpt(path, model, opt, sched, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if opt is not None and ckpt.get("optimizer"):
        opt.load_state_dict(ckpt["optimizer"])
    if sched is not None and ckpt.get("scheduler"):
        sched.load_state_dict(ckpt["scheduler"])
    best = ckpt.get("best") or {"mae": ckpt.get("val_mae", float("inf")), "epoch": ckpt.get("epoch", -1)}
    return ckpt.get("epoch", -1), best


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # 日志同时写文件（nohup 后台跑时用 tail -f 跟踪）
    log_path = out / "train.log"
    log_fh = open(log_path, "a", encoding="utf-8", buffering=1)

    def log(msg=""):
        print(msg, flush=True)
        log_fh.write(str(msg) + "\n")

    log("=" * 70)
    log(f"[启动] {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(describe_paths())
    log(f"  软标签实现 = {NUM2VECT_SOURCE}")
    if device.type == "cuda":
        log(f"  GPU = {torch.cuda.get_device_name(0)} | "
            f"显存 {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB | "
            f"torch {torch.__version__}")
    else:
        log(f"  设备 = {device}（未检测到 CUDA）")

    amp_dtype = None
    if args.amp and device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # 只有 fp16 需要 GradScaler；bf16 动态范围足够，加了反而多余
    scaler = None
    if amp_dtype == torch.float16:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler()

    train_loader = make_loader(args, ("train",), shuffle=True, augment=args.augment)
    val_loader = make_loader(args, ("internal_test",), shuffle=False)
    ext_loader = make_loader(args, ("external_test",), shuffle=False)

    # ---- v2：年龄均衡权重（只用于训练，评估一律不加权）----
    age_weights = None
    if args.age_alpha > 0:
        age_weights = make_age_weights(
            train_loader.dataset.items, args.age_alpha, args.age_min_count).to(device)
        log(f"年龄加权: alpha={args.age_alpha} min_count={args.age_min_count} | "
            f"权重范围 {float(age_weights.min()):.2f}~{float(age_weights.max()):.2f} "
            f"均值 {float(age_weights.mean()):.3f}")

    bin_centers = torch.tensor(BIN_CENTERS, dtype=torch.float32, device=device)

    vol_shape = (args.patch_size,) * 3 if args.patch_size else tuple(VOL_SHAPE)
    model = SegMambaAge(
        in_chans=1, n_bins=N_BINS, feat_size=FEAT_SIZE, depths=DEPTHS,
        vol_shape=vol_shape, multi_scale=args.multi_scale, dropout=args.dropout,
    ).to(device)
    criterion = SoftLabelKL(use_official=args.loss_official)

    if args.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=args.lr,
                              momentum=args.momentum, weight_decay=args.weight_decay)
    if args.sched == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=PAPER_LR_STEP, gamma=PAPER_LR_GAMMA)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log(f"训练 {len(train_loader.dataset)} 例 | internal {len(val_loader.dataset)} 例 | "
        f"external {len(ext_loader.dataset)} 例")
    log(f"输入 {vol_shape} | 各 stage 深度 {model.num_slices_list} | "
        f"参数 {n_params(model) / 1e6:.2f} M | "
        f"{'多尺度' if args.multi_scale else '最深层 384 维'}")
    log(f"batch {args.batch_size} | workers {args.workers} | "
        f"AMP {amp_dtype if amp_dtype else 'off'} | "
        f"{args.optimizer} lr={args.lr} wd={args.weight_decay} | sched {args.sched} | "
        f"梯度裁剪 {args.clip if args.clip > 0 else 'off'}")

    # ---- 断点续训 ----
    start_epoch, best = 0, {"mae": float("inf"), "epoch": -1}
    resume_path = None
    if args.resume:
        resume_path = out / "last.pt" if args.resume == "auto" else Path(args.resume)
        if resume_path.exists():
            ep, best = load_ckpt(resume_path, model, opt, sched, device)
            start_epoch = ep + 1
            log(f"[续训] 从 {resume_path} 恢复：已完成 {ep + 1} 轮，"
                f"历史最优 internal MAE {best['mae']:.3f}（ep {best['epoch']}）")
        else:
            log(f"[续训] 未找到 {resume_path}，从头开始")

    metrics_path = out / "metrics.csv"
    if start_epoch == 0 or not metrics_path.exists():
        with open(metrics_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_loss", "train_mae",
                                    "internal_loss", "internal_mae", "internal_rmse",
                                    "internal_r", "grad_norm", "seconds"])

    bad_epochs = 0
    for ep in range(start_epoch, args.epochs):
        t0 = time.time()
        lr_used = opt.param_groups[0]["lr"]
        tr = run_epoch(model, train_loader, device, amp_dtype, bin_centers, criterion,
                       optimizer=opt, clip=args.clip, scaler=scaler,
                       weights=age_weights)
        va = run_epoch(model, val_loader, device, amp_dtype, bin_centers, criterion,
                       optimizer=None, clip=0.0)
        sched.step()
        dt = time.time() - t0

        flag = ""
        if va["mae"] < best["mae"]:
            best = {"mae": va["mae"], "epoch": ep}
            save_ckpt(out / "best.pt", model, None, None, ep, best, args, vol_shape)
            flag = "  <- best"
            bad_epochs = 0
        else:
            bad_epochs += 1

        # 每轮都写 last.pt，保证任何时候被抢占都能续上
        save_ckpt(out / "last.pt", model, opt, sched, ep, best, args, vol_shape)
        if args.save_every and (ep + 1) % args.save_every == 0:
            save_ckpt(out / f"ep{ep + 1:03d}.pt", model, None, None, ep, best, args, vol_shape)

        log(f"ep {ep:3d} | train loss {tr['loss']:.4f} MAE {tr['mae']:5.2f} | "
            f"internal MAE {va['mae']:5.2f} r {va['r']:.3f} gap {va['gap_mean']:+.2f} | "
            f"gn {tr['grad_norm']:.1f} | {dt:.0f}s{flag}")

        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{lr_used:.2e}", f"{tr['loss']:.4f}", f"{tr['mae']:.3f}",
                                    f"{va['loss']:.4f}", f"{va['mae']:.3f}", f"{va['rmse']:.3f}",
                                    f"{va['r']:.4f}", f"{tr['grad_norm']:.2f}", f"{dt:.0f}"])

        if args.patience and bad_epochs >= args.patience:
            log(f"验证 MAE 已连续 {args.patience} 轮不降，早停")
            break

    # ---- 终评：只在 external_test 上跑一次 ----
    best_path = out / "best.pt" if (out / "best.pt").exists() else out / "last.pt"
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    b_ep, b_best = ckpt.get("epoch", -1), ckpt.get("best", best)
    ext = run_epoch(model, ext_loader, device, amp_dtype, bin_centers, criterion,
                    optimizer=None, clip=0.0)
    log("\n===== 最终评估（权重来自 ep %d，选择过程未接触本集）=====" % b_ep)
    log(f"internal_test | MAE {b_best['mae']:5.2f} 岁（选模型依据）")
    log(f"external_test | MAE {ext['mae']:5.2f} 岁 | RMSE {ext['rmse']:5.2f} | "
        f"r {ext['r']:.3f} | gap {ext['gap_mean']:+.2f}±{ext['gap_std']:.2f}")

    (out / "summary.json").write_text(json.dumps(
        {"best_epoch": b_ep, "best_internal_mae": b_best["mae"],
         "external_test": ext,
         "n_train": len(train_loader.dataset),
         "n_internal": len(val_loader.dataset),
         "n_external": len(ext_loader.dataset),
         "vol_shape": list(vol_shape),
         "num_slices_list": model.num_slices_list,
         "num2vect_source": NUM2VECT_SOURCE,
         "device": str(device),
         "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
         "args": vars(args)}, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"产物：{out}")
    log_fh.close()


if __name__ == "__main__":
    main()
