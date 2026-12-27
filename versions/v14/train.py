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

from config import (BIN_CENTERS, CLIP_GRAD, CONV_STEM_DIMS, DATA_ROOT,
                    DEFAULT_WORKERS, DEPTHS, EXP_ROOT, FEAT_SIZE, MAMBA_DIMS,
                    MULTI_SCALE, N_BINS, PAPER_BATCH_SIZE, PAPER_EPOCHS,
                    PAPER_LR, PAPER_LR_GAMMA, PAPER_LR_STEP, PAPER_OPTIMIZER,
                    PAPER_WEIGHT_DECAY, PATCH_SIZE, SEGMAMBA_BATCH_SIZE,
                    SEGMAMBA_DEFAULT_AMP, VOL_SHAPE, describe_paths, out_dir)
from data import NUM2VECT_SOURCE, OpenBHBDataset
from losses import SoftLabelKL
from model_age import SegMambaAge
from models.head import n_params, predict_age

# 滑动平均选法的窗口：对第 i 轮取 [i-2, i+2] 内实际存在的轮次求平均（事先固定，不搜索）
SMOOTH_WINDOW = 5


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
    return p.parse_args()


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
              optimizer=None, clip=0.0, scaler=None):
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

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                log_prob = model(vol)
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



def metrics_path_before(out):
    """续训读取 metrics.csv 时，文件可能尚未建好；此处只返回路径。"""
    return out / "metrics.csv"


def ckpt_best_smooth(path, default):
    """从 best_smooth.pt 读取此前记录的平滑最优（不存在则返回 default）。"""
    p = path.parent / "best_smooth.pt"
    if p.exists():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return ck.get("best_smooth", default)
    return default


def read_val_hist(metrics_csv, upto_ep):
    """从 metrics.csv 读回已完成各轮的内部 MAE（续训后继续计算平滑分用）。"""
    hist = []
    if metrics_csv.exists():
        with metrics_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["epoch"]) <= upto_ep:
                    hist.append(float(r["internal_mae"]))
    return hist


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
    bin_centers = torch.tensor(BIN_CENTERS, dtype=torch.float32, device=device)

    vol_shape = (args.patch_size,) * 3 if args.patch_size else tuple(VOL_SHAPE)
    model = SegMambaAge(
        in_chans=1, n_bins=N_BINS, conv_dims=CONV_STEM_DIMS, mamba_dims=MAMBA_DIMS,
        depths=DEPTHS, vol_shape=vol_shape, dropout=args.dropout,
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
        f"评估集 = OpenMind（v14）")
    log(f"输入 {vol_shape} | 各 stage 深度 {model.num_slices_list} | "
        f"参数 {n_params(model) / 1e6:.2f} M | "
        f"卷积前端 {CONV_STEM_DIMS} | Mamba {MAMBA_DIMS} | 最深层 {MAMBA_DIMS[-1]} 维")
    log(f"batch {args.batch_size} | workers {args.workers} | "
        f"AMP {amp_dtype if amp_dtype else 'off'} | "
        f"{args.optimizer} lr={args.lr} wd={args.weight_decay} | sched {args.sched} | "
        f"梯度裁剪 {args.clip if args.clip > 0 else 'off'}")

    # ---- 断点续训 ----
    start_epoch, best = 0, {"mae": float("inf"), "epoch": -1}
    val_hist = []                                   # 历轮内部 MAE，供平滑分使用
    best_smooth = {"mae": float("inf"), "epoch": -1}
    resume_path = None
    if args.resume:
        resume_path = out / "last.pt" if args.resume == "auto" else Path(args.resume)
        if resume_path.exists():
            ep, best = load_ckpt(resume_path, model, opt, sched, device)
            best_smooth = ckpt_best_smooth(resume_path, best_smooth)
            val_hist = read_val_hist(metrics_path_before(out), ep)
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
                       optimizer=opt, clip=args.clip, scaler=scaler)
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

        # 平滑分：最近 SMOOTH_WINDOW 轮内部 MAE 的均值（含当轮，两端用实际存在的轮次）
        val_hist.append(va["mae"])
        lo = max(0, len(val_hist) - SMOOTH_WINDOW)
        sm = sum(val_hist[lo:]) / (len(val_hist) - lo)
        if sm < best_smooth["mae"]:
            best_smooth = {"mae": sm, "epoch": ep}
            ck = {"model": model.state_dict(), "epoch": ep, "best": best,
                  "best_smooth": best_smooth, "args": vars(args), "n_bins": N_BINS,
                  "vol_shape": list(vol_shape), "num_slices_list": model.num_slices_list}
            torch.save(ck, out / "best_smooth.pt")
            flag += "  <- smooth"

        # 每轮都写 last.pt，保证任何时候被抢占都能续上
        save_ckpt(out / "last.pt", model, opt, sched, ep, best, args, vol_shape)
        if args.save_every and (ep + 1) % args.save_every == 0:
            save_ckpt(out / f"ep{ep + 1:03d}.pt", model, None, None, ep, best, args, vol_shape)

        log(f"ep {ep:3d} | train loss {tr['loss']:.4f} MAE {tr['mae']:5.2f} | "
            f"internal MAE {va['mae']:5.2f} r {va['r']:.3f} gap {va['gap_mean']:+.2f} | "
            f"smooth {sm:5.2f} | gn {tr['grad_norm']:.1f} | {dt:.0f}s{flag}")

        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{lr_used:.2e}", f"{tr['loss']:.4f}", f"{tr['mae']:.3f}",
                                    f"{va['loss']:.4f}", f"{va['mae']:.3f}", f"{va['rmse']:.3f}",
                                    f"{va['r']:.4f}", f"{tr['grad_norm']:.2f}", f"{dt:.0f}"])

        if args.patience and bad_epochs >= args.patience:
            log(f"验证 MAE 已连续 {args.patience} 轮不降，早停")
            break

    # ---- v14 终评：在 OpenMind 上评估（训练与选模型都只用 OpenBHB，未接触 OpenMind）----
    # 先报告 OpenMind 整体，再按 4 个子数据集分别报告
    import numpy as _np
    from data import read_extra_participants

    extra_rows = read_extra_participants()
    assert extra_rows, "没有读到 OpenMind 的样本"
    extra_ds = OpenBHBDataset.__new__(OpenBHBDataset)      # 只借用其取样本逻辑
    extra_ds.root = Path(args.data_root)
    extra_ds.augment = False
    extra_ds.patch = (args.patch_size,) * 3 if args.patch_size else None
    extra_ds._rng = None
    extra_ds.items = [(r["path"], r["age"], r["pid"]) for r in extra_rows]
    extra_names = _np.array([r["path"].parent.name for r in extra_rows])   # 所属子数据集
    log(f"[v14] OpenMind 评估集 {len(extra_ds)} 例，来自 {len(set(extra_names.tolist()))} 个子数据集")
    extra_loader = torch.utils.data.DataLoader(
        extra_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=(args.device == "cuda"), persistent_workers=args.workers > 0,
        prefetch_factor=(2 if args.workers > 0 else None))

    def predict_all(loader):
        """返回 (预测年龄, 真实年龄)，不做任何增强。"""
        model.eval()
        ps, gs = [], []
        with torch.no_grad():
            for b in loader:
                vol = b["vol"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                     enabled=amp_dtype is not None):
                    lp = model(vol)
                ps.append(predict_age(lp.float(), bin_centers).cpu())
                gs.append(b["age"])
        return torch.cat(ps).numpy(), torch.cat(gs).numpy()

    def metrics_of(pred, true):
        e = pred - true
        n = len(e)
        r = (float(torch.corrcoef(torch.stack([torch.tensor(pred), torch.tensor(true)]))[0, 1])
             if n > 2 else float("nan"))
        return {"n": int(n), "mae": float(abs(e).mean()),
                "rmse": float((e ** 2).mean() ** 0.5), "r": r,
                "gap_mean": float(e.mean()), "gap_std": float(e.std())}

    def fmt(m):
        return ("MAE %5.2f 岁 | RMSE %5.2f | r %.3f | gap %+.2f±%.2f | n=%d"
                % (m["mae"], m["rmse"], m["r"], m["gap_mean"], m["gap_std"], m["n"]))

    def evaluate(path, label):
        ck = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        pred, true = predict_all(extra_loader)
        overall = metrics_of(pred, true)
        groups = {}
        for g in sorted(set(extra_names.tolist())):
            m = extra_names == g
            groups[g] = metrics_of(pred[m], true[m])
        log(f"\n===== 最终评估 · {label}（权重来自 ep {ck.get('epoch', -1)}，"
            f"训练与选模型均未使用 OpenMind）=====")
        log("OpenMind 整体 | " + fmt(overall))
        for g, m in groups.items():
            log("  %-20s | %s" % (g, fmt(m)))
        return ck.get("epoch", -1), {"overall": overall, "by_dataset": groups}

    best_path = out / "best.pt" if (out / "best.pt").exists() else out / "last.pt"
    b_ep, ext = evaluate(best_path, "单轮最低 internal MAE")
    log(f"internal_test | MAE {best['mae']:5.2f} 岁（选模型依据）")

    smooth_path = out / "best_smooth.pt"
    if smooth_path.exists():
        s_ep, ext_smooth = evaluate(smooth_path, "滑动平均（窗口 %d）" % SMOOTH_WINDOW)
        s_int = best_smooth["mae"]
    else:
        s_ep, s_int, ext_smooth = -1, None, None

    (out / "summary.json").write_text(json.dumps(
        {"best_epoch": b_ep, "best_internal_mae": best["mae"],
         "external_test": ext,
         "smooth": {"window": SMOOTH_WINDOW, "best_epoch": s_ep,
                    "best_smoothed_internal_mae": s_int,
                    "external_test": ext_smooth},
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
