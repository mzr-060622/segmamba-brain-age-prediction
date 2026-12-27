# SegMamba Brain Age Prediction（v16）

Brain age prediction from structural MRI with a SegMamba-based encoder.

用 SegMamba 的 Mamba 编码器替换 SFCN 的特征提取器，在 OpenBHB（以及可选的 OpenMind 四个公开数据集）上做脑龄回归/预测的基线实现。

- 输入：CAT12 VBM 灰质图 `(121, 145, 121)`，单通道，1.5 mm（与 SFCN 基线同一份输入）
- 输出：84 个年龄桶（5–89 岁，步长 1）的 log 概率，对桶中心取期望得到年龄
- 损失：与官方 SFCN 相同的软标签 KL 散度（σ = 1.0）
- 模型：卷积前端 + 3 级 GSC/Mamba（三向扫描 `bimamba_type="v3"`）+ 多尺度拼接 + SFCN 头
- v16 规定：OpenMind 四个子数据集按 OpenBHB 的比例分层划分为 train 1493 / val 167 / test 183，与 OpenBHB 对应划分合并训练、合并验证、合并测试（详见 [`docs/V16_DESIGN.md`](docs/V16_DESIGN.md)）

本仓库是 v16 的整理版本；旧版本号和内部实验记录不在仓库中。

---

## 1. 仓库内容

```
.
├── config.py                 # 路径、尺寸、分桶、超参（环境变量可覆盖）
├── data.py                   # 数据集/软标签/数据增强
├── losses.py                 # KL 损失（与官方 SFCN 等价）
├── model_age.py              # SegMambaAge = HybridEncoder + 多尺度融合 + 分桶头
├── models/
│   ├── hybrid_encoder.py     # 卷积前端 + Mamba 深层（v5 起）
│   ├── segmamba_encoder.py   # SegMamba 编码器副本（Apache-2.0，见第三方声明）
│   └── head.py               # SFCN 风格分桶头
├── train.py                  # 训练/验证/测试/断点续训
├── preflight.py              # 环境与数据自检
├── smoke_test.py             # 不需要数据的形状/显存自检
├── run_server.sh             # Linux 启动脚本（tmux/nohup 友好）
├── setup_mamba.sh            # 编译 SegMamba 版 mamba_ssm + causal_conv1d
├── requirements.txt          # 除 torch/mamba 之外的 Python 依赖
├── tools/
│   └── make_openmind_split.py  # 生成 v16 的 OpenMind 划分（固定种子，可复现）
├── docs/V16_DESIGN.md        # v16 数据划分与训练口径
├── LICENSE                   # MIT（原创代码）
├── LICENSE-APACHE            # Apache-2.0（SegMamba 编码器部分）
└── THIRD_PARTY_NOTICES.md    # 第三方代码与数据说明
```

---

## 2. 环境

已验证/推荐组合（与 SegMamba 论文环境一致）：

| 组件 | 版本 |
|---|---|
| Python | 3.10 |
| PyTorch | 2.0.1 + cu117 |
| CUDA Toolkit (nvcc) | 11.7（大版本必须与 torch 编译用的 CUDA 一致） |
| numpy | 1.26.4（`<2`） |
| scipy | >=1.10 |
| einops | >=0.7 |
| transformers | 4.39.3（`mamba_ssm` 依赖旧 API） |
| ninja / packaging / wheel / setuptools | requirements.txt |
| GPU | 本实验用 RTX A6000 48 GB（batch 4 约 30 GB 显存） |

安装步骤（示例，路径按自己的机器修改）：

```bash
conda create -n brainage python=3.10 -y
conda activate brainage

# PyTorch（cu117）
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117

# 其余 Python 依赖
pip install -r requirements.txt

# nvcc 11.7（例如 conda 前缀）：
conda install -y -c nvidia cuda-toolkit=11.7
export CUDA_HOME=/path/to/cuda-11.7
export PATH="$CUDA_HOME/bin:$PATH"

# SegMamba（已验证 main @ cff35970e0c542ad940b5701267f1ac888298b06）
git clone https://github.com/ge-xing/SegMamba.git
cd SegMamba
git checkout cff35970e0c542ad940b5701267f1ac888298b06
cd ..
bash setup_mamba.sh /path/to/SegMamba
```

`setup_mamba.sh` 会强制从源码编译 `causal_conv1d` 与 `mamba_ssm`，并校验 `bimamba_type="v3"`。
注意：pip 上的官方 `mamba-ssm` 不支持 `v3`，装错会在构建模型时报
`unexpected keyword argument 'bimamba_type'`。

---

## 3. 数据

**本仓库不包含任何影像数据、受试者名单或模型权重。** 使用时需要自行获取并遵守各数据集的使用协议。

### 3.1 OpenBHB（必需）

- OpenBHB：CC BY-NC-SA 3.0 + 各队列 Data Usage Agreement，需自行申请/下载（例如
  <https://ieee-dataport.org/open-access/openbhb-multi-site-brain-mri-dataset-age-prediction-and-debiasing>
  或 <https://huggingface.co/datasets/benoit-dufumier/openBHB>）。
- 本代码使用其预处理的 CAT12 VBM 灰质体素 `.npy` 文件，期望目录布局：

```
<OPENBHB_ROOT>/
├── participants.tsv                      # 含 participant_id, age, split 等列
├── train/derivatives/sub-<pid>/ses-1/sub-<pid>_preproc-cat12vbm_desc-gm_T1w.npy
└── val/derivatives/sub-<pid>/ses-1/sub-<pid>_preproc-cat12vbm_desc-gm_T1w.npy
```

- `val/` 目录同时包含 `internal_test`（362 例）与 `external_test`（395 例），二者由
  `participants.tsv` 的 `split` 列区分，不要按目录名直接当作验证集。
- 每个 `.npy` 形状为 `(121, 145, 121)`；输入在 `data.py` 中按 `vol / vol.mean()` 归一化。
- `train` 3227 例、`internal_test` 362 例、`external_test` 395 例。

用环境变量指定路径：

```bash
export OPENBHB_ROOT=/path/to/OpenBHB/data
```

### 3.2 OpenMind 四数据集（v16 合并训练使用）

v16 在 OpenBHB 之外额外使用四个公开数据集的 CAT12 灰质图：

| 子数据集 | 有效样本 | 公开来源 |
|---|---:|---|
| AOMIC-ID1000 | 927 | OpenNeuro [`ds003097`](https://openneuro.org/datasets/ds003097) |
| AgeRisk | 187 | OpenNeuro [`ds004711`](https://openneuro.org/datasets/ds004711)（OSF: <https://osf.io/sh34n/>） |
| DallasLifespan | 429 | OpenNeuro [`ds004856`](https://openneuro.org/datasets/ds004856) |
| NeurocognitiveAging | 300 | OpenNeuro [`ds003592`](https://openneuro.org/datasets/ds003592) |

- 合并后原始表 1845 行，按年龄 5–88 岁、`npy` 非空过滤后为 1843 个有效样本。
- **本仓库不包含这四个数据集的合并/预处理脚本；** 需自行从上述公开来源下载，
  按与 OpenBHB 相同的 CAT12 VBM 流程预处理（1.5 mm，`(121, 145, 121)`），
  并整理成下面的布局：

```
<OPENMIND_ROOT>/
├── participants.tsv     # 列：participant_id, age, npy, dataset
└── npy/
    └── <npy 相对路径>   # 例如 AOMIC-ID1000/sub-0716_preproc-cat12vbm_desc-gm_T1w.npy
```

- 用环境变量指定：`export OPENMIND_ROOT=/path/to/OpenMind_merged_4ds`
- 生成 v16 的固定划分（输出到仓库根目录的 `openmind_split.json`，已 `.gitignore`）：

```bash
python tools/make_openmind_split.py "$OPENMIND_ROOT/participants.tsv"
```

脚本以 `npy` 相对路径为唯一样本键，按四个子数据集分层，固定种子 `20261226`，
输出 `train 1493 / val 167 / test 183`。输出文件只含 `npy` 相对路径，不含受试者 ID 或年龄。

- 如果暂时拿不到 OpenMind 数据，可只用 OpenBHB 训练（见下一节 `--no-extra`）。

---

## 4. 运行

```bash
# 0) 不需要数据的环境/形状自检（需要先编译好 mamba_ssm）
python smoke_test.py

# 1) 环境 + 数据自检
python preflight.py --skip-data
python preflight.py --data-root "$OPENBHB_ROOT"

# 2) 小样本试跑（完整需 OpenMind 数据与 openmind_split.json；没有就加 --no-extra）
python train.py --limit 40 --epochs 2 --batch-size 1 --workers 0

# 3) v16 正式训练（合并 OpenBHB + OpenMind；150 轮、batch 4、AMP、seed 0）
python train.py --epochs 150 --batch-size 4 --workers 8 --amp --seed 0 \
  --out runs/segmamba_v16_s0

# 4) 仅 OpenBHB（不需要 OpenMind，也不需要 openmind_split.json）
python train.py --no-extra --epochs 150 --batch-size 4 --workers 8 --amp --seed 0 \
  --out runs/segmamba_v16_openbhb

# 5) 断点续训
python train.py --resume auto --batch-size 4 --workers 8
```

Linux 服务器也可以直接用 `run_server.sh`（`train / test / smoke / data / resume` 模式）：

```bash
bash run_server.sh smoke
BATCH=4 WORKERS=8 bash run_server.sh
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data-root` | `$OPENBHB_ROOT` 或自动探测 | OpenBHB `data` 目录 |
| `--extra/--no-extra` | 开启 | 是否合并 OpenMind 四数据集 |
| `--epochs` | 150 | 训练轮数 |
| `--batch-size` | 4 | 48 GB 卡建议 4；24 GB 卡建议 2 或加 `--patch-size 96` |
| `--amp/--no-amp` | 关闭 | v16 实验使用 `--amp`；若出现 dtype 错误改 `--no-amp` |
| `--seed` | 0 | 随机种子 |
| `--patch-size` | 0（用完整体积） | 中心裁剪边长；非 0 时与标准口径不同 |
| `--optimizer` | `sgd` | `sgd` 为论文口径 |
| `--lr` | 0.01 | |
| `--weight-decay` | 1e-3 | |
| `--clip` | 12 | 梯度范数裁剪阈值，0 关闭 |
| `--resume` | 空 | `auto` 或 checkpoint 路径 |
| `--loss-official` | 关闭 | 若本地有 UKBiobank_deep_pretrain 仓库，可切回官方实现 |

环境变量：`OPENBHB_ROOT`、`OPENMIND_ROOT`、`SEGMAMBA_OUT`、`SFCN_REPO`（可选）、`SEGMAMBA_REPO`（仅记录）。
未指定时 `config.py` 会从当前目录及上级目录自动探测（`data/OpenBHB/data`、`ckpt/` 等）。

产物：`<out>/best.pt`、`best_smooth.pt`、`last.pt`、`metrics.csv`、`summary.json`、`train.log`。
`summary.json` 记录最终合并验证/测试结果、各折人数、`num_slices_list`、超参等。

---

## 5. 复现说明与已知限制

- **口径**：输入、软标签（84 桶、σ=1.0）、KL 损失、数据划分、增强方式、评估指标与 SFCN 基线一致；
  主要变量是特征提取器（SFCN → 混合 Mamba 编码器）。v16 的验证/测试集是 OpenBHB 与 OpenMind 对应划分的合并，
  与只用 OpenBHB `external_test` 的早期结果不能直接混比。
- **训练配置**：SGD lr 0.01、momentum 0.9、weight decay 1e-3、step 调度（每 30 轮 ×0.3）、150 轮、
  batch 4、AMP、seed 0、梯度裁剪 12。
- **硬件**：batch 4 @ `(121,145,121)` 约需 30 GB 显存；A6000 48 GB 单个 epoch 约 25–40 分钟，
  150 轮约 60–100 小时。显存不足时降 batch 或裁剪（`--patch-size 96`）会改变训练口径。
- **数值可复现性**：固定 seed 可复现数据顺序与初始化，但 `cudnn.benchmark=True`、GPU 型号/驱动/CUDA 版本、
  以及 AMP 会导致不同机器上的结果存在小差异；不要期待逐位一致。多 seed 实验建议报告多次运行的均值/方差
  （v8/v14 曾使用 seed 0/1/2/42）。
- **不提供权重**：仓库不含 `best.pt`/`last.pt`；要复现指标需从头训练。
- **OpenMind 数据准备**：合并与预处理脚本不在本仓库，需按 §3.2 自行准备；
  只用 OpenBHB 可用 `--no-extra` 完整跑通训练流程。
- **SFCN 对照代码**：SFCN 基线实现不在本仓库；本仓库可独立复现 SegMamba-Encoder 基线。
- **无法联网/无公开数据时**：`smoke_test.py` 与 `preflight.py --skip-data` 可验证代码与编译环境。

---

## 6. 许可与致谢

- 本仓库原创代码：MIT，见 [`LICENSE`](LICENSE)。
- `models/segmamba_encoder.py` 源自 [SegMamba](https://github.com/ge-xing/SegMamba)（其源文件为 MONAI Consortium
  Apache-2.0），修改说明与原版权头见该文件；全文见 [`LICENSE-APACHE`](LICENSE-APACHE)。
- `models/head.py`、`losses.py`、`data.py` 的部分实现源自
  [UKBiobank_deep_pretrain](https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain)（MIT，Copyright (c) 2020 Han Peng）。
- 详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- 数据许可不因代码许可而改变：OpenBHB（CC BY-NC-SA 3.0 + DUA）与 OpenMind 四子集请遵循各自条款，
  本仓库代码许可不授予数据使用权。

## 7. 引用

- Z. Xing, T. Ye, Y. Yang, G. Ma, J. Yang, Y. Zhao, *SegMamba: Long-range Sequential Modeling Mamba For 3D Medical
  Image Segmentation*, MICCAI 2024. <https://arxiv.org/abs/2401.13560>
- P. Peng et al., *Simple Fully Convolutional Network (SFCN) for brain age prediction*,
  Medical Image Analysis 2021（对应的 `UKBiobank_deep_pretrain` 仓库）。
- OpenBHB authors, *OpenBHB: a Multi-Site Brain MRI Dataset for Age Prediction and Debiasing*.
- T. Wald et al., *An OpenMind for 3D Medical Vision Self-supervised Learning*, ICCV 2025；
  OpenMind 数据集：<https://huggingface.co/datasets/MIC-DKFZ/OpenMind>（CC-BY-4.0）。
