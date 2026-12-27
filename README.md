# SegMamba Brain Age Prediction（v16）

用 SegMamba 编码器从结构 MRI 预测脑龄的基线实现。

- 输入：CAT12 VBM 灰质图，`(121, 145, 121)`，单通道
- 输出：84 个年龄桶（5–89 岁）的 log 概率，取期望得到年龄
- 损失：软标签 KL 散度（σ = 1.0，与 SFCN 基线一致）
- 模型：卷积前端 + Mamba 编码器（SegMamba 三向扫描）+ 多尺度融合 + 分桶头

本仓库只有代码，不含影像数据、受试者信息、逐被试预测或模型权重。

## 数据

需自行获取并遵守各数据集的使用协议。

**OpenBHB**（CC BY-NC-SA 3.0 + DUA）：train 3227 / internal_test 362 / external_test 395。

```
<OPENBHB_ROOT>/
├── participants.tsv                  # participant_id, age, split
├── train/derivatives/sub-<pid>/ses-1/sub-<pid>_preproc-cat12vbm_desc-gm_T1w.npy
└── val/derivatives/sub-<pid>/ses-1/sub-<pid>_preproc-cat12vbm_desc-gm_T1w.npy
```

`val/` 同时包含 internal_test 和 external_test，按 `participants.tsv` 的 `split` 列区分。

**OpenMind 四个子数据集**（v16 合并训练，共 1843 例）：

| 子数据集 | 有效样本 | 来源 |
|---|---:|---|
| AOMIC-ID1000 | 927 | OpenNeuro ds003097 |
| AgeRisk | 187 | OpenNeuro ds004711 |
| DallasLifespan | 429 | OpenNeuro ds004856 |
| NeurocognitiveAging | 300 | OpenNeuro ds003592 |

```
<OPENMIND_ROOT>/
├── participants.tsv     # participant_id, age, npy, dataset
└── npy/<npy 相对路径>
```

生成 v16 固定划分（种子 20261226）：

```bash
python tools/make_openmind_split.py "$OPENMIND_ROOT/participants.tsv"
```

合并与预处理脚本不在本仓库；没有 OpenMind 数据时加 `--no-extra` 只跑 OpenBHB。

## 环境

Python 3.10、torch 2.0.1+cu117、nvcc 11.7、numpy<2、transformers==4.39.3。
SegMamba 使用 commit `cff35970e0c542ad940b5701267f1ac888298b06`（其 `mamba_ssm` 支持 `bimamba_type="v3"`）。
batch 4 约需 30 GB 显存（实测 A6000 48 GB）。

```bash
conda create -n brainage python=3.10 -y
conda activate brainage
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
# 安装 CUDA 11.7（nvcc）后编译：
git clone https://github.com/ge-xing/SegMamba.git
git -C SegMamba checkout cff35970e0c542ad940b5701267f1ac888298b06
bash setup_mamba.sh /path/to/SegMamba
```

## 运行

```bash
export OPENBHB_ROOT=/path/to/OpenBHB/data
export OPENMIND_ROOT=/path/to/OpenMind_merged_4ds   # v16 合并训练需要

python smoke_test.py
python preflight.py --skip-data

# v16（OpenBHB + OpenMind）
python train.py --epochs 150 --batch-size 4 --workers 8 --amp --seed 0 --out runs/v16

# 仅 OpenBHB
python train.py --no-extra --epochs 150 --batch-size 4 --workers 8 --amp --seed 0 --out runs/v16_openbhb
```

输出：`best.pt`、`best_smooth.pt`、`last.pt`、`metrics.csv`、`summary.json`、`train.log`。

- 显存不足：`--batch-size 2` 或 `--patch-size 96`
- A6000 上 150 轮约 60–100 小时；固定 seed 也不保证跨 GPU/驱动逐位一致
- v16 的验证/测试集为 OpenBHB 与 OpenMind 对应划分的合并，见 `docs/V16_DESIGN.md`

## 历史版本

v1–v15 的代码快照位于 `versions/`（每版只保留代码，已清理内网路径与部署记录）。
各版本的主要改动、数据口径与运行差异见 [`versions/README.md`](versions/README.md)。v16 为推荐版本，复现请以根目录为准。

## 许可

- 原创代码：MIT（`LICENSE`）
- `models/segmamba_encoder.py`：Apache-2.0（`LICENSE-APACHE`，源自 SegMamba，见文件头版权声明）
- `models/head.py`、`losses.py`、`data.py` 中的部分实现：MIT，源自 UKBiobank_deep_pretrain
- 详细来源见 `THIRD_PARTY_NOTICES.md`；数据许可不随代码许可改变

## 致谢 / 代码来源

- [SegMamba](https://github.com/ge-xing/SegMamba) — Zhaohu Xing 等，Apache-2.0（源文件版权头为 MONAI Consortium）；`models/segmamba_encoder.py` 修改自其编码器。
- [UKBiobank_deep_pretrain](https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain) — Han Peng，MIT；`models/head.py`、`losses.py`、`data.py` 中的部分实现来源于此。
- 依赖但不随仓库分发：PyTorch、mamba_ssm / causal_conv1d（需从 SegMamba 仓库编译）、numpy、scipy、einops、transformers。

完整版权与许可文本见 `THIRD_PARTY_NOTICES.md`、`LICENSE`、`LICENSE-APACHE`。
