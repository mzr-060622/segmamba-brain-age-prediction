# 历史版本（v1–v15）

v16 是推荐版本（仓库根目录）。这里保存 v1–v15 的代码快照，便于复现报告中的演化与消融实验。

- 每个版本只保留代码与运行所需文件；内部部署记录、旧 README、结果文件、逐被试数据均未包含。
- 数据、环境安装与通用运行方式见根目录 README；各版本的数据目录约定与根目录相同。
- 所有快照均保留了第三方来源声明：编码器来自 SegMamba（Apache-2.0，根目录 `LICENSE-APACHE`）；分桶头、KL 损失和 `num2vect` 来自 UKBiobank_deep_pretrain（MIT，根目录 `THIRD_PARTY_NOTICES.md`）。
- 除特别注明外，训练设置为 150 epoch、batch 4、SGD lr 0.01、AMP、梯度裁剪 12、seed 0；v1/v3/v6/v8/v9 另有 seed 1/2/42 的重复实验。
- 通用命令（在对应版本目录下运行）：

```bash
export OPENBHB_ROOT=/path/to/OpenBHB/data
python train.py --epochs 150 --batch-size 4 --workers 8 --amp --seed 0 --out runs/vN
```

## 版本对照

| 版本 | 主要改动（相对上一版） | 数据 | 运行要点 |
|---|---|---|---|
| v1 | 初始基线：SegMamba 编码器 + SFCN 分桶头；零配置路径探测；断点续训 | OpenBHB | 默认设置；seed 0、1 |
| v2 | 年龄均衡加权损失（按 84 个年龄桶反向频率加权） | OpenBHB | 加 `--age-alpha 0.5`（默认 0 即关闭） |
| v3 | 通道宽度减半（`FEAT_SIZE=[24,48,96,192]`），移除 v2 的加权 | OpenBHB | seed 0、1 |
| v4 | 强度增强：对比度 gamma 0.85–1.18 | OpenBHB | 默认设置 |
| v5 | 混合编码器：卷积前端 + 3 级 Mamba（`models/hybrid_encoder.py`） | OpenBHB | 默认设置 |
| v6 | 在 v5 上开启对比度增强 | OpenBHB | seed 0、1、2 |
| v7 | 池化前加 64 维瓶颈（`NECK_DIM=64`），关闭对比度增强 | OpenBHB | 默认设置 |
| v8 | 三路多尺度融合（卷积前端 + stage0 + 深层，共 272 维） | OpenBHB | seed 0、1、2、42；`MULTI_SCALE=True` |
| v9 | 优化器换为 Adam，lr 1e-4（结构同 v6） | OpenBHB | seed 0、1 |
| v10 | 优化器回到 SGD；64 维瓶颈 + 分桶头 Dropout 0.2 | OpenBHB | 默认设置 |
| v11 | 软标签 σ=0.5（结构同 v6） | OpenBHB | 默认设置 |
| v12 | v6 结构 + OpenMind 全部有效样本并入训练集（5070 例）；验证/测试仍为 OpenBHB | OpenBHB + OpenMind | 需准备 OpenMind（见下） |
| v13 | v8 多尺度结构 + OpenMind 并入训练集（5070 例）；验证/测试仍为 OpenBHB | OpenBHB + OpenMind | 需准备 OpenMind（见下） |
| v14 | v13 结构；训练与选模型只用 OpenBHB，训练完在 OpenMind 上评估 | OpenBHB + OpenMind | 需准备 OpenMind（见下） |
| v15 | v1 结构；加载 v1 编码器权重并冻结，只训练分桶头 | OpenBHB | 50 epoch；加 `--freeze-encoder-from <v1 的 best.pt>` |
| v16 | 根目录版本；v13 结构 + OpenMind 分层划分（train/val/test）与合并训练 | OpenBHB + OpenMind | 见根目录 README 与 `docs/V16_DESIGN.md` |

## 说明

- v12–v14 的 OpenMind 数据位置为 `DATA_ROOT.parent.parent / "OpenMind_merged_4ds"`：若 `OPENBHB_ROOT` 是 `.../data/OpenBHB/data`，则放在 `.../data/OpenMind_merged_4ds`。目录布局同根目录 README，包含 1843 个有效样本；这些版本不使用 v16 的固定划分。
- v14 的 OpenMind 只用于最终评估，不参与训练和模型选择。
- v15 需要先按 v1 训练得到 `best.pt`，再传给 `--freeze-encoder-from`；本仓库不包含任何权重文件。
- 这些快照只用于复现历史实验，日常使用请以 v16（根目录）为准。
