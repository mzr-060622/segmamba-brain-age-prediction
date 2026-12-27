# v16：OpenMind 按 OpenBHB 比例分层划分，与 OpenBHB 合并训练、合并验证、合并测试

基础代码：v13（v8 结构：5.27 M，多尺度拼接，OpenMind 数据接口）。
只改 `data.py`、`train.py`，新增 `openmind_split.json`；其余文件与 v13 相同。

## OpenMind 划分

OpenMind 原表 1845 行，按 v13 的过滤规则（年龄 5–88 岁、npy 非空）得到 **1843 个有效样本**。

参照 OpenBHB 的 train / internal_test / external_test = 3227 / 362 / 395（约 81.0% / 9.1% / 9.9%），
把 OpenMind 1843 人按相同比例分层划分为：

- **train：1493 人**（加入训练）
- **val：167 人**（用于选择模型 / 早停 / 滑动平均）
- **test：183 人**（最终留出测试）

划分按 4 个 OpenMind 子数据集分层，固定随机种子 20261226；子集内按年龄排序后分配打乱后的折标签，
按 npy 相对路径作为唯一样本键。清单在 `openmind_split.json`。

| 子数据集 | 总数 | train | val | test |
|---|---:|---:|---:|---:|
| AOMIC-ID1000 | 927 | 751 | 84 | 92 |
| AgeRisk | 187 | 151 | 17 | 19 |
| DallasLifespan | 429 | 348 | 39 | 42 |
| NeurocognitiveAging | 300 | 243 | 27 | 30 |
| **合计** | **1843** | **1493** | **167** | **183** |

## 训练 / 验证 / 测试口径（两个数据集的对应划分合在一起）

- **训练集**：OpenBHB train 3227 人 + OpenMind train 1493 人 = **4720 人**。
- **验证集（选模型、早停、滑动平均）**：OpenBHB internal_test 362 人 + OpenMind val 167 人 = **529 人**。
- **测试集（最终留出）**：OpenBHB external_test 395 人 + OpenMind test 183 人 = **578 人**。
- 合并的验证、测试集会另外按组成部分报告 OpenBHB-only 参考结果；选模型只用合并后的验证集。
- 其余训练超参与 v13 / v8 相同：SGD lr 0.01，batch 4，AMP，150 轮，step 学习率，seed 0。

说明：此前曾按“验证=仅 OpenMind val、测试=仅 OpenMind test”启动过一轮 v16（已完成 27 轮），
该轮口径与此处不一致，已停止并归档，不作为 v16 结果；v16 从 ep 0 使用合并后的验证/测试从头训练。
合并的验证集/测试集与 v13 的 OpenBHB external_test 口径不同，v16 结果应单独列示，不能直接与整体结果表混在一起比较。
