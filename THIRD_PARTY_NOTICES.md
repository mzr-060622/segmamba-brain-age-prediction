# Third-Party Notices

本仓库的原创代码以 MIT License 发布（见 `LICENSE`）。以下文件包含来自第三方项目的代码或由第三方代码改写而来，按原项目许可保留声明：

| 文件 | 来源 | 许可 | 版权 |
|---|---|---|---|
| `models/segmamba_encoder.py` | [ge-xing/SegMamba](https://github.com/ge-xing/SegMamba)（`model_segmamba/segmamba.py`） | Apache License 2.0 | Copyright (c) MONAI Consortium |
| `models/head.py`、`losses.py`、`data.py` 中的 `num2vect` 回退实现 | [ha-ha-ha-han/UKBiobank_deep_pretrain](https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain)（`dp_model/`） | MIT License | Copyright (c) 2020 Han Peng |

## 1. SegMamba（Apache License 2.0）

- 上游仓库：<https://github.com/ge-xing/SegMamba>
- 参考版本：`cff35970e0c542ad940b5701267f1ac888298b06`（写作时为 `main` HEAD；其 `mamba/mamba_ssm` 支持 `bimamba_type="v3"` 与 `nslices`）
- 涉及文件：`models/segmamba_encoder.py`（`MambaLayer`、`MlpChannel`、`GSC`、`MambaEncoder` 以及尺寸推导/校验辅助函数）
- 原文件版权头（`Copyright (c) MONAI Consortium`，Apache-2.0）已保留在 `models/segmamba_encoder.py` 顶部；完整许可文本见 `LICENSE-APACHE`。
- 修改说明：
  1. `MambaEncoder` 的 `num_slices_list` 由输入体积尺寸按真实卷积公式推导（原为写死的 `[64, 32, 16, 8]`），并增加合法性校验；
  2. 只为 `out_indices` 用到的尺度构造输出层的 `InstanceNorm3d + MlpChannel`；
  3. 增加了按 stage 数推导、`check_slices()` 等辅助函数；`mamba_ssm` 改为惰性导入。

本仓库不包含 SegMamba 仓库中的 `mamba/` 与 `causal-conv1d/` 源码，使用前需按 README 自行 clone 并编译。

## 2. UKBiobank_deep_pretrain（MIT License）

- 上游仓库：<https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain>
- 涉及内容：
  - `models/head.py`：SFCN 分类头结构（全局池化 → Dropout → 1×1×1 Conv）与按桶中心求期望的年龄解码；
  - `losses.py`：与 `my_KLDivLoss` 数学等价的 KL 散度实现；
  - `data.py`：`num2vect` 软标签的本地等价实现。

原始 MIT 许可文本：

```
MIT License

Copyright (c) 2020 Han Peng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 3. 依赖项与数据

- Python 依赖（PyTorch、numpy、scipy、einops、transformers 等）不随仓库分发，遵循各自许可。
- `mamba_ssm` / `causal_conv1d` 需从 SegMamba 仓库自行编译，不随本仓库分发。
- **数据不随仓库分发**：OpenBHB 为 CC BY-NC-SA 3.0 并附带各队列 Data Usage Agreement；OpenMind 四子集（AOMIC-ID1000、AgeRisk、DallasLifespan、NeurocognitiveAging）遵循各自来源（OpenNeuro / OSF 等）的许可与使用条款。使用时请自行申请并遵守原条款；本仓库不包含受试者影像、受试者 ID 名单或逐被试预测结果。
