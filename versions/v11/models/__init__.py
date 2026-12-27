# -*- coding: utf-8 -*-
"""segmamba_brainage_baseline.models

刻意**不在包初始化时导入子模块**：`segmamba_encoder` 会 `import mamba_ssm`，
若在此处做 eager import，则任何 `from models.head import ...` 都会因为缺少
编译好的 mamba 而失败（连只想知道分桶头参数量的自检都跑不了）。

请显式导入：

    from models.head import SFCNHead, predict_age, n_params
    from models.segmamba_encoder import MambaEncoder, infer_stage_depths, check_slices
"""
