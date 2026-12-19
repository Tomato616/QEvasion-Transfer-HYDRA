# 对话问答回避检测与跨场景迁移分析 — 实验代码

## 运行环境

- Python 3.9.13
- datasets / pandas / scikit-learn / matplotlib / seaborn
- torch 2.5.1 (CPU) / transformers / sentence-transformers

安装命令：
```
pip install pandas scikit-learn matplotlib seaborn pyarrow
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install transformers sentence-transformers datasets
```

国内网络需设置镜像：
```
set HF_ENDPOINT=https://hf-mirror.com
```

## 数据

QEvasion 数据已下载在 `data/train.parquet` 和 `data/test.parquet`（来自 hf-mirror）。
QNLI 数据在 `data/qnli_train.parquet` 和 `data/qnli_valid.parquet`。

## 运行顺序

1. `python step1_eda.py` — 数据划分统计 + 两张 EDA 图 → `results/eda_stats.json`, `figures/fig1_*.png`, `fig2_*.png`
2. `python step2_baseline.py` — 多数类基线 + TF-IDF+LR 两组 → `results/baseline_results.json`, `predictions_baseline.csv`
3. `python step2_transformer.py` — Sentence-Transformer 编码 + LR → `results/transformer_results.json`, `emb_*.npy`（CPU 约 12 分钟）
4. `python step2_improve.py` — 改进版（ST+长度特征+类别权重）→ `results/improve_results.json`
5. `python step3_errors.py` — 混淆矩阵图 + 5 条误判样本 → `results/error_analysis.json`, `figures/fig3_*.png`
6. `python step4_transfer.py` — QNLI 跨场景迁移三组实验 → `results/transfer_results.json`

固定随机种子 42。所有指标与预测文件均保存在 `results/`。

## 主要结果

| 模型 | Accuracy | Macro-F1 |
|---|---|---|
| 多数类基线 | 0.6688 | 0.2672 |
| TF-IDF+LR (uni+bi) | 0.6494 | 0.4073 |
| Sentence-Transformer + LR | 0.5942 | **0.4875** |
| ST + 长度特征 + 权重（改进） | 0.5000 | 0.4379 |

迁移（QNLI）：直接复用 0.3762 → 联合适配 0.5035 → 迁移集基线 0.5955（Macro-F1）。

## 目录说明

- `step1_eda.py` ~ `step4_transfer.py`：完整实验脚本，按上述顺序运行即可复现
- `data/`：QEvasion 与 QNLI 原始数据（parquet），来自 hf-mirror
- `results/`：全部真实运行指标、预测文件、编码向量与训练日志
- `figures/`：三张由代码生成的图（类别分布、长度分布、混淆矩阵）

固定随机种子 42，所有指标均可由脚本重新生成。

已填写的实验报告另存于课程作业目录，文件名：`实验报告：对话问答回避检测与跨场景迁移分析_完整版.docx`。
