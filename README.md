# ziran# 基于句对交互与标签层级约束的对话问答回避检测及跨场景迁移研究

深圳大学《自然语言处理》课程实验与期末大作业仓库（`SEED = 42` 全流程可复现）。

## 1. 项目结构

```text
.
├── pyproject.toml        # 项目依赖声明
├── uv.lock               # 依赖版本锁定文件
├── run_experiment.py     # 基础实验：QEvasion EDA、基线对比、RoBERTa 改进与 QNLI 跨场景迁移
├── run_extension.py      # 大作业扩展：粗细粒度层级标签（Fine2Coarse 与 HierMultiTask）一致性分析
└── outputs/              # 实验结果与图表输出
    ├── metrics.json                      # 主实验与跨场景迁移完整指标
    ├── ext_metrics.json                  # 层级扩展实验指标与一致性统计
    ├── predictions.csv                   # 主实验测试集 (n=308) 逐样本预测与概率
    ├── ext_predictions.csv               # 扩展实验测试集预测与 3 名标注员细粒度对照
    ├── error_cases.csv                   # 主实验误判样本明细 (n=99)
    ├── subgroup_analysis.csv             # 按回答长度与来源分组的切片性能分析
    ├── table1_data_stats.csv             # 数据集统计表
    ├── table3_overall_performance.csv    # 主实验模型总体性能汇总表
    ├── table4_best_per_class.csv         # 最佳单任务模型类别级指标表
    ├── table7_transfer_comparison.csv    # QNLI 跨场景迁移对比表
    ├── ext_table_comparison.csv          # 层级扩展模型对比表
    ├── ext_table_consistency.csv         # 粗细粒度预测一致性子集分析表
    ├── fig1_label_distribution.png       # 训练集清晰度与 9 类回避策略分布图
    ├── fig2_length_distribution.png      # 问题与回答词长分布箱线图
    ├── fig3_confusion_matrix.png         # RoBERTa_SingleTask 测试集混淆矩阵
    └── fig_ext_hierarchy_analysis.png    # 扩展实验细粒度热图与 HierMultiTask 混淆矩阵
```

## 2. 运行环境与复现方法

- **实验环境**：Windows 11 / Python 3.11.18 / PyTorch 2.6.0+cu124 / NVIDIA GeForce RTX 3060 Laptop GPU (6GB)
- **关键训练设置**：`SEED=42`、`StratifiedGroupKFold(n_splits=5)`（按采访 `title` 分组防泄漏）、`roberta-base`、`only_second` 截断（`max_length=384` / QNLI `192`）、`BATCH_SIZE=8`、`LR=2e-5`、`EPOCHS=3`、FP16 混合精度训练。

依次执行以下命令即可复现全部实验数据与图表（输出自动保存至 `outputs/`）：

```bash
# 1. 运行基础实验与 QNLI 跨场景迁移实验
uv run --no-sync run_experiment.py

# 2. 运行粗细粒度标签层级扩展实验
uv run --no-sync run_extension.py
```

## 3. 核心实验结果摘要

### 3.1 QEvasion 源任务主实验（Test, n=308）

| 模型设置 | Accuracy | Macro-F1 | Clear Reply F1 | Ambivalent F1 | Clear Non-Reply F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 多数类基线 (`DummyClassifier`) | 0.6688 | 0.2672 | 0.0000 | 0.8016 | 0.0000 |
| TF-IDF + LR (`uni_bi_balanced`, 20k) | 0.4968 | 0.4351 | 0.2646 | 0.6257 | 0.4151 |
| 预训练表示 (`all-MiniLM-L6-v2` + LR) | 0.5260 | 0.4325 | 0.4145 | 0.6369 | 0.2462 |
| **`RoBERTa_SingleTask` (主实验改进)** | **0.6786** | **0.5845** | 0.3692 | **0.7806** | **0.6038** |

### 3.2 QNLI 跨场景迁移实验（Validation as Test, n=5,463）

| 实验设置 | Accuracy | Macro-F1 | 说明 |
| :--- | :---: | :---: | :--- |
| `QNLI_LR` (`TF-IDF + LR`) | 0.5790 | 0.5687 | 目标域浅层词袋基线 |
| `QNLI_Direct_Transfer` | 0.5162 | 0.4319 | 零样本跨任务直接映射，受语用与域偏移影响退化 |
| **`QNLI_Adapted_PLM`** | **0.8633** | **0.8633** | 复用统一适配器与训练流程重新微调 3 轮 |

### 3.3 粗细粒度标签层级扩展实验（QEvasion Test, n=308）

| 模型设置 | Accuracy | Macro-F1 | Clear Reply F1 | Ambivalent F1 | Clear Non-Reply F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `RoBERTa_SingleTask` (原主实验) | **0.6786** | **0.5845** | 0.3692 | 0.7806 | **0.6038** |
| `RoBERTa_Fine2Coarse` (9->3映射) | **0.6786** | 0.4121 | 0.0000 | **0.8040** | 0.4324 |
| `RoBERTa_HierMultiTask` (双头粗粒度头) | 0.6201 | 0.5113 | **0.4183** | 0.7233 | 0.3922 |
| `RoBERTa_HierMultiTask` (双头概率融合) | 0.6688 | 0.5207 | 0.3934 | 0.7765 | 0.3922 |

- **主要发现**：引入 9 类细粒度辅助监督与 KL 层级一致性正则后，`HierMultiTask` 将 `Clear Reply` F1 提升至 **0.4183**（+0.0491）；而纯自底向上映射 `Fine2Coarse` 因 `1:5:3` 非对称树状分支下的概率聚合偏置导致 `Clear Reply` 坍塌（0.0000）。按真实类别统计，`HierMultiTask` 跨层级预测一致率呈 `Clear Non-Reply (73.91%) > Clear Reply (58.23%) > Ambivalent Reply (45.63%)`。
