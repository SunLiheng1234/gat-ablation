# GAT 论文复现与消融（手动实现，不依赖 PyG）

复现 *Graph Attention Networks* (Veličković et al., ICLR 2018) 的注意力公式、邻域 softmax 与多头聚合，并在平台教学合成图数据上完成 kNN 基线、无图 MLP、去注意力 GCN（均值/对称归一）与多头 GAT（H=1/2/4/8）的消融。

完整报告见 [`REPORT.md`](REPORT.md)（同内容 docx：`GAT研究实践报告.docx`），汇报幻灯片：`GAT论文汇报.pptx`。

## 快速开始

```bash
pip install -r requirements.txt
python -m pytest -q test_manual_gat.py           # 32 tests，含 PyG GATConv 数值对照
python pilot.py > logs/pilot.log 2>&1            # 超参数预实验（仅训练集）
python run_ablation.py > logs/ablation.log 2>&1  # 消融 + submission.csv
python analyze_attention.py > logs/attention.log 2>&1
python make_figures.py                           # figures/*.png
(cd data && PYTHONIOENCODING=utf-8 python baseline.py)  # 平台基线
```

## 目录

| 路径 | 内容 |
|---|---|
| `manual_gat.py` | `ManualGATConv`、`segment_softmax`、`scatter_add`、`UniformGCNConv`、稠密参考实现 |
| `test_manual_gat.py` | 32 个单元测试 |
| `models.py` / `data_utils.py` / `train.py` | 模型、数据与 CV 训练工具 |
| `pilot.py` / `run_ablation.py` / `analyze_attention.py` / `make_figures.py` | 预实验、消融、注意力分析、作图 |
| `data/` | 平台数据（nodes/edges/train/test/sample_submission）与基线脚本 |
| `results/` | `ablation.json`、`summary.csv`、`comparisons.json`、`curves.json`、`pilot.json`、`attention_analysis.json`、各模型测试提交 |
| `figures/` | 报告图表 |
| `logs/` | 环境、硬件、pip freeze、数据校验和、commit、测试与各脚本日志 |
| `submission.csv` | 主提交（GAT H=4，5 seed 平均概率） |

## 主要结果（156 训练节点，5 折 × 5 次重复 CV，OOF Macro-F1）

| 模型 | OOF Macro-F1 |
|---|---|
| kNN 基线 (k=5) | 0.7426 ± 0.0347 |
| MLP（无图） | 0.8132 ± 0.0105 |
| GCN 均值（去注意力） | 0.9634 ± 0.0052 |
| GCN 对称归一（去注意力） | 0.9746 ± 0.0089 |
| GAT H=1 / H=2 / H=4 / H=8 | 0.9618 / 0.9706 / **0.9745** / 0.9721（± 0.0045/0.0054/0.0077/0.0057） |

结论（仅限本数据）：图结构贡献最大（+0.15）；相对均匀均值 GCN，GAT H=4 高约 1.1pp；但相对对称归一 GCN 无可靠优势；H≥2 稳定优于 H=1，H=2→4→8 无进一步收益。测试集标签隐藏，报告不含测试分数。

## 数据声明

平台原创教学合成数据（`data/README.md`）；240 节点、4 维特征、888 条无向边（`connects`，补反向边后 1776 条有向边）、156 训练 / 84 测试、3 类。仅使用公开特征与图结构做传导式学习，未使用任何隐藏标签。
