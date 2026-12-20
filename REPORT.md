# GAT 论文汇报与消融：手工实现、最小复现与去注意力/头数消融报告

> 论文：Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, Yoshua Bengio.
> *Graph Attention Networks*. ICLR 2018. arXiv:1710.10903。

## 1. 任务与交付物

本交付围绕 GAT 论文完成三件事：

1. **论文汇报**：注意力公式、邻域 softmax、多头聚合，以及公式与代码/PyG `GATConv` 的逐行对应（第 3 节）。
2. **最小复现**：不依赖 PyG 的纯 PyTorch 手工 `ManualGATConv`，与稠密参考实现和 PyG `GATConv` 逐元素数值对照；在平台数据的训练集上跑通 `baseline.py` / `baseline.ipynb` 基线与 GAT 训练，产出 `submission.csv`。
3. **消融实验**：去注意力（均匀权重 GCN，mean / sym 两种归一化）、头数 H∈{1,2,4,8}、无图 MLP、kNN 基线，采用同一套训练配置与重复分层 5 折 CV（5 次重复）给出 OOF Macro-F1 均值 ± 标准差、配对比较和学习曲线，并做了注意力权重分析。所有数字均来自本仓库实际运行日志。

| 交付文件 | 说明 |
|---|---|
| `manual_gat.py` | 手工 GAT：`ManualGATConv`、`segment_softmax`、`scatter_add`、`add_self_loops_fn`、去注意力 `UniformGCNConv`、稠密参考实现 |
| `test_manual_gat.py` | 32 个单元测试（公式手算、邻域 softmax、多头、边界、与 PyG `GATConv` 数值一致） |
| `models.py` / `data_utils.py` / `train.py` | GATNet / GCNNet / MLPNet、图数据与仅训练折预处理、训练与 CV 工具 |
| `pilot.py` | 超参数预实验（只用训练集，结果见 `results/pilot.json`、`logs/pilot.log`） |
| `run_ablation.py` | 全部消融实验与测试提交生成（`results/`、`logs/ablation.log`、`submission.csv`） |
| `analyze_attention.py` | 训练后注意力权重分析（`results/attention_analysis.json`） |
| `make_figures.py` / `figures/` | 报告与汇报用 5 张图 |
| `data/` | 平台公开数据副本与 `baseline.py` / `baseline.ipynb` / `README.md` |
| `logs/` | 环境、硬件、依赖、commit、测试、预实验、消融、注意力分析日志 |
| `REPORT.md` / `GAT研究实践报告.docx` / `GAT论文汇报.pptx` | 本报告、docx 版本与论文汇报幻灯片 |

---

## 2. 数据来源、许可、划分与版本

- **来源与许可**：平台原创教学合成数据（`data/README.md` 原文：“平台独立生成的小规模教学合成数据；用于练习数据流程、建模与评价，分数不代表真实公开基准表现”；“来源：平台原创教学合成数据”）。本任务页面显示“暂无可下载文件”，因此使用本地已有的平台题目数据（`Downloads/实验10/` 中的 `nodes.csv`、`edges.csv`、`train.csv`、`test.csv`、`sample_submission.csv`、`baseline.py`、`baseline.ipynb`、`README.md`），原样复制到 `data/`，未改动内容。未下载或使用其他外部数据；未使用、推断任何隐藏标签或私有材料。
- **版本**：数据文件随仓库提交；SHA-256 见 `logs/data-sha256.txt`。
- **结构统计**（`run_ablation.py` 自动输出，见 `logs/ablation.log` 首行）：

| 项目 | 数值 |
|---|---|
| 节点数 | 240（`node_type` 全为 `node`，无缺失值） |
| 节点特征 | `f1,f2,f3,f4` 共 4 维连续特征 |
| 原始边 | 888 条，`relation` 全为 `connects`，无自环、无重复、**无反向重复** |
| 无向图处理 | `connects` 视为无向关系，对每条边补反向边 → 1776 条有向边（训练/推理时再由 GAT 层加 240 条自环，共 2016 条边实例） |
| 度分布（有向边） | min 1 / 中位数 7 / 均值 7.4 / max 15；无孤立点 |
| 训练集 `train.csv` | 156 个带标签节点，类别计数 {0: 53, 1: 53, 2: 50} |
| 测试集 `test.csv` | 84 个无标签节点；`train ∪ test = nodes`，无重叠 |
| 同配性 | 两端都在训练集的 776 条有向边中，同类边占 **81.96%** |
| 评价指标 | Macro-F1（沿用平台多分类任务及已有代码口径；测试集真实标签只在服务器） |

---

## 3. GAT 论文汇报：公式、邻域 softmax、多头聚合与实现对应

### 3.1 动机

GCN 的消息权重由对称归一化系数 1/√(d_i d_j) 预先固定；GAT 用可学习的注意力系数 α_ij 动态加权邻居，不依赖全局图结构/谱分解，可处理 inductive 与 transductive 场景。

### 3.2 单头图注意力层

记节点 i 的特征为 h_i∈R^F，共享线性变换 W∈R^{F×F'}，边 j→i（j 为 source/邻居，i 为 target/中心节点），注意力向量 a∈R^{2F'}：

    e_ij = LeakyReLU( aᵀ [ W h_i ‖ W h_j ] )                       (1)
    α_ij = exp(e_ij) / Σ_{k∈N(i)∪{i}} exp(e_ik)                     (2)  邻域 softmax
    h_i' = σ( Σ_{j∈N(i)∪{i}} α_ij W h_j )                          (3)

- 式 (1) 的拼接内积可拆成两个独立向量（PyG 的参数化）：
  `att_dst` 作用在 target i 的 Wh_i 上，`att_src` 作用在 source j 的 Wh_j 上：
  `e_ij = LeakyReLU(att_dst·(Wh_i) + att_src·(Wh_j))`，与原论文 `a=[a_dst‖a_src]` 完全等价。
- 式 (2) 是**按 target 节点分组的 softmax**：每个节点 i 的入边权重之和为 1；`N(i)∪{i}` 来自“先去重原有自环、再为每个节点补一条自环”。
- 式 (3) 中本实现把激活 σ 放在模型外层（隐层 ELU，输出层线性），层内只做“聚合 + bias”，与 PyG `GATConv` 一致。
- 复杂度：O(|V|·F·F' + |E|·F')，完全可在边上并行。

### 3.3 邻域 softmax 的数值稳定实现

直接计算 exp(e_ij) 在大 logit 时会上溢。实现中对每个 target、每个 head 先取最大 logit 再减：

    m_i^k = max_{j: j→i} e_ij^k
    α_ij^k = exp(e_ij^k − m_i^k) / Σ_{k': k'→i} exp(e_ik'^k − m_i^k)

对应 `manual_gat.py:64-96`：`scatter_reduce(reduce="amax")` 求 m_i^k，`exp(scores − safe_max[index])`，`index_add_` 求分母；没有任何入边的 target 行（仅当 `add_self_loops=False` 且节点孤立时出现）输出 0 而不是 NaN。大 logit 测试 `test_numerical_stability_large_logits` 用 float64、注意力权重放大 1e4 验证无 inf/NaN 且与稠密参考一致。

### 3.4 多头聚合

K 组独立参数 (W^k, a_src^k, a_dst^k)，每个头各自做式 (1)–(3)：

    hidden：  h_i' = ‖_{k=1..K}  Σ_{j} α_ij^k W^k h_j          （concat，输出维度 K·C）
    output：  h_i' = (1/K) Σ_{k=1..K} Σ_j α_ij^k W^k h_j       （mean，输出维度 C）

本实现的张量约定：`weight: [F_in, K·C]`，reshape 为 `[N, K, C]`；`att_src/att_dst: [1, K, C]`；`alpha: [E, K]`；`out: [N, K, C]`，最后 `concat=True` 时 reshape 成 `[N, K·C]`，`concat=False` 时对 head 维取均值。输出层 bias 在合并之后加一次（与 PyG 一致）。

### 3.5 公式 → 代码 → PyG 对应关系

下表行号对应 `manual_gat.py`（commit 见 `logs/commit.txt`）：

| 公式 / 语义 | 代码位置 | 说明 |
|---|---|---|
| 去掉已有自环，再补 I | `manual_gat.py:43-61` `remove_self_loops` / `add_self_loops_fn` | 与 PyG `GATConv(add_self_loops=True)` 一致：先删输入自环，再每个节点补 1 条，自环总数恒为 N |
| W h_i（多头） | `manual_gat.py:181` `xw = (x @ self.weight).view(n, H, C)` | `weight` 形状 `[F_in, H*C]`，对应 PyG `self.lin`（PyG Linear 权重转置存储） |
| a_srcᵀ(Wh_j)、a_dstᵀ(Wh_i) | `manual_gat.py:184-186` | `alpha_src[src] + alpha_dst[dst]`，参数命名与 PyG `att_src`/`att_dst` 相同 |
| LeakyReLU(e_ij) | `manual_gat.py:187` | 负斜率 0.2（可按层配置） |
| 邻域 softmax | `manual_gat.py:190` → `segment_softmax`（`manual_gat.py:64-96`） | 按 `dst`（target）分组；PyG `softmax(alpha, index)` 的 index 也是 `edge_index[1]` |
| 注意力 dropout | `manual_gat.py:191` | 在 softmax **之后**丢弃，对应 PyG `GATConv.edge_update` 中 `softmax → dropout` 的顺序 |
| m_{j→i}=α_ij·Wh_j | `manual_gat.py:194` `msg = xw[src] * alpha.unsqueeze(-1)` | PyG `message`: `alpha.unsqueeze(-1) * x_j` |
| Σ_{j→i} m_{j→i} | `manual_gat.py:195` → `scatter_add`（`manual_gat.py:99-110`） | `index_add_` 按 target 求和，等价于 PyG `aggr="add"` |
| 多头 concat / mean | `manual_gat.py:198-201` | `concat=True` reshape；`concat=False` 对 head 维 mean |
| + bias | `manual_gat.py:202-203` | bias 形状 `[H*C]` 或 `[C]` |
| 去注意力均匀权重 | `manual_gat.py:213-267` `UniformGCNConv` | GAT 取 `att_src=att_dst=0` 时 softmax 退化为均匀 1/deg（`test_uniform_equals_fixed_attention_gat` 验证数值相等） |
| 稠密参考实现 | `manual_gat.py:270-323` `dense_gat_reference` | 显式构造 `[N_target, N_source, H]` 注意力矩阵并 masked softmax；重复边通过 +log(重数) 等价处理 |

**与 PyG `GATConv` 2.8.1 对照的实测验证**（`test_manual_gat.py` 中 `@pytest.mark.skipif(HAS_PYG)` 用例；本环境已安装 torch-geometric 2.8.1）：

- `test_against_pyg_gatconv` 参数化 5 组：`(heads, concat, add_self_loops, slope)` = (1,T,T,0.2)、(2,T,T,0.2)、(4,T,T,0.01)、(3,F,T,0.2)、(2,T,F,0.2)。复制 `lin.weight`（转置）、`att_src`、`att_dst`、`bias` 后，输出、`edge_index`、注意力权重逐元素一致（rtol 1e-5，atol 1e-6）。
- `test_against_pyg_existing_self_loop_and_duplicates`：输入含已有自环 2→2 与重复边 0→1 时输出仍与 PyG 一致。

### 3.6 理论观察：原版 GAT 的“静态”邻域排序（汇报讨论点）

式 (1) 中 `att_dst·(W h_i)` 对同一 target i 的所有入边是同一个常数，在式 (2) 的 softmax 中抵消。因此**同一层内邻居的注意力排序只取决于 source 的 key 分数 `att_src·(W h_j)`，与 target 查询无关**。这是 Brody et al. (ICLR 2022, *How Attentive are Graph Attention Networks?*) 提出 GATv2 动态注意力的出发点。本实现严格复现原版 GAT / PyG `GATConv` 语义，第 5.7 节的注意力分析中看到了与之相符的现象（top-1 注意力邻居的同配率低于随机邻居），但受数据规模限制，这一点只作为描述性观察与汇报讨论，不作为因果结论。

---

## 4. 实验协议与消融设计

### 4.1 验证方案与防泄漏

- **验证集**：只在 156 个训练节点上做 **重复分层 5 折 CV × 5 次重复（seeds = 0,1,2,3,4）**；每个 seed 独立划分（`StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`）并给出整份训练集的 OOF 预测。指标为每个 seed 的 OOF Macro-F1，报告 5 个 seed 的均值 ± 样本标准差（ddof=1）。84 个测试节点**没有任何标签**，不参与模型选择；最终 `submission.csv` 由 CV 最优的 GAT 配置在全部 156 个训练节点上训练后生成。
- **每折只使用训练折信息**：中位数填补、均值、标准差只在训练折节点特征上拟合再应用到全部节点（本数据无缺失，中位数不生效）；损失只在训练折节点标签上计算；验证折标签不参与训练、不参与早停。
- **传导式设定**：按任务说明允许使用训练与测试节点的公开特征和公开图结构（`data/README.md`：“允许使用训练与测试节点的公开特征进行传导式学习”）。所有模型共享同一图 `edge_index`（无向化后的 1776 条有向边 + 自环）。
- **固定训练配置、无早停**：所有神经网络共享 `pilot.py` 冻结的配置：`hidden=32, dropout=0.2, attn_dropout=0.0, negative_slope=0.2, lr=0.01, weight_decay=5e-3, epochs=125`，全批量 Adam + CrossEntropyLoss；固定 epoch 预算，避免用验证折早停引入乐观偏差。
- **随机性控制**：每个模型在每个 (seed, fold) 上以 `seed*100+fold` 固定初始化与 dropout 随机流；所有模型共用相同 25 组 (seed, fold) 划分，便于配对比较。

### 4.2 超参数预实验（`pilot.py`）

- 仅用训练集、固定 seed=0 的 5 折 CV，模型固定为 GAT H=4；网格 `hidden∈{16,32} × dropout∈{0.2,0.5} × lr∈{0.005,0.01,0.02} × weight_decay∈{5e-4,5e-3}` 共 24 组，每组训练 300 epoch、每 25 epoch 记录平均验证折 Macro-F1（`results/pilot.json`，`logs/pilot.log`）。
- 前 3 名（几乎并列）：`hidden=16, dropout=0.2, lr=0.01, wd=5e-4 @ epoch 150 → 0.9872`；`hidden=16, dropout=0.2, lr=0.02, wd=5e-4 @ epoch 150 → 0.9872`；`hidden=32, dropout=0.2, lr=0.01, wd=5e-3 @ epoch 125 → 0.9869`。
- 冻结选择第 3 组（`hidden=32, dropout=0.2, lr=0.01, wd=5e-3, epochs=125`）：三者差距（0.0003）远小于 seed 间波动；`hidden=32` 可被 1/2/4/8 整除且 H=8 时每头仍有 4 维（`hidden=16` 时每头仅 2 维），`wd=5e-3` 对更大隐层正则更强。
- 说明：预实验与正式消融都只用训练集 CV；由于 seed=0 的折划分也出现在正式 5 次重复中，冻结配置的绝对分数可能有轻微乐观，但所有模型共用同一配置，横向比较不受影响。

### 4.3 消融计划与实际完成情况

| 编号 | 实验 | 对照目的 | 状态 |
|---|---|---|---|
| E0 | 平台 kNN 基线（`baseline.py` / `baseline.ipynb`，k=5） | 最小基线；Notebook/Python 本地运行与提交 | ✅ 已完成 |
| E1 | MLP（无图） | 图结构的贡献 | ✅ 已完成 |
| E2 | 去注意力：GCN 均值（均匀权重 `D̃⁻¹Ã`，等价 GAT 令 att=0） | 去掉注意力机制本身 | ✅ 已完成 |
| E3 | 去注意力：GCN 对称归一（`D̃^{-1/2}ÃD̃^{-1/2}`） | 对照“非学习归一化”的更强版本 | ✅ 已完成 |
| E4 | GAT H=1 / 2 / 4 / 8（总隐层宽度固定 32，每头 32/H 维；输出层 H 头平均） | 头数消融 | ✅ 已完成 |
| E5 | 训练后注意力权重分析（归一化熵、自环权重、同类邻居注意力质量） | 解释 E2/E4 的差异为何小 | ✅ 已完成 |
| — | 固定每头维度（如每头 8 维、总宽度随 H 增长）的头数对照 | 分离“头数”与“每头宽度/容量” | ⚠️ 未做（见第 6 节） |
| — | 论文 Cora/Citeseer/Pubmed 基准复现 | 与论文表格直接对比 | ⚠️ 未做（本任务无这些数据下载；平台数据为教学合成数据） |

模型结构（`models.py`）：

| 模型 | 结构 | 参数量 |
|---|---|---|
| `knn5_baseline` | 训练折标准化 + 前 5 近邻多数投票（与 `baseline.py` 逻辑一致） | 0 |
| `mlp_no_graph` | Dropout(0.2) → Linear(4,32) → ELU → Dropout(0.2) → Linear(32,3) | 259 |
| `gcn_mean_no_attention` / `gcn_sym_no_attention` | 两层 `UniformGCNConv(4,32)` → ELU → `UniformGCNConv(32,3)`，同 dropout | 259 |
| `gat_h1/h2/h4/h8` | 隐层 `ManualGATConv(4, 32/H, heads=H, concat=True)` → ELU → 输出层 `ManualGATConv(32, 3, heads=H, concat=False)`，输入/隐层 Dropout(0.2) | 329 / 431 / 635 / 1043 |

> 头数消融的容量控制：隐层总宽度固定 32，因此 H 增大时每头维度 32/H 缩小、注意力参数不变（每层 2×32），而输出层每头各输出 3 类再平均，参数量随 H 增长（329→1043）。这是 GAT 论文多头输出层设计的直接结果，解读头数差异时需考虑此因素。

---

## 5. 实际运行结果

### 5.1 复现命令

```bash
# 在仓库根目录（Windows Git Bash / PowerShell 均可；PowerShell 如遇 UTF-8 输出可设 PYTHONIOENCODING=utf-8）
python -m pytest -q test_manual_gat.py          # 单元测试与 PyG 对照
python pilot.py > logs/pilot.log 2>&1           # 超参数预实验（约 2.5 分钟 CPU）
python run_ablation.py > logs/ablation.log 2>&1 # 全部消融 + submission.csv（约 1 分钟 CPU）
python analyze_attention.py > logs/attention.log 2>&1
python make_figures.py                          # 生成 figures/*.png
# 平台基线（在 data/ 目录下运行，写入 data/submission.csv）
cd data && python baseline.py
```

### 5.2 单元测试（`logs/test.log`，真实输出）

    32 passed, 1 warning in 4.67s

唯一 warning 是 PyTorch 自带 `torch.jit.script` 弃用提示，与实现无关。32 个用例覆盖：

| 类别 | 用例数 | 要点 |
|---|---|---|
| 与稠密参考对照 | 4 | heads=1/2(concat)/3(mean)/4，非对称随机图（`test_against_dense_reference`） |
| 手算公式 | 1 | 3 节点小图逐项手算 LeakyReLU、邻域 softmax、加权和（`test_hand_computed_formula`） |
| 邻域 softmax 性质 | 1 | 每 target 每头入边权重和 = 1；每节点恰一条自环（`test_neighborhood_softmax_sums_to_one`） |
| 边界情形 | 9 | 孤立点自环输出=Wh_i；无自环孤立点输出=bias 且无 NaN；已有自环被替换；重复边保留；空图 N=0；N>0,E=0；多组 (F_in,F_out,heads,concat) 形状；大 logit 数值稳定；梯度有限 |
| dropout / 非法输入 | 2 | eval 下 attention dropout 为恒等；训练模式下生效；错误形状/越界索引/heads=0 抛 ValueError |
| 去注意力层 | 3 | mean/sym 与稠密参考一致；GAT att=0 退化为均匀 GCN mean 且数值一致 |
| 与 PyG `GATConv` 对照 | 6 | 5 组参数化 + 含已有自环/重复边 1 组；输出、edge_index、注意力权重一致 |
| softmax 辅助函数 | 2 | 空 segment / 无入边行输出 0；自环辅助函数幂等语义（去旧自环再补） |

### 5.3 平台基线运行

- `data/baseline.py` 与 `data/baseline.ipynb` 均在本地运行成功（日志 `logs/baseline_notebook.log`），两者生成的 84 行测试预测完全一致（类别计数 {0:25, 1:31, 2:28}）。
- 消融脚本中的 `knn5_baseline` 复现同一 kNN 逻辑用于 CV；其全训练集测试提交与 `data/baseline.py` 的提交 84/84 一致。

### 5.4 主结果：消融总表（OOF Macro-F1，5 折 × 5 次重复）

来源：`results/ablation.json`、`results/summary.csv`、`logs/ablation.log`。

| 模型 | 参数量 | OOF Macro-F1（均值 ± 标准差） | 各 seed OOF F1 | 测试预测类别计数 {0,1,2} |
|---|---|---|---|---|
| kNN 基线 (k=5) | — | 0.7426 ± 0.0347 | .7198/.7414/.7789/.6984/.7747 | {25, 31, 28} |
| MLP（无图） | 259 | 0.8132 ± 0.0105 | .8096/.8119/.8312/.8097/.8034 | {25, 32, 27} |
| GCN 均值（去注意力） | 259 | 0.9634 ± 0.0052 | .9621/.9620/.9559/.9684/.9684 | {24, 32, 28} |
| GCN 对称归一（去注意力） | 259 | 0.9746 ± 0.0089 | .9684/.9681/.9685/.9808/.9873 | {24, 32, 28} |
| GAT H=1 | 329 | 0.9618 ± 0.0045 | .9621/.9682/.9616/.9615/.9555 | {24, 33, 27} |
| GAT H=2 | 431 | 0.9706 ± 0.0054 | .9683/.9743/.9742/.9621/.9743 | {24, 32, 28} |
| **GAT H=4（主提交）** | 635 | **0.9745 ± 0.0077** | .9870/.9746/.9680/.9683/.9745 | {24, 31, 29} |
| GAT H=8 | 1043 | 0.9721 ± 0.0057 | .9684/.9681/.9682/.9746/.9810 | {24, 33, 27} |

准确率（OOF Accuracy）与 Macro-F1 几乎一致：kNN 0.7462±0.0329，MLP 0.8167±0.0097，GCN 均值 0.9628±0.0054，GCN 对称 0.9744±0.0091，GAT H=1/2/4/8 分别为 0.9615/0.9705/0.9744/0.9718；完整数据见 `results/summary.csv`。

![消融总览](figures/fig1_ablation_overview.png)

### 5.5 配对比较（同一 seed 的 OOF Macro-F1 差值；配对 t 检验仅作描述，n=5）

| 对比 A − B | 均值差 | 差值标准差 | A 更好 / B 更好 | 配对 t（p） | 解读 |
|---|---|---|---|---|---|
| GAT H=4 − GCN 均值 | +0.0111 | 0.0093 | 4 / 1 | 2.68 (0.055) | 相对均匀均值聚合，注意力有约 +1.1pp 的小幅提升，但证据边缘 |
| GAT H=1 − GCN 均值 | −0.0016 | 0.0082 | 2 / 2（1 平） | −0.43 (0.692) | 单头 GAT 与去注意力均值 GCN 无差别 |
| GAT H=4 − GCN 对称归一 | −0.0002 | 0.0133 | 2 / 3 | −0.03 (0.980) | 学到的注意力相对对称归一化**没有可靠优势** |
| GCN 对称 − GCN 均值 | +0.0113 | 0.0053 | 5 / 0 | 4.75 (0.009) | 归一化方式的选择比“是否有注意力”影响更大 |
| GCN 均值 − MLP | +0.1502 | 0.0153 | 5 / 0 | 21.89 (2.6e-5) | 图结构是主要增益来源 |
| GAT H=4 − MLP | +0.1613 | 0.0155 | 5 / 0 | 23.30 (2.0e-5) | 同上 |
| GAT H=2 − GAT H=1 | +0.0088 | 0.0070 | 5 / 0 | 2.84 (0.047) | 多头优于单头 |
| GAT H=4 − GAT H=1 | +0.0127 | 0.0087 | 5 / 0 | 3.27 (0.031) | 多头优于单头 |
| GAT H=8 − GAT H=1 | +0.0103 | 0.0097 | 4 / 1 | 2.37 (0.077) | 多头优于单头（证据略弱） |
| GAT H=4 − GAT H=2 | +0.0038 | 0.0094 | 4 / 1 | 0.92 (0.411) | H=2→4 无显著差异 |
| GAT H=8 − GAT H=4 | −0.0024 | 0.0105 | 3 / 2 | −0.51 (0.634) | H=4→8 无进一步收益 |

**结论（仅限本数据集）**：

1. **图结构 ≫ 注意力**：相对无图 MLP，任何图模型都有 +0.15 以上的 Macro-F1 提升（5/5 seed）。
2. **去注意力**：GAT H=4 比最朴素的均匀均值 GCN 高约 1.1pp（4/5 seed）；但比对称归一 GCN 仅 −0.02pp（2/5 vs 3/5），即在留出验证上**学到的注意力没有超过固定对称归一化**。验证集只有 156 个节点、每 seed 约 4 个节点的差别，需谨慎解读。
3. **头数**：H=2/4/8 稳定优于 H=1（5/5、5/5、4/5）；H=2 到 H=4 到 H=8 之间差异均在噪声内。H=4 在本 CV 下略优，被选为主提交。

![头数消融](figures/fig2_heads_ablation.png)

### 5.6 学习曲线与混淆矩阵

![学习曲线](figures/fig3_learning_curves.png)

- 25 次运行（5 折 × 5 seed）验证折 Macro-F1 均值曲线（每 5 epoch 评估，`results/curves.json`）：MLP 在 epoch 40 后稳定在 ~0.81；GCN 均值/GCN 对称/GAT H=1/GAT H=4 在 epoch 40 时分别约 0.948 / 0.955 / 0.946 / 0.960，epoch 125 时约 0.963 / 0.975 / 0.962 / 0.974。固定 125 epoch 时 GAT H=4 与 GCN 对称均已接近平台期，未见明显过拟合（训练集 5-seed 平均概率拟合准确率 0.9936 对 OOF 0.9744）。
- 主要错误集中在类别 1 与 0/2 的边界（见混淆矩阵）：kNN 在类 1 上召回差；图模型每类错误约 0.2–2.2 个节点/次（平均）。

![混淆矩阵](figures/fig4_confusion.png)

### 5.7 注意力分析（`analyze_attention.py`，GAT H=4 全训练集 5 个 seed）

分析对象是训练后的两层 GAT 的注意力权重（2016 条边实例：1776 条有向边 + 240 条自环），统计每个 target 的归一化注意力熵 `H(p_i)/log k_i`（1=均匀）、自环权重、以及只在有训练标签邻居上的“同类邻居注意力质量”与“同类邻居边占比”（均不含自环）逐节点平均。结果见 `results/attention_analysis.json`，下表为 5 seed 均值：

| 层 | 头 | 归一化熵（±seed std） | 自环权重（均匀基线 0.137） | 最大注意力权重均值 | 同类邻居注意力质量 | 同类邻居边占比 | 质量增益 |
|---|---|---|---|---|---|---|---|
| 1 | H1 | 0.919 ± 0.044 | 0.146 | 0.270 | 0.812 | 0.806 | +0.006 |
| 1 | H2 | 0.935 ± 0.071 | 0.147 | 0.246 | 0.827 | 0.806 | +0.022 |
| 1 | H3 | 0.897 ± 0.108 | 0.145 | 0.283 | 0.824 | 0.806 | +0.018 |
| 1 | H4 | 0.958 ± 0.017 | 0.144 | 0.224 | 0.813 | 0.806 | +0.007 |
| 2 | H1 | 0.977 ± 0.020 | 0.142 | 0.188 | 0.827 | 0.806 | +0.021 |
| 2 | H2 | 0.979 ± 0.013 | 0.141 | 0.186 | 0.829 | 0.806 | +0.023 |
| 2 | H3 | 0.963 ± 0.034 | 0.142 | 0.208 | 0.829 | 0.806 | +0.023 |
| 2 | H4 | 0.971 ± 0.032 | 0.141 | 0.194 | 0.824 | 0.806 | +0.018 |

![注意力分析](figures/fig5_attention_analysis.png)

- **注意力接近均匀**：归一化熵 0.90–0.98，第二层更接近 1；自环权重 0.141–0.147 仅略高于均匀基线 0.137。这直接解释了为什么 GAT 与去注意力 GCN 的结果如此接近——在 4 维特征、82% 同配的合成图上，模型主要依赖图平滑本身，只有轻度重加权。
- **轻度同配偏好**：每层每个头的同类邻居注意力质量都比边占比高 0.6–2.3 个百分点（156 个节点中约 43–50 个节点的注意力更偏向同类邻居）；第二层四个头一致提升约 +2pp。
- **描述性异常**：按目标节点平均，注意力最大的单个邻居（top-1，不含自环）与目标同类的比例约 0.69–0.74，低于随机选一个已标注邻居的 0.808；同时加权总质量仍略偏同类。这与 3.6 节“排序只取决于 source key 分数、与 query 无关”的静态注意力性质一致，也提示在汇报中讨论 GATv2 等动态注意力改进。该指标样本很小（每 seed 约 91–103 个目标有已标注 top-1 邻居），只作描述。

### 5.8 测试提交与自报指标

- **主提交** `submission.csv`：`gat_h4`（CV OOF Macro-F1 最高的 GAT 头数），在全部 156 个训练节点上以 seeds 0–4 训练 5 个模型，对 84 个测试节点的 softmax 概率取平均后取 argmax（`train.py: train_final_and_predict_test`）。格式与 `sample_submission.csv` 一致（84 行，`id,prediction`，无缺失），预测类别计数 {0: 24, 1: 31, 2: 29}。所有模型的测试预测另存于 `results/submissions/`；图模型之间测试预测一致率 97.6%–100%，与 kNN 基线一致率约 80%。
- **自报指标（验证集 OOF，不是测试分数）**：

| 指标 | 数值 | 口径 |
|---|---|---|
| GAT H=4 OOF Macro-F1 | **0.9745 ± 0.0077** | 156 训练节点，5 折 × 5 次重复，均值 ± 样本标准差 |
| GAT H=4 OOF Accuracy | 0.9744 ± 0.0079 | 同上 |
| kNN 基线 OOF Macro-F1 | 0.7426 ± 0.0347 | 同一划分与预处理；`baseline.py` 本身无验证集，仅生成测试提交 |
| GCN 对称归一（去注意力）OOF Macro-F1 | 0.9746 ± 0.0089 | 同一划分 |
| GCN 均值（去注意力）OOF Macro-F1 | 0.9634 ± 0.0052 | 同一划分 |
| MLP（无图）OOF Macro-F1 | 0.8132 ± 0.0105 | 同一划分 |

- **测试集真实分数未知**：平台隐藏标签不在本地，本报告不给出、不猜测测试分数；提交文件只用于平台评测。

---

## 6. 局限与未完成实验（明确标注）

1. **测试分数不可得**：只能报告训练集 5×5 折 CV 的 OOF 指标；最终提交的测试表现需平台给出，本报告未声称测试分数。
2. **数据规模小、任务偏易**：156 个标注节点、4 维特征、3 类、图同配率 82%、无孤立点与缺失值；图模型 OOF 已接近 0.97–0.98 的天花板，消融差异只有 1–2 个节点的量级。结论不能外推到论文的 Cora/Citeseer/Pubmed 或真实异配图。
3. **未完成的计划项**：
   - 未复现论文的 Cora/Citeseer/Pubmed 基准（本任务“暂无可下载文件”，仅有平台教学合成数据；无外部数据）。
   - 未做“固定每头维度（总宽度随 H 增长）”的头数对照，因此头数效应与每头宽度/输出层容量的效应未完全分离。
   - 未探索 attention dropout > 0、残差连接、edge features、更深层数、GATv2 动态注意力、inductive 划分；`attn_dropout` 固定为 0。
   - 未做早停/学习率调度；固定 125 epoch 来自 pilot 预实验。
4. **选择偏差与统计功效**：预实验与正式 CV 都只用训练集，但共享 seed=0 折划分，冻结配置的绝对分数可能略乐观；所有配置共享同一训练流程，横向比较相对公平。重复次数 n=5，配对 t 检验 p 值未做多重比较校正，只作描述性证据；由于只有 156 个训练节点，单次 seed 的 OOF 差 1–2 个节点即可改变排序。
5. **头数消融的容量混淆**：总隐层宽度固定 32 时，H 增大导致每头维度 32/H 减小、输出层参数量从 329 增至 1043；H=4 的优势（+0.0127 vs H=1）可能部分来自多头集成/参数增加而非单纯“更多头”。
6. **实现范围**：手工 GAT 只支持同构图、无权边、add 聚合、单图全批量；与 PyG 的数值一致性测试在 float32、CPU 上完成（rtol 1e-5, atol 1e-6），未覆盖 GPU/float16/超大图。
7. **注意力分析的样本量**：top-1 同配率等逐节点统计在 156 个标注节点上计算，仅作描述，不作为因果结论。

---

## 7. 运行环境、配置与版本

| 项目 | 值（来自 `logs/env.txt`、`logs/env-hardware.txt`） |
|---|---|
| 硬件 | AMD Ryzen 7 8845HS w/ Radeon 780M Graphics；8 核 16 线程；内存 32 GB；**无可用 CUDA，全部 CPU 运行** |
| 操作系统 | Windows 11 Home China (10.0.26300)，64 位 |
| Python | 3.11.9 (MSC v.1938 64 bit AMD64) |
| PyTorch | 2.15.0+cpu（默认 float32，8 线程） |
| PyG | torch-geometric 2.8.1（仅用于对照测试；实现与实验不依赖） |
| 其他 | numpy 2.4.6、pandas 3.1.1、scikit-learn 1.9.1、scipy 1.17.1、matplotlib 3.11.2、python-pptx 1.0.2、pytest |
| 依赖清单 | `logs/pip-freeze.txt`（65 行） |
| 代码 commit | `c543fc0718c32156d8a663e6381179503f0ac52b`（代码、数据、结果、日志首提交，见 `logs/commit.txt`）；报告与幻灯片在后续提交中 |
| 随机种子 | CV 划分与模型初始化 seeds 0–4；pilot 仅 seed 0 |

复现步骤：

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash；PowerShell 用 .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q test_manual_gat.py
python pilot.py > logs/pilot.log 2>&1
python run_ablation.py > logs/ablation.log 2>&1
python analyze_attention.py > logs/attention.log 2>&1
python make_figures.py
(cd data && PYTHONIOENCODING=utf-8 python baseline.py)
```

---

## 8. 参与规则、引用与诚信声明

- **引用**：Veličković et al., *Graph Attention Networks*, ICLR 2018；Brody et al., *How Attentive are Graph Attention Networks?*, ICLR 2022（静态注意力讨论）；PyTorch 文档；PyTorch Geometric `GATConv` / `softmax` / `add_self_loops` 公开源码与接口（2.8.1）。
- **数据**：全部来自平台公开数据集（`data/README.md` 注明“平台原创教学合成数据”）及本任务基线代码；未获取、推断或使用任何隐藏标签/私有材料；未使用外部数据集。
- **工具与协作**：使用 AI（Claude Code）辅助编写代码、运行实验与整理报告；所有代码在本机实际运行，报告中所有数字均来自 `logs/` 与 `results/` 中的真实输出；未实测的数字不写入报告。
- **可复现性**：保留环境、依赖、commit、配置（`results/ablation.json` 中 `protocol` 与各模型 `config`）、每折随机种子与全部日志。

---

## 9. 验收维度自查

| 维度 | 本交付对应内容 |
|---|---|
| 注意力公式汇报 | 第 3.2 节式 (1)–(3)；3.5 节逐行代码对应；3.6 节静态注意力讨论；`GAT论文汇报.pptx` |
| 邻域 softmax | 3.2–3.3 节；`manual_gat.py:64-96`；`test_neighborhood_softmax_sums_to_one`、`test_numerical_stability_large_logits` |
| 多头聚合 | 3.4 节；`manual_gat.py:181-203`；`test_against_dense_reference`、`test_feature_dims_and_heads`、PyG 5 组参数化对照 |
| 实现对应关系 | 3.5 节表格 + 32 个测试（含 6 个 PyG 数值/注意力一致对照）；`logs/test.log` = 32 passed |
| 最小复现 | 5.1–5.3 节；`baseline.py` / `baseline.ipynb` 本地实际运行；`submission.csv`（84 行格式校验通过） |
| 去注意力消融 | E2/E3；5.4–5.5 节：GCN 均值 0.9634、GCN 对称 0.9746 vs GAT H=4 0.9745；配对比较与混淆矩阵 |
| 头数消融 | E4；GAT H=1/2/4/8 = 0.9618/0.9706/0.9745/0.9721；配对比较与学习曲线 |
| 复现依据 | 第 7 节；`logs/env.txt`、`logs/env-hardware.txt`、`logs/pip-freeze.txt`、`logs/commit.txt`、`results/*.json` |
| 局限与未完成标注 | 第 6 节逐条列出未做实验（论文数据集复现、固定每头维度对照、attention dropout、GATv2 等）与统计局限 |
