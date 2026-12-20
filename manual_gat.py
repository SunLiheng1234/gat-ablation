"""手工 PyTorch 实现 GAT（Graph Attention Network, Velickovic et al., ICLR 2018）。

不依赖 torch_geometric；语义与 PyG ``GATConv`` (2.8.1) 对齐，便于逐数值对照。

公式（单头，边 j -> i，i 为 target/query，j 为 source/key）：
    e_ij      = LeakyReLU( a_dst^T W h_i + a_src^T W h_j )        # 原论文 a^T [Wh_i || Wh_j]
    alpha_ij  = exp(e_ij) / sum_{k in N(i) U {i}} exp(e_ik)       # 邻域 softmax
    h_i'      = sum_{j in N(i) U {i}} alpha_ij * W h_j            # 消息聚合
多头：
    hidden: h_i' = ||_{k=1..K} ( sum_j alpha_ij^k W^k h_j )       # concat
    output: h_i' = (1/K) sum_k ( sum_j alpha_ij^k W^k h_j )       # mean
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 基础算子
# ---------------------------------------------------------------------------
def _check_inputs(x: Tensor, edge_index: Tensor, edge_weight: Tensor | None = None):
    if x.dim() != 2:
        raise ValueError(f"x 必须是 [N, F]，实际 {tuple(x.shape)}")
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError(f"edge_index 必须是 [2, E]，实际 {tuple(edge_index.shape)}")
    if edge_index.dtype not in (torch.int64, torch.int32):
        raise ValueError("edge_index 必须是整型")
    n = x.size(0)
    if edge_index.numel() > 0:
        lo = int(edge_index.min())
        hi = int(edge_index.max())
        if lo < 0 or hi >= n:
            raise ValueError(f"edge_index 越界: min={lo}, max={hi}, N={n}")
    if edge_weight is not None and edge_weight.numel() != edge_index.size(1):
        raise ValueError("edge_weight 长度必须等于 E")
    return n


def remove_self_loops(edge_index: Tensor) -> Tensor:
    """去掉已有自环，与 PyG GATConv(add_self_loops=True) 的语义一致。"""
    if edge_index.numel() == 0:
        return edge_index
    mask = edge_index[0] != edge_index[1]
    return edge_index[:, mask]


def add_self_loops_fn(edge_index: Tensor, num_nodes: int, remove_existing: bool = True) -> Tensor:
    """为每个节点 i 追加一条 (i, i) 自环。

    remove_existing=True 时先删掉输入里已有的自环，保证每个节点恰好一条自环
    （与 PyG GATConv 行为一致；PyG 先 remove_self_loops 再 add_self_loops）。
    """
    if remove_existing:
        edge_index = remove_self_loops(edge_index)
    loop = torch.arange(num_nodes, dtype=edge_index.dtype, device=edge_index.device)
    loops = torch.stack([loop, loop], dim=0)
    return torch.cat([edge_index, loops], dim=1)


def segment_softmax(scores: Tensor, index: Tensor, num_segments: int) -> Tensor:
    """对每个 segment（target 节点）在最后一维做数值稳定 softmax。

    scores: [E, H]，index: [E]（取值 0..num_segments-1，即 target 节点）
    没有入边的 segment 输出 0（而不是 NaN），避免孤立点/无自环时出现 NaN。
    """
    if scores.dim() != 2:
        raise ValueError("scores 必须是 [E, H]")
    if scores.numel() == 0:
        return scores.new_zeros((0, scores.size(1)))

    heads = scores.size(1)
    neg_inf = torch.full(
        (num_segments, heads), float("-inf"), dtype=scores.dtype, device=scores.device
    )
    # 每个 target、每个 head 的最大 logit，用于数值稳定
    row_max = neg_inf.scatter_reduce(
        0, index.unsqueeze(-1).expand(-1, heads), scores, reduce="amax", include_self=True
    )
    # 没有任何入边的 segment row_max = -inf；用 0 占位避免 (-inf) - (-inf) = NaN
    safe_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    exp_scores = torch.exp(scores - safe_max[index])

    denom = scores.new_zeros((num_segments, heads))
    denom.index_add_(0, index, exp_scores)
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    out = exp_scores / safe_denom[index]
    return out


def scatter_softmax(scores: Tensor, index: Tensor, num_segments: int) -> Tensor:
    """segment_softmax 的别名，语义与 PyG ``torch_geometric.utils.softmax`` 对齐。"""
    return segment_softmax(scores, index, num_segments)


def scatter_add(src: Tensor, index: Tensor, num_segments: int) -> Tensor:
    """src: [E, ...] -> out: [num_segments, ...]，按 index 求和。"""
    out_shape = (num_segments,) + tuple(src.shape[1:])
    out = src.new_zeros(out_shape)
    if src.numel() == 0:
        return out
    flat = out.view(num_segments, -1)
    flat.index_add_(0, index, src.reshape(src.size(0), -1))
    return out


# ---------------------------------------------------------------------------
# 单层 GAT（对齐 PyG GATConv）
# ---------------------------------------------------------------------------
class ManualGATConv(nn.Module):
    """手工 GAT 层。

    参数命名与 PyG ``GATConv`` 一致：
      weight  [F_in, heads * out_channels]
      att_src [1, heads, out_channels]   —— 作用在 source (key) 节点上
      att_dst [1, heads, out_channels]   —— 作用在 target (query) 节点上
      bias    [heads * out_channels] 或 [out_channels]（concat=False 时）
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,          # attention dropout（softmax 之后），与 PyG 一致
        add_self_loops: bool = True,
        bias: bool = True,
        aggr: str = "add",
    ):
        super().__init__()
        if in_channels <= 0 or out_channels <= 0 or heads <= 0:
            raise ValueError("in_channels/out_channels/heads 必须为正整数")
        if aggr != "add":
            raise ValueError("仅支持 aggr='add'（softmax 权重求和）")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        self.aggr = aggr

        total_out = out_channels * (heads if concat else 1)
        self.weight = nn.Parameter(torch.empty(in_channels, heads * out_channels))
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        if bias:
            self.bias = nn.Parameter(torch.empty(total_out))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight, gain=math.sqrt(2.0))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        return_attention_weights: bool = False,
    ):
        n = _check_inputs(x, edge_index)
        H, C = self.heads, self.out_channels

        if self.add_self_loops:
            edge_index = add_self_loops_fn(edge_index, n, remove_existing=True)
        src, dst = edge_index[0], edge_index[1]
        E = edge_index.size(1)

        # 1) 线性变换：W: [F_in, H*C]，拆成 H 个头
        xw = (x @ self.weight).view(n, H, C)                 # [N, H, C]

        # 2) 注意力 logits：e_ij = LeakyReLU(att_dst·Wh_i + att_src·Wh_j)
        alpha_src = (xw * self.att_src).sum(dim=-1)          # [N, H]
        alpha_dst = (xw * self.att_dst).sum(dim=-1)          # [N, H]
        e = alpha_src[src] + alpha_dst[dst]                  # [E, H]
        e = F.leaky_relu(e, self.negative_slope)

        # 3) 邻域 softmax：按 target (dst) 分组归一化
        alpha = segment_softmax(e, dst, n)                   # [E, H]，每 target 每头和为 1
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # 4) 消息聚合：m_{j->i} = alpha_ij * W h_j，再按 target 求和
        msg = xw[src] * alpha.unsqueeze(-1)                  # [E, H, C]
        out = scatter_add(msg, dst, n)                       # [N, H, C]

        # 5) 多头合并 + bias
        if self.concat:
            out = out.reshape(n, H * C)
        else:
            out = out.mean(dim=1)
        if self.bias is not None:
            out = out + self.bias

        if return_attention_weights:
            return out, (edge_index, alpha)
        return out


# ---------------------------------------------------------------------------
# 去注意力对照层：均匀注意力（邻域均值，即 GCN mean / GraphSAGE-mean）
# ---------------------------------------------------------------------------
class UniformGCNConv(nn.Module):
    """去掉注意力：alpha_ij = 1 / |N(i) U {i}|（常数），等价于 GAT 固定均匀权重。

    normalization="mean":  D~^{-1} A~ X W   （无向均值聚合）
    normalization="sym":   D~^{-1/2} A~ D~^{-1/2} X W （Kipf & Welling GCN）
    其中 A~ = A + I，A 为无向邻接（有向边实例按原样参与度数统计）。
    """

    def __init__(self, in_channels: int, out_channels: int, normalization: str = "mean",
                 add_self_loops: bool = True, bias: bool = True):
        super().__init__()
        if normalization not in ("mean", "sym"):
            raise ValueError("normalization 只能是 'mean' 或 'sym'")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalization = normalization
        self.add_self_loops = add_self_loops
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight, gain=math.sqrt(2.0))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        n = _check_inputs(x, edge_index)
        if self.add_self_loops:
            edge_index = add_self_loops_fn(edge_index, n, remove_existing=True)
        src, dst = edge_index[0], edge_index[1]

        # 入度按 target 统计（与 GCN 消息方向一致）
        deg = x.new_zeros(n)
        if edge_index.numel() > 0:
            deg.index_add_(0, dst, x.new_ones(edge_index.size(1)))
        deg_safe = torch.where(deg > 0, deg, torch.ones_like(deg))
        if self.normalization == "mean":
            coef = 1.0 / deg_safe[dst]
        else:
            inv_sqrt = deg_safe.pow(-0.5)
            coef = inv_sqrt[src] * inv_sqrt[dst]

        xw = x @ self.weight                                  # [N, F_out]
        msg = xw[src] * coef.unsqueeze(-1)                    # [E, F_out]
        out = scatter_add(msg, dst, n)
        if self.bias is not None:
            out = out + self.bias
        return out


# ---------------------------------------------------------------------------
# 纯 PyTorch 稠密参考实现（仅用于测试逐元素数值对照）
# ---------------------------------------------------------------------------
def dense_gat_reference(
    x: Tensor,
    edge_index: Tensor,
    weight: Tensor,
    att_src: Tensor,
    att_dst: Tensor,
    bias: Tensor | None = None,
    heads: int = 1,
    concat: bool = True,
    negative_slope: float = 0.2,
    add_self_loops: bool = True,
) -> Tensor:
    """显式构造 [N_target, N_source, H] 注意力矩阵再 mask + softmax 的参考实现。

    重复边语义：与 PyG/本实现一致，每条边实例各占一个 softmax 项，等价于
    logit 加上 log(重数) 后用稠密 softmax。
    """
    n, _ = x.shape
    in_f, hc = weight.shape
    assert in_f == x.shape[1], "weight 第一维必须等于 F_in"
    assert hc % heads == 0, "heads*out_channels 必须能被 heads 整除"
    C = hc // heads

    # 稠密计数矩阵 count[target, source]
    count = x.new_zeros((n, n))
    if edge_index.numel() > 0:
        count.index_put_((edge_index[1], edge_index[0]), torch.ones(edge_index.size(1), dtype=x.dtype), accumulate=True)
    if add_self_loops:
        loop_mask = torch.eye(n, dtype=torch.bool)
        count = count.masked_fill(loop_mask, 0.0) + torch.eye(n, dtype=x.dtype)

    xw = (x @ weight).view(n, heads, C)                       # [N, H, C]
    q = (xw * att_dst).sum(dim=-1)                            # [N, H] target
    k = (xw * att_src).sum(dim=-1)                            # [N, H] source
    e = F.leaky_relu(q[:, None, :] + k[None, :, :], negative_slope)  # [N_t, N_s, H]

    has_edge = count > 0                                      # [N_t, N_s]
    log_count = torch.log(count.clamp_min(1.0))               # [N_t, N_s]
    masked = e.masked_fill(~has_edge.unsqueeze(-1), float("-inf"))
    # 重复边等价于每个重复项相同 logit：加上 log(重数) 后做 softmax
    scores = masked + log_count.unsqueeze(-1)
    # 孤立且无自环的行全为 -inf：softmax 前用 0 占位，之后权重清零
    all_neg_inf = torch.isneginf(scores).all(dim=1, keepdim=True)  # [N_t, 1, H]
    scores = torch.where(all_neg_inf, torch.zeros_like(scores), scores)
    alpha = torch.softmax(scores, dim=1)                      # [N_t, N_s, H]
    alpha = torch.where(all_neg_inf, torch.zeros_like(alpha), alpha)

    out = torch.einsum("ijh,jhc->ihc", alpha, xw)             # [N, H, C]
    out = out.reshape(n, heads * C) if concat else out.mean(dim=1)
    if bias is not None:
        out = out + bias
    return out


def dense_uniform_reference(
    x: Tensor,
    edge_index: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    normalization: str = "mean",
    add_self_loops: bool = True,
) -> Tensor:
    """UniformGCNConv 的稠密参考：A_norm @ (xW) + b。"""
    n = x.shape[0]
    cnt = x.new_zeros((n, n))
    if edge_index.numel() > 0:
        cnt.index_put_((edge_index[1], edge_index[0]), torch.ones(edge_index.size(1), dtype=x.dtype), accumulate=True)
    if add_self_loops:
        cnt = cnt.masked_fill(torch.eye(n, dtype=torch.bool), 0.0) + torch.eye(n, dtype=x.dtype)
    deg = cnt.sum(dim=1)
    deg_safe = torch.where(deg > 0, deg, torch.ones_like(deg))
    if normalization == "mean":
        A_norm = cnt / deg_safe[:, None]
    else:
        inv_sqrt = deg_safe.pow(-0.5)
        A_norm = cnt * inv_sqrt[:, None] * inv_sqrt[None, :]
    out = A_norm @ (x @ weight)
    if bias is not None:
        out = out + bias
    return out
