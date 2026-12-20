"""对比模型：GAT（多头）、去注意力 GCN（均匀权重）、无图 MLP。"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from manual_gat import ManualGATConv, UniformGCNConv


class GATNet(nn.Module):
    """两层 GAT：hidden 层多头 concat（总宽度 hidden），输出层多头 mean。"""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        num_classes: int,
        heads: int = 1,
        dropout: float = 0.4,
        attn_dropout: float = 0.0,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        if hidden % heads != 0:
            raise ValueError(f"hidden={hidden} 必须能被 heads={heads} 整除")
        per_head = hidden // heads
        self.heads = heads
        self.dropout = dropout
        self.conv1 = ManualGATConv(
            in_dim, per_head, heads=heads, concat=True,
            negative_slope=negative_slope, dropout=attn_dropout,
        )
        self.conv2 = ManualGATConv(
            hidden, num_classes, heads=heads, concat=False,
            negative_slope=negative_slope, dropout=attn_dropout,
        )

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GCNNet(nn.Module):
    """去注意力对照：结构/宽度/激活/正则与 GATNet 相同，仅把注意力换成均匀权重。"""

    def __init__(self, in_dim: int, hidden: int, num_classes: int,
                 normalization: str = "mean", dropout: float = 0.4):
        super().__init__()
        self.dropout = dropout
        self.conv1 = UniformGCNConv(in_dim, hidden, normalization=normalization)
        self.conv2 = UniformGCNConv(hidden, num_classes, normalization=normalization)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class MLPNet(nn.Module):
    """无图对照：忽略边，只用节点特征。"""

    def __init__(self, in_dim: int, hidden: int, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.dropout = dropout
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x, edge_index=None):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.fc2(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(config: dict, in_dim: int, num_classes: int) -> nn.Module:
    arch = config["arch"]
    if arch == "gat":
        return GATNet(
            in_dim, config["hidden"], num_classes, heads=config["heads"],
            dropout=config["dropout"], attn_dropout=config["attn_dropout"],
            negative_slope=config["negative_slope"],
        )
    if arch == "gcn":
        return GCNNet(
            in_dim, config["hidden"], num_classes,
            normalization=config["normalization"], dropout=config["dropout"],
        )
    if arch == "mlp":
        return MLPNet(in_dim, config["hidden"], num_classes, dropout=config["dropout"])
    raise ValueError(f"未知 arch: {arch}")
