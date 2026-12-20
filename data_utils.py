"""数据加载、图构造与仅用训练折的预处理。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

FEATURES = ["f1", "f2", "f3", "f4"]
CLASSES = [0, 1, 2]
NUM_CLASSES = len(CLASSES)


def load_graph_data(data_dir: str | Path = "data") -> dict:
    """读取平台提供的公开数据并构造传导式图数据。

    - nodes.csv: 240 个节点的公开特征（无缺失）。
    - edges.csv: relation=connects，888 条无向边按单一方向存储（无反向重复），
      因此按无向关系补全反向边，得到 1776 条有向边。
    - train.csv: 156 个带标签训练节点；test.csv: 84 个无标签测试节点。
    """
    data_dir = Path(data_dir)
    nodes = pd.read_csv(data_dir / "nodes.csv")
    edges = pd.read_csv(data_dir / "edges.csv")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv")

    id2idx = {str(v): i for i, v in enumerate(nodes["id"])}
    X = nodes[FEATURES].to_numpy(dtype=np.float32)
    n = len(nodes)

    y = np.full(n, -1, dtype=np.int64)
    train_idx = np.array([id2idx[str(v)] for v in train["id"]], dtype=np.int64)
    test_idx = np.array([id2idx[str(v)] for v in test["id"]], dtype=np.int64)
    y[train_idx] = train["target"].astype(int).to_numpy()

    src = np.array([id2idx[str(v)] for v in edges["source"]], dtype=np.int64)
    dst = np.array([id2idx[str(v)] for v in edges["target"]], dtype=np.int64)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    # 无向关系去重：无序对 (min,max) 只保留一次，再补反向边
    undirected = sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(src, dst)})
    u = np.array([p[0] for p in undirected], dtype=np.int64)
    v = np.array([p[1] for p in undirected], dtype=np.int64)
    edge_index = torch.from_numpy(np.stack([np.concatenate([u, v]), np.concatenate([v, u])], axis=0))

    deg = np.bincount(edge_index[0].numpy(), minlength=n)
    stats = {
        "num_nodes": n,
        "raw_edges": int(len(edges)),
        "undirected_edges": len(undirected),
        "directed_edges_after_symmetrization": int(edge_index.size(1)),
        "num_train": int(len(train_idx)),
        "num_test": int(len(test_idx)),
        "num_features": X.shape[1],
        "class_counts": {int(c): int((y[train_idx] == c).sum()) for c in CLASSES},
        "isolated_nodes": int((deg == 0).sum()),
        "degree_min_median_mean_max": [int(deg.min()), float(np.median(deg)), float(deg.mean()), int(deg.max())],
        "missing_values_in_nodes": int(nodes[FEATURES].isna().sum().sum()),
    }
    return {
        "X": X,
        "y": y,
        "edge_index": edge_index,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "test_ids": test["id"].astype(str).tolist(),
        "sample_sub": sample_sub,
        "stats": stats,
        "nodes_raw": nodes,
        "edges_raw": edges,
        "train_raw": train,
        "test_raw": test,
    }


def fit_preprocessor(X_train: np.ndarray):
    """只在给定训练行上估计中位数、均值、标准差（无缺失时中位数不生效）。"""
    med = np.nanmedian(X_train, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    filled = np.where(np.isnan(X_train), med, X_train)
    mean = filled.mean(axis=0)
    std = filled.std(axis=0, ddof=0)
    std = np.where(std < 1e-8, 1.0, std)
    return {"median": med, "mean": mean, "std": std}


def apply_preprocessor(X: np.ndarray, params: dict) -> np.ndarray:
    filled = np.where(np.isnan(X), params["median"], X)
    return ((filled - params["mean"]) / params["std"]).astype(np.float32)


def make_cv_splits(y_train: np.ndarray, n_splits: int = 5, seed: int = 0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_train)), y_train))
