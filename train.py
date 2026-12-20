"""训练/评估工具：全图（传导式）全批量训练，只用训练折标签计算损失。"""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data_utils import (
    CLASSES,
    NUM_CLASSES,
    apply_preprocessor,
    fit_preprocessor,
    make_cv_splits,
)
from models import build_model, count_parameters


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0))


@torch.no_grad()
def predict_logits(model, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    model.eval()
    return model(x, edge_index)


def train_model(
    config: dict,
    X_std: np.ndarray,
    edge_index: torch.Tensor,
    y: np.ndarray,
    train_nodes: np.ndarray,
    eval_nodes: np.ndarray | None = None,
    seed: int = 0,
    eval_every: int = 0,
    return_curve: bool = False,
):
    """在全部节点/边上做传导式训练；损失只在 train_nodes 上计算。"""
    set_seed(seed)
    x = torch.from_numpy(X_std)
    y_t = torch.from_numpy(y.astype(np.int64))
    tr = torch.from_numpy(train_nodes.astype(np.int64))
    if eval_nodes is not None:
        ev = torch.from_numpy(eval_nodes.astype(np.int64))
    model = build_model(config, X_std.shape[1], NUM_CLASSES)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])

    curve = {"epoch": [], "train_loss": [], "val_loss": [], "val_macro_f1": [], "val_acc": []}
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        opt.zero_grad()
        logits = model(x, edge_index)
        loss = F.cross_entropy(logits[tr], y_t[tr])
        loss.backward()
        opt.step()

        if return_curve and eval_nodes is not None and eval_every > 0 and epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():
                all_logits = model(x, edge_index)
                val_loss = float(F.cross_entropy(all_logits[ev], y_t[ev]).detach())
                pred = all_logits[ev].argmax(dim=1).numpy()
            curve["epoch"].append(epoch)
            curve["train_loss"].append(float(loss.detach()))
            curve["val_loss"].append(val_loss)
            curve["val_macro_f1"].append(macro_f1(y[ev.numpy()], pred))
            curve["val_acc"].append(float(accuracy_score(y[ev.numpy()], pred)))

    logits = predict_logits(model, x, edge_index)
    proba = F.softmax(logits, dim=-1).numpy()
    return {"model": model, "proba": proba, "curve": curve if return_curve else None}


def run_cv(
    config: dict,
    data: dict,
    seeds=(0, 1, 2, 3, 4),
    n_splits: int = 5,
    collect_curve: bool = False,
    eval_every: int = 50,
    verbose: bool = False,
):
    """重复分层 K 折 CV：每个 seed 独立划分并给出整份训练集的 OOF 预测。

    每个 fold：仅用训练折节点标签；仅用训练折节点特征估计标准化参数；
    图结构与所有节点公开特征（传导式）照常使用；不使用任何验证折标签。
    """
    X, y, edge_index = data["X"], data["y"], data["edge_index"]
    train_idx = data["train_idx"]
    y_tr = y[train_idx]
    n_tr = len(train_idx)

    oof_per_seed = []
    f1_per_seed = []
    acc_per_seed = []
    preds_per_seed = []
    curves = []
    param_counts = []

    for seed in seeds:
        oof = np.zeros((n_tr, NUM_CLASSES), dtype=np.float32)
        pred = np.zeros(n_tr, dtype=np.int64)
        splits = make_cv_splits(y_tr, n_splits=n_splits, seed=seed)
        for fold, (pos_tr, pos_va) in enumerate(splits):
            nodes_tr, nodes_va = train_idx[pos_tr], train_idx[pos_va]
            prep = fit_preprocessor(X[nodes_tr])
            X_std = apply_preprocessor(X, prep)
            out = train_model(
                config, X_std, edge_index, y, nodes_tr, nodes_va,
                seed=seed * 100 + fold, eval_every=eval_every, return_curve=collect_curve,
            )
            proba_va = out["proba"][nodes_va]
            oof[pos_va] = proba_va
            pred[pos_va] = proba_va.argmax(axis=1)
            if collect_curve:
                curves.append(out["curve"])
            if not param_counts:
                param_counts.append(count_parameters(out["model"]))
        f1 = macro_f1(y_tr, pred)
        acc = float(accuracy_score(y_tr, pred))
        oof_per_seed.append(oof)
        preds_per_seed.append(pred)
        f1_per_seed.append(f1)
        acc_per_seed.append(acc)
        if verbose:
            print(f"    seed={seed} OOF macro-F1={f1:.4f} acc={acc:.4f}")

    f1_arr = np.array(f1_per_seed)
    acc_arr = np.array(acc_per_seed)
    return {
        "f1_per_seed": f1_per_seed,
        "acc_per_seed": acc_per_seed,
        "f1_mean": float(f1_arr.mean()),
        "f1_std": float(f1_arr.std(ddof=1)) if len(f1_arr) > 1 else 0.0,
        "acc_mean": float(acc_arr.mean()),
        "acc_std": float(acc_arr.std(ddof=1)) if len(acc_arr) > 1 else 0.0,
        "oof_per_seed": oof_per_seed,
        "preds_per_seed": preds_per_seed,
        "curves": curves,
        "num_params": int(param_counts[0]) if param_counts else None,
        "n_splits": n_splits,
        "seeds": list(seeds),
    }


def summarize_curves(curves):
    """把多次运行的 learning curve 按 epoch 取均值/标准差。"""
    if not curves:
        return None
    epochs = curves[0]["epoch"]
    out = {"epoch": epochs}
    for key in ("train_loss", "val_loss", "val_macro_f1", "val_acc"):
        arr = np.array([c[key] for c in curves], dtype=np.float64)
        out[key + "_mean"] = arr.mean(axis=0).round(6).tolist()
        out[key + "_std"] = (arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1])).round(6).tolist()
    return out


def confusion_for_preds(preds_list, y_tr):
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for pred in preds_list:
        cm += confusion_matrix(y_tr, pred, labels=CLASSES)
    return cm


def knn_baseline_predict(X_fit: np.ndarray, y_fit: np.ndarray, X_query: np.ndarray, k: int = 5) -> np.ndarray:
    """与 data/baseline.py 相同的 kNN 逻辑（欧氏距离、前 k 近邻多数投票）。"""
    preds = []
    for q in X_query:
        d = ((X_fit - q) ** 2).sum(axis=1)
        near = np.argsort(d, kind="stable")[:k]
        votes = y_fit[near].tolist()
        counts = {}
        for v in votes:
            counts[v] = counts.get(v, 0) + 1
        best = max(counts.values())
        preds.append(next(v for v in votes if counts[v] == best))
    return np.array(preds, dtype=np.int64)


def run_knn_cv(data: dict, k: int = 5, seeds=(0, 1, 2, 3, 4), n_splits: int = 5):
    X, y, train_idx = data["X"], data["y"], data["train_idx"]
    y_tr = y[train_idx]
    f1s, accs, preds_list = [], [], []
    for seed in seeds:
        splits = make_cv_splits(y_tr, n_splits=n_splits, seed=seed)
        pred = np.zeros(len(train_idx), dtype=np.int64)
        for pos_tr, pos_va in splits:
            nodes_tr, nodes_va = train_idx[pos_tr], train_idx[pos_va]
            prep = fit_preprocessor(X[nodes_tr])
            X_tr = apply_preprocessor(X[nodes_tr], prep)
            X_va = apply_preprocessor(X[nodes_va], prep)
            pred[pos_va] = knn_baseline_predict(X_tr, y[nodes_tr], X_va, k=k)
        f1s.append(macro_f1(y_tr, pred))
        accs.append(float(accuracy_score(y_tr, pred)))
        preds_list.append(pred)
    f1_arr, acc_arr = np.array(f1s), np.array(accs)
    return {
        "f1_per_seed": f1s,
        "acc_per_seed": accs,
        "f1_mean": float(f1_arr.mean()),
        "f1_std": float(f1_arr.std(ddof=1)),
        "acc_mean": float(acc_arr.mean()),
        "acc_std": float(acc_arr.std(ddof=1)),
        "preds_per_seed": preds_list,
    }


def train_final_and_predict_test(config: dict, data: dict, seeds=(0, 1, 2, 3, 4)):
    """用全部 156 个训练节点训练（每个 seed 一个模型），测试概率按 seed 平均。"""
    X, y, edge_index, train_idx, test_idx = (
        data["X"], data["y"], data["edge_index"], data["train_idx"], data["test_idx"]
    )
    prep = fit_preprocessor(X[train_idx])
    X_std = apply_preprocessor(X, prep)
    test_probs = []
    train_probs = []
    for seed in seeds:
        out = train_model(config, X_std, edge_index, y, train_idx, None, seed=seed)
        test_probs.append(out["proba"][test_idx])
        train_probs.append(out["proba"][train_idx])
    mean_test = np.mean(test_probs, axis=0)
    mean_train = np.mean(train_probs, axis=0)
    return {
        "test_prob": mean_test,
        "test_pred": mean_test.argmax(axis=1).astype(int),
        "train_prob_mean": mean_train,
        "train_fit_acc": float(accuracy_score(y[train_idx], mean_train.argmax(axis=1))),
        "train_fit_macro_f1": macro_f1(y[train_idx], mean_train.argmax(axis=1)),
    }
