"""分析训练好的多头 GAT（gat_h4）学到的注意力系数。

只用训练标签（与训练一致），不触碰测试标签：
  - 归一化注意力熵 H(p_i)/log(k_i)：1 表示完全均匀，越接近 0 越集中；
  - 自环权重 alpha_ii；
  - 邻居同配率：对两端都有训练标签的边 j->i，按边数统计的同类比例 vs
    按注意力质量加权的同类比例（不含自环）；
  - top-1 注意力邻居（不含自环）与目标节点同类的比例。
结果写入 results/attention_analysis.json。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data_utils import apply_preprocessor, fit_preprocessor, load_graph_data
from models import build_model
from run_ablation import TRAIN_CFG
from train import set_seed, train_model


def entropy_stats(alpha: np.ndarray, ei: np.ndarray, n: int, y: np.ndarray, labeled_mask: np.ndarray):
    """alpha: [E, H], ei: [2, E] (source->target)。"""
    src, dst = ei[0], ei[1]
    H = alpha.shape[1]
    out = {}
    for h in range(H):
        a = alpha[:, h]
        # 每个 target 的入边权重
        deg = np.bincount(dst, minlength=n).astype(np.float64)
        p_sum = np.bincount(dst, weights=a, minlength=n)
        p_log_p = np.bincount(dst, weights=np.where(a > 0, a * np.log(np.clip(a, 1e-30, None)), 0.0), minlength=n)
        ent = -p_log_p
        norm_ent = ent / np.log(np.maximum(deg, 2))
        self_mask = src == dst
        self_alpha = a[self_mask]
        # 不含自环，用于同配分析
        nonself = ~self_mask
        both = labeled_mask[src] & labeled_mask[dst] & nonself
        same = (y[src] == y[dst])[both]
        w = a[both]
        edge_hom = float(same.mean()) if len(same) else float("nan")
        att_hom = float(w[same].sum() / w.sum()) if w.sum() > 0 else float("nan")
        # 逐 target 的同类邻居注意力质量 vs 同类邻居边占比（都只看有训练标签的邻居，不含自环）
        mass_per_target, share_per_target, top_same, top_total, rand_same = [], [], 0, 0, 0
        rng = np.random.default_rng(0)
        for i in range(n):
            if not labeled_mask[i]:
                continue
            m = (dst == i) & nonself
            js = src[m]
            if len(js) == 0:
                continue
            aa = a[m]
            lab_nb = labeled_mask[js]
            if not lab_nb.any():
                continue
            js_l, aa_l = js[lab_nb], aa[lab_nb]
            same = y[js_l] == y[i]
            mass_per_target.append(float(aa_l[same].sum() / aa_l.sum()))
            share_per_target.append(float(same.mean()))
            rand_j = js_l[int(rng.integers(len(js_l)))]
            rand_same += int(y[rand_j] == y[i])
            top_j = js_l[int(np.argmax(aa_l))]
            top_total += 1
            top_same += int(y[top_j] == y[i])
        mass_arr, share_arr = np.array(mass_per_target), np.array(share_per_target)
        out[f"head{h}"] = {
            "mean_normalized_entropy": float(np.nanmean(norm_ent)),
            "std_normalized_entropy": float(np.nanstd(norm_ent)),
            "uniform_baseline_normalized_entropy": 1.0,
            "mean_self_loop_alpha": float(self_alpha.mean()),
            "uniform_baseline_mean_self_loop_alpha": float(np.mean(1.0 / deg)),
            "mean_max_alpha_per_target": float(
                np.mean([a[dst == i].max() for i in range(n) if (dst == i).any()])
            ),
            "edge_homophily_labeled_nonself_pooled": edge_hom,
            "attention_weighted_homophily_labeled_nonself_pooled": att_hom,
            "per_target_same_class_edge_share_mean": float(share_arr.mean()),
            "per_target_same_class_attention_mass_mean": float(mass_arr.mean()),
            "per_target_attention_mass_gain": float((mass_arr - share_arr).mean()),
            "targets_attention_more_homophilous": int((mass_arr > share_arr + 1e-9).sum()),
            "targets_with_labeled_neighbor": int(len(mass_arr)),
            "top1_labeled_neighbor_same_class_rate": top_same / top_total if top_total else float("nan"),
            "random_labeled_neighbor_same_class_rate": rand_same / top_total if top_total else float("nan"),
        }
    return out


def main():
    data = load_graph_data("data")
    X, y, edge_index = data["X"], data["y"], data["edge_index"]
    train_idx = data["train_idx"]
    cfg = {"arch": "gat", "heads": 4, **TRAIN_CFG}
    prep = fit_preprocessor(X[train_idx])
    X_std = apply_preprocessor(X, prep)
    x_t = torch.from_numpy(X_std)
    n = X.shape[0]
    y_enc = np.full(n, -1)
    labeled = np.zeros(n, dtype=bool)
    y_enc[train_idx] = y[train_idx]
    labeled[train_idx] = True

    all_stats = {"layer1": [], "layer2": []}
    for seed in range(5):
        res = train_model(cfg, X_std, edge_index, y, train_idx, None, seed=seed)
        model = res["model"]
        model.eval()
        with torch.no_grad():
            h, (ei1, a1) = model.conv1(x_t, edge_index, return_attention_weights=True)
            h = F.elu(h)
            _, (ei2, a2) = model.conv2(h, edge_index, return_attention_weights=True)
        ei1_np, a1_np = ei1.numpy(), a1.detach().numpy()
        ei2_np, a2_np = ei2.numpy(), a2.detach().numpy()
        st1 = entropy_stats(a1_np, ei1_np, n, y_enc, labeled)
        st2 = entropy_stats(a2_np, ei2_np, n, y_enc, labeled)
        all_stats["layer1"].append(st1)
        all_stats["layer2"].append(st2)

    def aggregate(layer_runs):
        keys = list(layer_runs[0]["head0"].keys())
        agg = {}
        for h in layer_runs[0].keys():
            agg[h] = {}
            for k in keys:
                vals = np.array([r[h][k] for r in layer_runs], dtype=np.float64)
                agg[h][k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1))}
        return agg

    output = {
        "model": "gat_h4 (hidden=32, 4 heads x 8 ch hidden; output 4 heads x 3 classes averaged)",
        "seeds": [0, 1, 2, 3, 4],
        "n_edges_used": int(ei1_np.shape[1]),
        "layer1": {"per_seed": all_stats["layer1"], "aggregated": aggregate(all_stats["layer1"])},
        "layer2": {"per_seed": all_stats["layer2"], "aggregated": aggregate(all_stats["layer2"])},
    }
    Path("results").mkdir(exist_ok=True)
    with open("results/attention_analysis.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    for layer in ("layer1", "layer2"):
        print(f"=== {layer} (mean over 5 seeds) ===")
        for h, d in output[layer]["aggregated"].items():
            print(
                f"{h}: norm_entropy={d['mean_normalized_entropy']['mean']:.3f}±{d['mean_normalized_entropy']['std']:.3f} "
                f"self_alpha={d['mean_self_loop_alpha']['mean']:.3f} (uniform {d['uniform_baseline_mean_self_loop_alpha']['mean']:.3f}) "
                f"max_alpha={d['mean_max_alpha_per_target']['mean']:.3f} "
                f"same_mass={d['per_target_same_class_attention_mass_mean']['mean']:.4f} "
                f"same_share={d['per_target_same_class_edge_share_mean']['mean']:.4f} "
                f"top1_same={d['top1_labeled_neighbor_same_class_rate']['mean']:.3f} "
                f"random_same={d['random_labeled_neighbor_same_class_rate']['mean']:.3f}"
            )


if __name__ == "__main__":
    main()
