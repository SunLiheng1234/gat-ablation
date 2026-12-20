"""完整消融实验：kNN 基线 / MLP / 去注意力 GCN / 多头 GAT。

协议：
  - 重复分层 5 折 CV：seeds = 0,1,2,3,4，每个 seed 独立划分并产出整份训练集 OOF 预测；
    指标 = 每个 seed 的 OOF macro-F1，报告 5 个 seed 的均值 ± 样本标准差(ddof=1)。
  - 每折只用训练折节点标签计算损失；标准化/中位数只在训练折节点特征上拟合；
    图结构与全部节点公开特征按任务说明用于传导式学习；测试标签不使用。
  - 所有神经网络使用 pilot.py 冻结的同一套训练配置（hidden=32, dropout=0.2, lr=0.01,
    weight_decay=5e-3, epochs=125, 固定 epoch、无早停），头数只改变 head 划分。
  - 最终对每个模型用全部 156 个训练节点、5 个 seed 各训练一次，softmax 概率取平均后
    预测 84 个测试节点；主提交选择 CV 最优的 GAT 头数配置（仅依据训练集 CV）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import load_graph_data
from train import (
    confusion_for_preds,
    run_cv,
    run_knn_cv,
    summarize_curves,
    train_final_and_predict_test,
)

# pilot.py 选出的共享训练配置（见 results/pilot.json）
TRAIN_CFG = {
    "hidden": 32,
    "dropout": 0.2,
    "attn_dropout": 0.0,
    "negative_slope": 0.2,
    "lr": 0.01,
    "weight_decay": 5e-3,
    "epochs": 125,
}


def build_configs():
    base = dict(TRAIN_CFG)
    return {
        "knn5_baseline": None,
        "mlp_no_graph": {"arch": "mlp", **base},
        "gcn_mean_no_attention": {"arch": "gcn", "normalization": "mean", **base},
        "gcn_sym_no_attention": {"arch": "gcn", "normalization": "sym", **base},
        "gat_h1": {"arch": "gat", "heads": 1, **base},
        "gat_h2": {"arch": "gat", "heads": 2, **base},
        "gat_h4": {"arch": "gat", "heads": 4, **base},
        "gat_h8": {"arch": "gat", "heads": 8, **base},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-splits", type=int, default=5)
    args = ap.parse_args()

    out_dir = Path(args.out)
    (out_dir / "submissions").mkdir(parents=True, exist_ok=True)
    data = load_graph_data(args.data)
    seeds = tuple(int(s) for s in args.seeds.split(","))
    configs = build_configs()
    y_tr = data["y"][data["train_idx"]]

    print("Data stats:", json.dumps(data["stats"], ensure_ascii=False))
    print(f"CV: {args.n_splits} folds x {len(seeds)} repeats (seeds={list(seeds)}), "
          f"train_cfg={TRAIN_CFG}\n")

    summary = {}
    oof_store = {}
    curves_store = {}
    subm_store = {}
    for name, cfg in configs.items():
        t0 = time.time()
        print(f"=== {name} ===")
        if cfg is None:
            res = run_knn_cv(data, k=5, seeds=seeds, n_splits=args.n_splits)
            curves, n_params = None, None
        else:
            res = run_cv(cfg, data, seeds=seeds, n_splits=args.n_splits,
                         collect_curve=True, eval_every=5)
            curves = summarize_curves(res["curves"])
            n_params = res["num_params"]
        f1s = np.array(res["f1_per_seed"])
        accs = np.array(res["acc_per_seed"])
        cm = confusion_for_preds(res["preds_per_seed"], y_tr)
        summary[name] = {
            "config": cfg,
            "num_params": n_params,
            "f1_mean": float(f1s.mean()),
            "f1_std": float(f1s.std(ddof=1)),
            "f1_per_seed": [float(x) for x in f1s],
            "acc_mean": float(accs.mean()),
            "acc_std": float(accs.std(ddof=1)),
            "confusion_matrix_sum_over_seeds": cm.tolist(),
            "runtime_sec": round(time.time() - t0, 2),
        }
        print(f"    OOF macro-F1 = {summary[name]['f1_mean']:.4f} ± {summary[name]['f1_std']:.4f} "
              f"| acc = {summary[name]['acc_mean']:.4f} ± {summary[name]['acc_std']:.4f} "
              f"| params = {n_params} | per-seed = {[round(float(x), 4) for x in f1s]} "
              f"| {summary[name]['runtime_sec']}s")
        print(f"    confusion (sum over {len(seeds)} seeds; rows=true 0/1/2, cols=pred):\n{cm}")

        if cfg is not None:
            oof_store[name] = np.stack(res["oof_per_seed"]).astype(np.float32)
            curves_store[name] = curves
            final = train_final_and_predict_test(cfg, data, seeds=seeds)
            pred = final["test_pred"]
            sub = pd.DataFrame({"id": data["test_ids"], "prediction": pred})
            sub.to_csv(out_dir / "submissions" / f"submission_{name}.csv", index=False)
            subm_store[name] = final["test_prob"]
            summary[name]["test_pred_counts"] = {int(c): int((pred == c).sum()) for c in (0, 1, 2)}
            summary[name]["train_fit_acc_5seed_avg_proba"] = round(final["train_fit_acc"], 4)
            summary[name]["train_fit_macro_f1_5seed_avg_proba"] = round(final["train_fit_macro_f1"], 4)
            print(f"    final model on 156 train nodes: train fit acc={final['train_fit_acc']:.4f}, "
                  f"test pred counts={summary[name]['test_pred_counts']}")

    # kNN 基线测试预测（与 data/baseline.py 完全一致的逻辑）
    from data_utils import apply_preprocessor, fit_preprocessor
    from train import knn_baseline_predict
    prep = fit_preprocessor(data["X"][data["train_idx"]])
    X_std = apply_preprocessor(data["X"], prep)
    knn_test = knn_baseline_predict(
        X_std[data["train_idx"]], data["y"][data["train_idx"]], X_std[data["test_idx"]], k=5
    )
    pd.DataFrame({"id": data["test_ids"], "prediction": knn_test}).to_csv(
        out_dir / "submissions" / "submission_knn5_baseline.csv", index=False
    )
    summary["knn5_baseline"]["test_pred_counts"] = {int(c): int((knn_test == c).sum()) for c in (0, 1, 2)}
    subm_store["knn5_baseline"] = None

    # 配对比较：同一 seed 的 OOF macro-F1 差值（描述性）
    def paired(a, b):
        diff = np.array(summary[a]["f1_per_seed"]) - np.array(summary[b]["f1_per_seed"])
        return {
            "a": a, "b": b,
            "diff_per_seed": [float(x) for x in diff],
            "mean_diff": float(diff.mean()),
            "std_diff": float(diff.std(ddof=1)),
            "seeds_a_better": int((diff > 1e-12).sum()),
            "seeds_b_better": int((diff < -1e-12).sum()),
            "seeds_tie": int((np.abs(diff) <= 1e-12).sum()),
        }

    comparisons = [
        paired("gat_h4", "gcn_mean_no_attention"),
        paired("gat_h1", "gcn_mean_no_attention"),
        paired("gat_h1", "mlp_no_graph"),
        paired("gcn_mean_no_attention", "mlp_no_graph"),
        paired("gat_h2", "gat_h1"),
        paired("gat_h4", "gat_h1"),
        paired("gat_h8", "gat_h1"),
    ]

    # 主提交：CV 最优 GAT 头数（只看训练集 OOF）
    gat_names = [n for n in configs if n.startswith("gat_")]
    best_gat = max(gat_names, key=lambda n: summary[n]["f1_mean"])
    main_sub = pd.read_csv(out_dir / "submissions" / f"submission_{best_gat}.csv")
    main_sub.to_csv("submission.csv", index=False)

    # 测试预测与 kNN 基线/kNN 参考的一致率（无真实标签，不是准确率）
    agree = {}
    for n, p in subm_store.items():
        if p is None:
            continue
        agree[n] = {
            "agreement_with_knn5_selfbuilt": float((p.argmax(1) == knn_test).mean()),
        }

    output = {
        "protocol": {
            "cv": f"{args.n_splits}-fold StratifiedKFold x {len(seeds)} repeats",
            "seeds": list(seeds),
            "metric": "OOF macro-F1 (sklearn f1_score average='macro', labels=[0,1,2])",
            "train_cfg_shared": TRAIN_CFG,
            "pilot_ref": "results/pilot.json",
            "epochs": TRAIN_CFG["epochs"],
            "early_stopping": "none (fixed epoch budget)",
            "data_source": "platform synthetic teaching data (data/README.md)",
            "data_stats": data["stats"],
            "test_labels_used": False,
        },
        "summary": summary,
        "comparisons": comparisons,
        "best_gat_by_cv": best_gat,
        "main_submission": f"results/submissions/submission_{best_gat}.csv -> submission.csv",
        "test_pred_agreement_with_knn5": agree,
    }
    with open(out_dir / "ablation.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    with open(out_dir / "curves.json", "w", encoding="utf-8") as f:
        json.dump(curves_store, f, ensure_ascii=False)
    np.savez_compressed(out_dir / "oof_probs.npz", **oof_store)
    np.savez_compressed(out_dir / "test_probs.npz", **{k: v for k, v in subm_store.items() if v is not None})
    with open(out_dir / "comparisons.json", "w", encoding="utf-8") as f:
        json.dump(comparisons, f, ensure_ascii=False, indent=2)

    rows = []
    for name, s in summary.items():
        rows.append({
            "model": name,
            "arch": "knn" if s["config"] is None else s["config"]["arch"],
            "heads": None if s["config"] is None or s["config"]["arch"] != "gat" else s["config"]["heads"],
            "num_params": s["num_params"],
            "oof_macro_f1_mean": round(s["f1_mean"], 4),
            "oof_macro_f1_std": round(s["f1_std"], 4),
            "oof_acc_mean": round(s["acc_mean"], 4),
            "oof_acc_std": round(s["acc_std"], 4),
            "runtime_sec": s["runtime_sec"],
        })
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)

    print("\n=== SUMMARY (OOF macro-F1, mean ± std over seeds) ===")
    for r in rows:
        print(f"{r['model']:26s} params={str(r['num_params']):>5s} "
              f"F1={r['oof_macro_f1_mean']:.4f}±{r['oof_macro_f1_std']:.4f} "
              f"Acc={r['oof_acc_mean']:.4f}±{r['oof_acc_std']:.4f}")
    print("\n=== PAIRED COMPARISONS (OOF macro-F1) ===")
    for c in comparisons:
        print(f"{c['a']} - {c['b']}: mean={c['mean_diff']:+.4f} std={c['std_diff']:.4f} "
              f"(a better {c['seeds_a_better']}/{len(seeds)}, b better {c['seeds_b_better']}, tie {c['seeds_tie']})")
    print(f"\nBest GAT by CV: {best_gat}; main submission written to submission.csv")


if __name__ == "__main__":
    main()
