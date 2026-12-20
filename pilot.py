"""超参数预实验（只用训练集的固定 5 折 CV，seed=0；不看测试集、不使用隐藏标签）。

目的：为后续所有消融实验冻结同一套训练配置（hidden/dropout/lr/weight_decay/epochs）。
预实验模型固定为 GAT heads=4（中间宽度）。结果写入 results/pilot.json 和 logs/pilot.log。
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from data_utils import load_graph_data, make_cv_splits
from train import run_cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/pilot.json")
    ap.add_argument("--seeds", default="0")  # 仅用 seed=0 的固定 5 折划分做预实验
    args = ap.parse_args()

    data = load_graph_data(args.data)
    seeds = tuple(int(s) for s in args.seeds.split(","))
    grid = list(itertools.product([16, 32], [0.2, 0.5], [0.005, 0.01, 0.02], [5e-4, 5e-3]))
    max_epochs = 300
    eval_every = 25

    t0 = time.time()
    records = []
    for i, (hidden, dropout, lr, wd) in enumerate(grid):
        cfg = {
            "arch": "gat", "heads": 4, "hidden": hidden, "dropout": dropout,
            "attn_dropout": 0.0, "negative_slope": 0.2,
            "lr": lr, "weight_decay": wd, "epochs": max_epochs,
        }
        res = run_cv(cfg, data, seeds=seeds, n_splits=5, collect_curve=True, eval_every=eval_every)
        curves = res["curves"]
        epochs = curves[0]["epoch"]
        # 每个评估点上的平均验证 macro-F1（5 折均值）
        f1_by_epoch = np.mean([[c["val_macro_f1"][j] for j in range(len(epochs))] for c in curves], axis=0)
        best_j = int(np.argmax(f1_by_epoch))
        rec = {
            "config": {
                "hidden": hidden, "dropout": dropout, "lr": lr, "weight_decay": wd,
                "heads": 4, "epochs": max_epochs,
            },
            "val_macro_f1_curve": [float(x) for x in f1_by_epoch],
            "eval_epochs": epochs,
            "best_epoch": int(epochs[best_j]),
            "best_mean_fold_f1": float(f1_by_epoch[best_j]),
            "oof_f1_at_best_epoch": None,
        }
        # 同时报告与 best_epoch 最接近的 OOF 分数参考（最终 CV 用 OOF，这里仅作预实验排序）
        records.append(rec)
        print(
            f"[{i+1:2d}/{len(grid)}] hidden={hidden} dropout={dropout} lr={lr} wd={wd} "
            f"best_epoch={rec['best_epoch']} mean_fold_f1={rec['best_mean_fold_f1']:.4f} "
            f"f1@300={f1_by_epoch[-1]:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    records.sort(key=lambda r: -r["best_mean_fold_f1"])
    output = {
        "note": "pilot grid on seed=0 fixed 5-fold CV (training labels only); "
                "metric = mean over folds of per-fold validation macro-F1 at each eval epoch",
        "grid_size": len(grid), "seeds": list(seeds), "eval_every": eval_every,
        "max_epochs": max_epochs,
        "records": records,
        "best": records[0],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("\nTOP 5:")
    for r in records[:5]:
        print(r["config"], "best_epoch", r["best_epoch"], "f1", round(r["best_mean_fold_f1"], 4))


if __name__ == "__main__":
    main()
