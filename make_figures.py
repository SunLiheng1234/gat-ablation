"""根据 results/*.json 生成报告/汇报用静态图（浅色背景，固定色序，直接标注）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# dataviz 参考调色板（浅色）
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9a9a9a"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "Arial"],
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#bfbfbf",
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "text.color": TEXT,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

OUT = Path("figures")
OUT.mkdir(exist_ok=True)


def load(name):
    with open(Path("results") / name, encoding="utf-8") as f:
        return json.load(f)


def fig_ablation_dot():
    r = load("ablation.json")["summary"]
    order = [
        ("knn5_baseline", "kNN 基线 (k=5)"),
        ("mlp_no_graph", "MLP（无图）"),
        ("gcn_mean_no_attention", "GCN 均值（去注意力）"),
        ("gcn_sym_no_attention", "GCN 对称归一（去注意力）"),
        ("gat_h1", "GAT H=1"),
        ("gat_h2", "GAT H=2"),
        ("gat_h4", "GAT H=4"),
        ("gat_h8", "GAT H=8"),
    ]
    names = [lab for _, lab in order]
    means = np.array([r[k]["f1_mean"] for k, _ in order])
    stds = np.array([r[k]["f1_std"] for k, _ in order])
    y = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=200)
    for yi, m, s, (k, _) in zip(y, means, stds, order):
        is_gat = k.startswith("gat")
        color = SERIES[0] if is_gat else (SERIES[1] if k.startswith("gcn") else NEUTRAL)
        ax.errorbar(m, yi, xerr=s, fmt="o", color=color, ecolor=color, elinewidth=1.6,
                    capsize=3, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.text(m + s + 0.012, yi, f"{m:.4f} ± {s:.4f}", va="center", ha="left", fontsize=10, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0.68, 1.075)
    ax.set_xlabel("OOF Macro-F1（5 折 × 5 次重复，均值 ± 标准差）")
    ax.set_title("消融总览：图结构是主要增益，注意力/头数影响较小", loc="left", fontsize=13, pad=12)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SERIES[0], markersize=8, label="GAT（多头注意力）"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SERIES[1], markersize=8, label="GCN（均匀权重，去注意力）"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NEUTRAL, markersize=8, label="基线（kNN / MLP）"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.995), frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_ablation_overview.png", bbox_inches="tight")
    plt.close(fig)


def fig_heads():
    r = load("ablation.json")["summary"]
    heads = [1, 2, 4, 8]
    keys = [f"gat_h{h}" for h in heads]
    m = np.array([r[k]["f1_mean"] for k in keys])
    sd = np.array([r[k]["f1_std"] for k in keys])
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    ax.errorbar(heads, m, yerr=sd, color=SERIES[0], marker="o", markersize=8, linewidth=2,
                capsize=3, elinewidth=1.6, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4,
                label="GAT（总隐层宽度固定 32）")
    for h, mi, si in zip(heads, m, sd):
        dy = -20 if h == 1 else 10
        ax.annotate(f"{mi:.4f}", (h, mi), textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=10, color=TEXT)
    gcn_mean = r["gcn_mean_no_attention"]["f1_mean"]
    gcn_sym = r["gcn_sym_no_attention"]["f1_mean"]
    ax.axhline(gcn_mean, color=SERIES[1], linestyle="--", linewidth=1.8, label=f"GCN 均值 {gcn_mean:.4f}")
    ax.axhline(gcn_sym, color=SERIES[2], linestyle=":", linewidth=2.0, label=f"GCN 对称归一 {gcn_sym:.4f}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(heads)
    ax.set_xticklabels([str(h) for h in heads])
    ax.set_xlim(0.85, 9.6)
    ax.set_ylim(0.952, 0.983)
    ax.set_xlabel("注意力头数 H（每头维度 32/H）")
    ax.set_ylabel("OOF Macro-F1")
    ax.set_title("头数消融：H=2/4 优于 H=1，继续增加头数无稳定收益", loc="left", fontsize=12.5, pad=10)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_heads_ablation.png", bbox_inches="tight")
    plt.close(fig)


def fig_curves():
    curves = load("curves.json")
    show = [
        ("mlp_no_graph", "MLP（无图）", SERIES[3]),
        ("gcn_mean_no_attention", "GCN 均值（去注意力）", SERIES[1]),
        ("gat_h1", "GAT H=1", SERIES[2]),
        ("gat_h4", "GAT H=4", SERIES[0]),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=200)
    for key, lab, color in show:
        c = curves[key]
        ep = np.array(c["epoch"])
        mean = np.array(c["val_macro_f1_mean"])
        std = np.array(c["val_macro_f1_std"])
        ax.plot(ep, mean, color=color, linewidth=2, label=lab, zorder=3)
        ax.fill_between(ep, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
    ax.set_xlim(3, 130)
    ax.set_ylim(0.62, 0.995)
    ax.set_xlabel("训练轮次 epoch（全批量 Adam，学习率 0.01）")
    ax.set_ylabel("验证折 Macro-F1（25 次运行 均值 ± 1 标准差）")
    ax.set_title("学习曲线：无图 MLP 收敛后明显偏低，图模型在 ~40 轮后接近饱和", loc="left", fontsize=12.5, pad=10)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_learning_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig_confusion():
    r = load("ablation.json")["summary"]
    show = [("knn5_baseline", "kNN 基线 (k=5)"), ("gcn_mean_no_attention", "GCN 均值（去注意力）"),
            ("gat_h4", "GAT H=4")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=200)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
    for ax, (key, title) in zip(axes, show):
        cm = np.array(r[key]["confusion_matrix_sum_over_seeds"], dtype=float)
        row_norm = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(row_norm, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                val = cm[i, j] / 5.0
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=10,
                        color="#ffffff" if row_norm[i, j] > 0.55 else TEXT)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xlabel("预测类别")
        ax.set_title(title, fontsize=11)
        ax.grid(False)
    axes[0].set_ylabel("真实类别")
    fig.suptitle("混淆矩阵（行归一化颜色；格内数字为 5 次重复 OOF 的平均节点数，每类 50–53 个）",
                 fontsize=11.5, x=0.01, ha="left")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("按真实类别的比例")
    cbar.outline.set_visible(False)
    fig.savefig(OUT / "fig4_confusion.png", bbox_inches="tight")
    plt.close(fig)


def fig_attention():
    a = load("attention_analysis.json")
    heads = ["head0", "head1", "head2", "head3"]
    labels = ["H1", "H2", "H3", "H4"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=200)

    ax = axes[0]
    x = np.arange(4)
    for idx, (layer, name, color, marker, off) in enumerate([
        ("layer1", "第 1 层", SERIES[0], "o", -0.09), ("layer2", "第 2 层", SERIES[1], "s", 0.09)
    ]):
        mean = np.array([a[layer]["aggregated"][h]["mean_normalized_entropy"]["mean"] for h in heads])
        std = np.array([a[layer]["aggregated"][h]["mean_normalized_entropy"]["std"] for h in heads])
        ax.errorbar(x + off, mean, yerr=std, fmt=marker, color=color, markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, elinewidth=1.6, capsize=3,
                    label=name, zorder=3)
    ax.axhline(1.0, color=TEXT2, linestyle="--", linewidth=1.4)
    ax.text(-0.38, 1.004, "均匀注意力 = 1.0", ha="left", va="bottom", fontsize=9.5, color=TEXT2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.78, 1.045)
    ax.set_ylabel("归一化注意力熵 H(p)/log k")
    ax.set_title("注意力接近均匀（越接近 1 越均匀）", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)

    ax = axes[1]
    for idx, (layer, name, color, marker) in enumerate([
        ("layer1", "第 1 层", SERIES[0], "o"), ("layer2", "第 2 层", SERIES[1], "s")
    ]):
        mean = [a[layer]["aggregated"][h]["per_target_same_class_attention_mass_mean"]["mean"] for h in heads]
        ax.plot(x, mean, color=color, marker=marker, markersize=7, linewidth=2, label=name,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
        for xi, mi in zip(x, mean):
            ax.annotate(f"{mi:.3f}", (xi, mi), textcoords="offset points", xytext=(0, 9 if idx == 1 else -16),
                        ha="center", fontsize=8.8, color=TEXT)
    share = a["layer1"]["aggregated"]["head0"]["per_target_same_class_edge_share_mean"]["mean"]
    ax.axhline(share, color=NEUTRAL, linestyle="--", linewidth=1.6)
    ax.text(1.5, share - 0.0012, f"邻居同类边占比 {share:.4f}", fontsize=9, color=TEXT2, va="top", ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.795, 0.840)
    ax.set_ylabel("同类邻居的注意力质量（逐节点均值）")
    ax.set_title("注意力质量仅略偏向同类邻居（+0.6~2.3 个百分点）", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_attention_analysis.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_ablation_dot()
    fig_heads()
    fig_curves()
    fig_confusion()
    fig_attention()
    print("figures written to", OUT.resolve())
