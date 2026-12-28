"""Generate publication-grade IEEE figures for SVNCKH -> arXiv extension."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main() -> None:
    with open("outputs/svnckh_arxiv_extension/robustness_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    out_dir = Path("SVNCKH")
    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Figure 1: Label Distribution Shift (Equal Non-Refuted) & Balanced Subsampling
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"width_ratios": [1.2, 1.0]})

    sweep = res["exp2_label_distribution_shift"]["sweep_eq"]
    pis = sorted(float(k) for k in sweep.keys())

    styles = [
        ("Always-Refuted", "#7f7f7f", ":", 1.4, None),
        ("F3 (Hist. Error)", "#d62728", "-", 1.9, "o"),
        ("F4 (Placebo)", "#ff7f0e", "--", 1.7, "s"),
        ("F1 (Header)", "#1f77b4", "-", 2.0, "^"),
        ("F0 (Neutral)", "#2ca02c", "-.", 1.6, "D"),
        ("G2 (Gold ICL)", "#9467bd", ":", 1.5, "v"),
    ]
    for arm, color, ls, lw, marker in styles:
        ys = [sweep[str(p)][arm]["accuracy"] for p in pis]
        ax1.plot(
            [p * 100 for p in pis],
            ys,
            label=arm,
            color=color,
            linestyle=ls,
            linewidth=lw,
            marker=marker,
            markersize=3.2,
            markevery=2,
        )

    ax1.axvline(25.0, color="#1f77b4", linestyle=":", linewidth=0.95, alpha=0.75)
    ax1.text(26.0, 14.5, "Uniform\n(25.0%)", fontsize=6.8, color="#1f77b4")
    ax1.axvline(38.06, color="#d62728", linestyle="--", linewidth=0.85, alpha=0.6)
    ax1.text(39.0, 14.5, "F1/F3 Cross\n(38.1%)", fontsize=6.8, color="#d62728")

    ax1.set_xlabel("Target Refuted Prevalence $\\pi_{\\mathrm{Refuted}}$ (%) [$\\pi^{\\mathrm{eq}}$]")
    ax1.set_ylabel("Expected Accuracy (%)")
    ax1.set_title("(a) Label Shift (Equal Non-Refuted Split)")
    ax1.set_ylim(10, 72)
    ax1.set_xlim(10, 70)
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9, handlelength=1.8, columnspacing=0.8)

    # Panel (b): Skewed vs Balanced Subsampling (1000 draws, n=40/class)
    sub_arms = res["exp1_class_balanced_subsampling"]["arms"]
    table_m = res["exp3_metric_ranking_reversal"]["metrics_table"]
    arm_order = ["G2 (Gold ICL)", "F0 (Neutral)", "F1 (Header)", "F2 (Mistake-Only)", "F3 (Hist. Error)", "F4 (Placebo)", "Always-Refuted"]
    short_labels = ["G2", "F0", "F1", "F2", "F3", "F4", "All-Ref"]

    x = np.arange(len(arm_order))
    w = 0.36
    skewed_vals = [table_m[a]["raw_acc"] for a in arm_order]
    bal_vals = [sub_arms[a]["bal_sub_acc_mean"] for a in arm_order]
    bal_errs = [sub_arms[a]["bal_sub_acc_std"] for a in arm_order]

    ax2.bar(x - w / 2, skewed_vals, width=w, color="#4c72b0", label="Skewed AVeriTeC ($N=550$)")
    ax2.bar(x + w / 2, bal_vals, width=w, yerr=bal_errs, capsize=2.0, color="#dd8452", label="Balanced Subsample ($4\\times 40$)")

    ax2.axhline(25.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=20, ha="right")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Skewed vs. Balanced Subsampling")
    ax2.set_ylim(0, 66)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_distribution_shift.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 2: Metric Ranking Reversal Slopegraph
    # =========================================================================
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    ranks = res["exp3_metric_ranking_reversal"]["ranks"]
    metrics = ["raw_acc", "weighted_f1", "kappa", "mcc", "macro_f1", "bal_acc"]
    metric_labels = ["Raw Acc.", "Weighted-F1", "Cohen's $\\kappa$", "MCC", "Macro-F1", "Bal. Acc."]

    arm_styles = {
        "Always-Refuted": ("#7f7f7f", ":", 1.8, "x"),
        "F4 (Placebo)": ("#ff7f0e", "--", 1.8, "s"),
        "F3 (Hist. Error)": ("#d62728", "-", 2.0, "o"),
        "F1 (Header)": ("#1f77b4", "-", 2.3, "^"),
        "F2 (Mistake-Only)": ("#8c564b", "-.", 1.3, "P"),
        "B0 (Zero-Shot)": ("#17becf", ":", 1.3, "*"),
        "F0 (Neutral)": ("#2ca02c", "-", 2.0, "D"),
        "G2 (Gold ICL)": ("#9467bd", "-.", 1.5, "v"),
    }

    xs = np.arange(len(metrics))
    for arm, (color, ls, lw, marker) in arm_styles.items():
        ys = [ranks[arm][m] for m in metrics]
        ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=4.5, label=arm)
        # Annotate left and right ranks
        ax.text(-0.12, ys[0], f"{arm.split()[0]} (#{ys[0]})", ha="right", va="center", fontsize=7.0, color=color, fontweight="bold" if arm in ("F1 (Header)", "Always-Refuted", "F0 (Neutral)") else "normal")
        ax.text(len(metrics) - 1 + 0.12, ys[-1], f"(#{ys[-1]}) {arm.split()[0]}", ha="left", va="center", fontsize=7.0, color=color, fontweight="bold" if arm in ("F1 (Header)", "Always-Refuted", "F0 (Neutral)") else "normal")

    ax.invert_yaxis()
    ax.set_yticks(range(1, 9))
    ax.set_yticklabels([f"#{i}" for i in range(1, 9)])
    ax.set_xticks(xs)
    ax.set_xticklabels(metric_labels)
    ax.set_xlim(-1.05, len(metrics) - 1 + 1.15)
    ax.set_ylim(8.5, 0.5)
    ax.set_ylabel("System Rank (1 = Best)")
    ax.set_title("Metric Ranking Reversal Across Skew-Sensitive vs. Class-Balanced Criteria (8 Systems)")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_ranking_reversal.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Generated SVNCKH/fig_distribution_shift.pdf and SVNCKH/fig_ranking_reversal.pdf")


if __name__ == "__main__":
    main()
