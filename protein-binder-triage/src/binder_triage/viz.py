"""Portfolio plots: the attrition funnel, metric distributions, and the
interface-PAE vs pLDDT scatter every binder design review lives on.

Optional: imported lazily by the pipeline so the core runs without matplotlib.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PASS = "#2a9d8f"
FAIL = "#e76f51"
ACCENT = "#264653"
GRID = "#d9d9d9"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def make_plots(annotated, funnel, thr, outdir):
    outdir = Path(outdir)
    _funnel_plot(funnel, outdir / "funnel.png")
    _distributions(annotated, thr, outdir / "distributions.png")
    _scatter(annotated, thr, outdir / "interface_scatter.png")


def _funnel_plot(funnel, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    stages = funnel["stage"].tolist()
    counts = funnel["n_pass"].tolist()
    ax.barh(range(len(stages)), counts, color=ACCENT)
    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels(stages)
    ax.invert_yaxis()
    for i, c in enumerate(counts):
        ax.text(c, i, f" {c:,}", va="center", fontsize=9, color=ACCENT)
    ax.set_xlabel("designs surviving")
    ax.set_title("Triage attrition funnel")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _distributions(df, thr, path):
    specs = [("plddt", thr.min_plddt, "mean pLDDT", "min"),
             ("ipae", thr.max_ipae, "interface PAE (A)", "max"),
             ("iptm", thr.min_iptm, "ipTM", "min"),
             ("rmsd", thr.max_rmsd, "backbone Ca-RMSD (A)", "max")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, (col, cut, label, kind) in zip(axes.ravel(), specs):
        if "passed" in df:
            ax.hist(df.loc[df["passed"], col], bins=30, color=PASS, alpha=0.85, label="passed")
            ax.hist(df.loc[~df["passed"], col], bins=30, color=FAIL, alpha=0.5, label="failed")
        else:
            ax.hist(df[col], bins=30, color=ACCENT, alpha=0.8)
        ax.axvline(cut, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(label)
        ax.set_ylabel("designs")
        _style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Metric distributions (dashed = threshold)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _scatter(df, thr, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    passed = df["passed"] if "passed" in df else None
    if passed is not None:
        ax.scatter(df.loc[~passed, "ipae"], df.loc[~passed, "plddt"],
                   s=18, color=FAIL, alpha=0.5, label="failed")
        ax.scatter(df.loc[passed, "ipae"], df.loc[passed, "plddt"],
                   s=28, color=PASS, alpha=0.9, edgecolor="white",
                   linewidth=0.4, label="passed")
    else:
        ax.scatter(df["ipae"], df["plddt"], s=18, color=ACCENT, alpha=0.6)
    ax.axhline(thr.min_plddt, color="black", linestyle="--", linewidth=1)
    ax.axvline(thr.max_ipae, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("interface PAE (A)  -  lower is better")
    ax.set_ylabel("mean pLDDT  -  higher is better")
    ax.set_title("The binder plot: confidence vs interface error")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
