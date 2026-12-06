"""Matplotlib charts for the demo."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from leakage_audit.audit import AuditReport, Severity
from leakage_audit.modeling import StageResult

_SEV_COLOR = {
    Severity.HIGH: "#d1495b",
    Severity.MEDIUM: "#edae49",
    Severity.LOW: "#66a182",
    Severity.INFO: "#8d99ae",
}


def plot_auc_stages(results: Sequence[StageResult], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    names = [r.name for r in results]
    aucs = [r.test_auc for r in results]
    colors = ["#d1495b"] * (len(results) - 1) + ["#00798c"]
    bars = ax.barh(names[::-1], aucs[::-1], color=colors[::-1])
    for bar, auc in zip(bars, aucs[::-1], strict=True):
        ax.text(auc + 0.005, bar.get_y() + bar.get_height() / 2, f"{auc:.3f}", va="center")
    ax.set_xlim(0.5, 1.04)
    ax.set_xlabel("Holdout ROC AUC (same model, same split)")
    ax.set_title("Removing leaked columns: the honest AUC is the last bar")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_feature_auc(report: AuditReport, path: Path) -> None:
    worst: dict[str, Severity] = {}
    for f in report.findings:
        if f.check != "suspicious_name":
            worst[f.column] = max(worst.get(f.column, Severity.INFO), f.severity)
    items = sorted(report.feature_auc.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    cols = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = [_SEV_COLOR.get(worst.get(c, Severity.INFO), "#8d99ae") for c in cols]
    ax.barh(cols, vals, color=colors)
    ax.axvline(0.9, color="#d1495b", ls="--", lw=1)
    ax.text(0.902, -0.6, "high-risk threshold", color="#d1495b", fontsize=8)
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("Out-of-fold AUC using only this column")
    ax.set_title("Single-feature predictive power (red = flagged high severity)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
