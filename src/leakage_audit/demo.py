"""End-to-end demo: plant leaks, catch them, and measure the honest AUC."""

from __future__ import annotations

import json
from pathlib import Path

from leakage_audit.audit import AuditConfig, Severity, audit
from leakage_audit.modeling import staged_removal
from leakage_audit.plots import plot_auc_stages, plot_feature_auc
from leakage_audit.synthetic import LEAK_COLUMNS, make_churn_dataset

TARGET = "churned"
CUTOFF = "snapshot_date"


def run_demo(out_dir: str | Path = "docs", n: int = 6000, seed: int = 42) -> dict[str, object]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = make_churn_dataset(n=n, seed=seed)
    report = audit(df, AuditConfig(target=TARGET, cutoff_col=CUTOFF))
    flagged = report.flagged_columns(Severity.HIGH)

    base = [c for c in df.columns if c not in {TARGET, CUTOFF, "customer_id"}]
    results = staged_removal(
        df,
        TARGET,
        CUTOFF,
        base,
        stages=[
            ("drop exit_date only", ["exit_date"]),
            ("drop all flagged (honest)", flagged),
        ],
        seed=seed,
    )

    plot_auc_stages(results, out / "auc_drop.png")
    plot_feature_auc(report, out / "single_feature_auc.png")
    (out / "audit_report.md").write_text(report.to_markdown())

    summary: dict[str, object] = {
        "rows": len(df),
        "churn_rate": round(report.base_rate, 4),
        "planted_leaks": list(LEAK_COLUMNS),
        "flagged_high": flagged,
        "planted_leaks_caught": sorted(set(LEAK_COLUMNS) & set(flagged)),
        "false_positives": sorted(set(flagged) - set(LEAK_COLUMNS)),
        "stages": [
            {"stage": r.name, "n_features": r.n_features, "test_auc": round(r.test_auc, 4)}
            for r in results
        ],
        "single_feature_auc": {k: round(v, 3) for k, v in report.feature_auc.items()},
        "seed": seed,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
