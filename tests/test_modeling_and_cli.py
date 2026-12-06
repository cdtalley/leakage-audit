from __future__ import annotations

import json
from pathlib import Path

from leakage_audit.cli import main
from leakage_audit.modeling import holdout_auc, prepare_features
from leakage_audit.synthetic import LEAK_COLUMNS, make_churn_dataset


def test_prepare_features_converts_dates_relative_to_snapshot() -> None:
    df = make_churn_dataset(n=200, seed=3)
    x = prepare_features(df, ["exit_date", "tenure_months", "contract"], "snapshot_date")
    assert "exit_date_days_from_snapshot" in x.columns
    assert (x["exit_date_days_from_snapshot"].dropna() > 0).all()
    assert any(c.startswith("contract_") for c in x.columns)


def test_leaks_inflate_auc_and_removal_drops_it() -> None:
    df = make_churn_dataset(n=3000, seed=11)
    base = [c for c in df.columns if c not in {"churned", "snapshot_date", "customer_id"}]
    leaky = holdout_auc(df, "churned", base, "snapshot_date")
    honest = holdout_auc(df, "churned", [c for c in base if c not in LEAK_COLUMNS], "snapshot_date")
    assert leaky > 0.99
    assert 0.6 < honest < 0.9


def test_cli_scan_fail_on_gate(tmp_path: Path) -> None:
    csv = tmp_path / "churn.csv"
    make_churn_dataset(n=800, seed=5).to_csv(csv, index=False)
    out = tmp_path / "findings.json"
    code = main(
        [
            "scan",
            str(csv),
            "--target",
            "churned",
            "--cutoff-col",
            "snapshot_date",
            "--json",
            str(out),
            "--fail-on",
            "high",
        ]
    )
    assert code == 1
    assert json.loads(out.read_text())["findings"]


def test_cli_scan_passes_clean_data(tmp_path: Path) -> None:
    df = make_churn_dataset(n=800, seed=5).drop(columns=[*LEAK_COLUMNS, "customer_id"])
    csv = tmp_path / "clean.csv"
    df.to_csv(csv, index=False)
    assert (
        main(
            [
                "scan",
                str(csv),
                "--target",
                "churned",
                "--cutoff-col",
                "snapshot_date",
                "--fail-on",
                "high",
            ]
        )
        == 0
    )


def test_demo_writes_artifacts(tmp_path: Path) -> None:
    summary = main(["demo", "--out", str(tmp_path), "--n", "1500"])
    assert summary == 0
    for name in ("auc_drop.png", "single_feature_auc.png", "audit_report.md", "results.json"):
        assert (tmp_path / name).exists()
    results = json.loads((tmp_path / "results.json").read_text())
    assert results["false_positives"] == []
