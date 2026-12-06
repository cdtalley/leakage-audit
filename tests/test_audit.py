from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from leakage_audit import AuditConfig, Severity, audit
from leakage_audit.synthetic import LEAK_COLUMNS, make_churn_dataset


@pytest.fixture(scope="module")
def churn() -> pd.DataFrame:
    return make_churn_dataset(n=2000, seed=7)


@pytest.fixture(scope="module")
def churn_report(churn: pd.DataFrame):
    return audit(churn, AuditConfig(target="churned", cutoff_col="snapshot_date"))


def test_catches_every_planted_leak(churn_report) -> None:
    assert set(churn_report.flagged_columns(Severity.HIGH)) == set(LEAK_COLUMNS)


def test_honest_features_are_not_flagged_high(churn_report) -> None:
    honest = {"tenure_months", "contract", "monthly_charges", "support_tickets_90d", "region"}
    assert honest.isdisjoint(churn_report.flagged_columns(Severity.MEDIUM))


def test_exit_date_triggers_missingness_and_temporal_checks(churn_report) -> None:
    checks = {f.check for f in churn_report.findings if f.column == "exit_date"}
    assert {"missingness_proxy", "post_cutoff_dates", "single_feature_auc"} <= checks


def test_identifier_is_reported_not_scored(churn_report) -> None:
    ids = [f for f in churn_report.findings if f.column == "customer_id"]
    assert [f.check for f in ids] == ["identifier"]
    assert "customer_id" not in churn_report.feature_auc


def test_findings_sorted_by_severity(churn_report) -> None:
    sev = [int(f.severity) for f in churn_report.findings]
    assert sev == sorted(sev, reverse=True)


def test_global_cutoff_detects_future_dates() -> None:
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    df = pd.DataFrame(
        {
            "y": y,
            "noise": rng.normal(size=n),
            "event_date": pd.Timestamp("2025-01-01")
            + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
        }
    )
    report = audit(df, AuditConfig(target="y", cutoff="2025-06-30"))
    assert any(f.column == "event_date" and f.check == "post_cutoff_dates" for f in report.findings)
    assert "noise" not in report.flagged_columns(Severity.MEDIUM)


def test_categorical_proxy_is_caught_out_of_fold() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1000)
    status = np.where(y == 1, "closed", "active").astype(object)
    flip = rng.random(1000) < 0.03
    status[flip] = np.where(y[flip] == 1, "active", "closed")
    df = pd.DataFrame({"y": y, "status": status, "x": rng.normal(size=1000)})
    report = audit(df, AuditConfig(target="y"))
    assert report.flagged_columns(Severity.HIGH) == ["status"]


def test_pure_noise_has_no_high_findings() -> None:
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {"y": rng.integers(0, 2, 800), **{f"f{i}": rng.normal(size=800) for i in range(5)}}
    )
    report = audit(df, AuditConfig(target="y"))
    assert report.flagged_columns(Severity.MEDIUM) == []


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"target": "missing"}, KeyError),
        ({"target": "y", "cutoff_col": "d", "cutoff": "2025-01-01"}, ValueError),
    ],
)
def test_config_validation(kwargs: dict, exc: type[Exception]) -> None:
    df = pd.DataFrame({"y": [0, 1] * 10, "d": ["2025-01-01"] * 20})
    with pytest.raises(exc):
        audit(df, AuditConfig(**kwargs))


def test_non_binary_target_rejected() -> None:
    df = pd.DataFrame({"y": [0, 1, 2] * 10, "x": range(30)})
    with pytest.raises(ValueError, match="binary"):
        audit(df, AuditConfig(target="y"))


def test_report_serializes(churn_report) -> None:
    d = churn_report.to_dict()
    assert d["target"] == "churned"
    assert all(isinstance(f["severity"], str) for f in d["findings"])
    assert churn_report.to_markdown().startswith("# Leakage audit")
