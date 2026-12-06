"""Core leakage checks.

Every check answers one question about a single column, so findings stay explainable:

* ``single_feature_auc``  - can this column alone predict the target suspiciously well?
* ``missingness_proxy``   - does *whether the value is missing* predict the target?
* ``post_cutoff_dates``   - does a date column contain values after the prediction time?
* ``suspicious_name``     - does the column name look like an outcome or post-outcome event?
* ``identifier``          - is the column a near-unique ID the model could memorize?
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

DEFAULT_NAME_PATTERNS: tuple[str, ...] = (
    r"exit",
    r"churn",
    r"cancel",
    r"terminat",
    r"closed?",
    r"refund",
    r"chargeback",
    r"winback",
    r"retention_offer",
    r"outcome",
    r"resolution",
    r"final",
    r"end_date",
)


class Severity(IntEnum):
    INFO = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3

    def __str__(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class Finding:
    column: str
    check: str
    severity: Severity
    score: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = str(self.severity)
        return d


@dataclass
class AuditConfig:
    """Settings for :func:`audit`.

    ``cutoff_col`` names a per-row prediction timestamp (for example a snapshot date).
    ``cutoff`` is a single global prediction time. Use one or neither.
    """

    target: str
    cutoff_col: str | None = None
    cutoff: str | pd.Timestamp | None = None
    exclude: Sequence[str] = ()
    high_auc: float = 0.90
    medium_auc: float = 0.80
    missing_auc: float = 0.75
    post_cutoff_min_frac: float = 0.01
    id_unique_ratio: float = 0.95
    name_patterns: Sequence[str] = DEFAULT_NAME_PATTERNS
    n_splits: int = 5
    random_state: int = 0


@dataclass
class AuditReport:
    target: str
    n_rows: int
    base_rate: float
    findings: list[Finding] = field(default_factory=list)
    feature_auc: dict[str, float] = field(default_factory=dict)

    def flagged_columns(self, min_severity: Severity = Severity.HIGH) -> list[str]:
        cols = {f.column for f in self.findings if f.severity >= min_severity}
        return sorted(cols)

    def worst(self) -> Severity | None:
        return max((f.severity for f in self.findings), default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "n_rows": self.n_rows,
            "base_rate": round(self.base_rate, 4),
            "findings": [f.to_dict() for f in self.findings],
            "feature_auc": {k: round(v, 4) for k, v in self.feature_auc.items()},
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Leakage audit: target `{self.target}`",
            "",
            f"Rows: {self.n_rows:,} | positive rate: {self.base_rate:.1%} | "
            f"findings: {len(self.findings)}",
            "",
            "| Severity | Column | Check | Score | Detail |",
            "|---|---|---|---|---|",
        ]
        for f in self.findings:
            lines.append(
                f"| {f.severity} | `{f.column}` | {f.check} | {f.score:.3f} | {f.detail} |"
            )
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- helpers


def _as_datetime(s: pd.Series) -> pd.Series | None:
    """Return ``s`` as datetimes if it is (or cleanly parses as) a date column."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return None
    non_null = s.dropna()
    if non_null.empty:
        return None
    parsed = pd.to_datetime(s, errors="coerce", format="ISO8601")
    if parsed.notna().sum() >= 0.9 * len(non_null):
        return parsed
    return None


def _encode(s: pd.Series, ref: pd.Series | None) -> np.ndarray:
    """Encode one column as a 1-D float vector a shallow tree can split on.

    Missing values become a sentinel far below the observed range, so the tree can
    split on missingness itself (which is exactly how many real leaks behave).
    """
    dt = _as_datetime(s)
    if dt is not None:
        if ref is not None:
            vals = (dt - ref).dt.total_seconds().to_numpy(dtype=float) / 86400.0
        else:
            vals = dt.astype("int64").to_numpy(dtype=float) / 86400e9
            vals[dt.isna().to_numpy()] = np.nan
    elif pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
        vals = s.astype(float).to_numpy()
    else:
        # Category -> target rate. Out-of-fold safety comes from the CV in _cv_auc,
        # which re-fits the encoding on each training fold.
        return np.asarray(s.astype("string").fillna("<NA>").to_numpy(), dtype=object)
    finite = vals[np.isfinite(vals)]
    sentinel = (finite.min() - 1e6) if finite.size else -1e6
    return np.where(np.isfinite(vals), vals, sentinel)


def _cv_auc(x: np.ndarray, y: np.ndarray, cfg: AuditConfig) -> float:
    """Out-of-fold AUC of a depth-3 tree trained on a single encoded column."""
    skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state)
    oof = np.zeros(len(y), dtype=float)
    categorical = x.dtype == object
    for tr, te in skf.split(np.zeros(len(y)), y):
        if categorical:
            rates = pd.Series(y[tr]).groupby(x[tr]).mean()
            prior = float(y[tr].mean())
            xtr = pd.Series(x[tr]).map(rates).fillna(prior).to_numpy(dtype=float)
            xte = pd.Series(x[te]).map(rates).fillna(prior).to_numpy(dtype=float)
        else:
            xtr, xte = x[tr].astype(float), x[te].astype(float)
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)
        tree.fit(xtr.reshape(-1, 1), y[tr])
        oof[te] = tree.predict_proba(xte.reshape(-1, 1))[:, 1]
    auc = float(roc_auc_score(y, oof))
    return max(auc, 1.0 - auc)


# --------------------------------------------------------------------------- checks


def _check_single_feature(
    name: str, x: np.ndarray, y: np.ndarray, cfg: AuditConfig
) -> tuple[float, Finding | None]:
    auc = _cv_auc(x, y, cfg)
    if auc >= cfg.high_auc:
        sev = Severity.HIGH
    elif auc >= cfg.medium_auc:
        sev = Severity.MEDIUM
    else:
        return auc, None
    detail = f"this column alone reaches out-of-fold AUC {auc:.3f}"
    return auc, Finding(name, "single_feature_auc", sev, auc, detail)


def _check_missingness(name: str, s: pd.Series, y: np.ndarray, cfg: AuditConfig) -> Finding | None:
    miss = s.isna().to_numpy()
    if miss.all() or not miss.any():
        return None
    auc = float(roc_auc_score(y, miss.astype(float)))
    auc = max(auc, 1.0 - auc)
    if auc < cfg.missing_auc:
        return None
    rate_pos = float(miss[y == 1].mean())
    rate_neg = float(miss[y == 0].mean())
    detail = (
        f"null in {rate_pos:.1%} of positives vs {rate_neg:.1%} of negatives; "
        "missingness itself encodes the label"
    )
    return Finding(name, "missingness_proxy", Severity.HIGH, auc, detail)


def _check_post_cutoff(
    name: str, s: pd.Series, ref: pd.Series | None, cfg: AuditConfig
) -> Finding | None:
    if ref is None:
        return None
    dt = _as_datetime(s)
    if dt is None:
        return None
    valid = dt.notna() & ref.notna()
    if not valid.any():
        return None
    after = (dt > ref) & valid
    frac = float(after.sum() / valid.sum())
    if frac < cfg.post_cutoff_min_frac:
        return None
    detail = f"{frac:.1%} of non-null values fall after the prediction time"
    return Finding(name, "post_cutoff_dates", Severity.HIGH, frac, detail)


def _check_name(name: str, cfg: AuditConfig) -> Finding | None:
    for pat in cfg.name_patterns:
        if re.search(pat, name, flags=re.IGNORECASE):
            detail = (
                f"name matches outcome-like pattern /{pat}/; confirm it is known at prediction time"
            )
            return Finding(name, "suspicious_name", Severity.LOW, 1.0, detail)
    return None


def _check_identifier(name: str, s: pd.Series, cfg: AuditConfig) -> Finding | None:
    if pd.api.types.is_float_dtype(s) or _as_datetime(s) is not None:
        return None
    ratio = s.nunique(dropna=True) / max(len(s), 1)
    if ratio < cfg.id_unique_ratio:
        return None
    detail = f"{ratio:.1%} unique values; looks like an ID and should not be a feature"
    return Finding(name, "identifier", Severity.INFO, ratio, detail)


# --------------------------------------------------------------------------- entry point


def audit(df: pd.DataFrame, config: AuditConfig) -> AuditReport:
    """Run every check on every candidate feature column of ``df``."""
    if config.target not in df.columns:
        raise KeyError(f"target column {config.target!r} not in dataframe")
    if config.cutoff_col and config.cutoff is not None:
        raise ValueError("use cutoff_col or cutoff, not both")

    y_raw = df[config.target]
    if y_raw.isna().any():
        raise ValueError("target contains missing values")
    classes = sorted(y_raw.unique().tolist())
    if len(classes) != 2:
        raise ValueError(f"target must be binary, found {len(classes)} classes")
    y = (y_raw == classes[1]).to_numpy(dtype=int)

    ref: pd.Series | None = None
    if config.cutoff_col:
        parsed = _as_datetime(df[config.cutoff_col])
        if parsed is None:
            raise ValueError(f"cutoff_col {config.cutoff_col!r} is not a date column")
        ref = parsed
    elif config.cutoff is not None:
        ref = pd.Series(pd.Timestamp(config.cutoff), index=df.index)

    skip = {config.target, *(config.exclude or ())}
    if config.cutoff_col:
        skip.add(config.cutoff_col)
    features = [c for c in df.columns if c not in skip]

    report = AuditReport(target=config.target, n_rows=len(df), base_rate=float(y.mean()))
    for col in features:
        s = df[col]
        ident = _check_identifier(col, s, config)
        if ident is not None:
            report.findings.append(ident)
            continue
        auc, f = _check_single_feature(col, _encode(s, ref), y, config)
        report.feature_auc[col] = auc
        for finding in (
            f,
            _check_missingness(col, s, y, config),
            _check_post_cutoff(col, s, ref, config),
            _check_name(col, config),
        ):
            if finding is not None:
                report.findings.append(finding)

    report.findings.sort(key=lambda f: (-int(f.severity), -f.score, f.column))
    return report
