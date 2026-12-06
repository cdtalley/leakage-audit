"""Train the same model on different feature sets so leakage shows up as an AUC gap."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def prepare_features(df: pd.DataFrame, columns: Sequence[str], cutoff_col: str) -> pd.DataFrame:
    """Turn raw columns into model inputs. Dates become days relative to ``cutoff_col``."""
    ref = pd.to_datetime(df[cutoff_col], format="ISO8601")
    out: dict[str, pd.Series] = {}
    cats: list[str] = []
    for col in columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            out[col] = s.astype(float)
            continue
        parsed = pd.to_datetime(s, errors="coerce", format="ISO8601")
        if parsed.notna().sum() >= 0.9 * s.notna().sum() and s.notna().any():
            out[f"{col}_days_from_snapshot"] = (parsed - ref).dt.days.astype(float)
        else:
            cats.append(col)
    frame = pd.DataFrame(out, index=df.index)
    if cats:
        dummies = pd.get_dummies(df[cats].astype("string").fillna("<NA>"), dtype=float)
        frame = pd.concat([frame, dummies], axis=1)
    return frame


@dataclass(frozen=True)
class StageResult:
    name: str
    n_features: int
    test_auc: float


def holdout_auc(
    df: pd.DataFrame,
    target: str,
    columns: Sequence[str],
    cutoff_col: str,
    seed: int = 42,
) -> float:
    x = prepare_features(df, columns, cutoff_col)
    y = df[target].to_numpy()
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=seed)
    model.fit(xtr, ytr)
    return float(roc_auc_score(yte, model.predict_proba(xte)[:, 1]))


def staged_removal(
    df: pd.DataFrame,
    target: str,
    cutoff_col: str,
    base_columns: Sequence[str],
    stages: Sequence[tuple[str, Sequence[str]]],
    seed: int = 42,
) -> list[StageResult]:
    """Remove columns cumulatively, stage by stage, and record holdout AUC after each."""
    cols = list(base_columns)
    results = [
        StageResult("all columns", len(cols), holdout_auc(df, target, cols, cutoff_col, seed))
    ]
    for name, drop in stages:
        cols = [c for c in cols if c not in set(drop)]
        auc = holdout_auc(df, target, cols, cutoff_col, seed)
        results.append(StageResult(name, len(cols), auc))
    return results


__all__ = ["StageResult", "holdout_auc", "prepare_features", "staged_removal"]
