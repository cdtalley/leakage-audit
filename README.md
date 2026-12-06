# leakage-audit

[![CI](https://github.com/cdtalley/leakage-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/cdtalley/leakage-audit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Find target leakage, temporal leakage and post-outcome features in tabular ML data before they inflate your metrics.**

A model that scores 0.99 AUC in a notebook and falls apart in production usually is not broken. Its features are. `leakage-audit` is a small library and CLI that scans a dataset column by column and tells you which features could not have been known at prediction time, with a plain-English reason for each one.

It grew out of a real incident: an inherited churn model whose best feature was an `exit_date` column that only exists *after* a customer leaves. The write-up is here: [The Model Wasn't Broken. The Features Were.](https://medium.com/@cdraket/the-model-wasnt-broken-the-features-were-ee15ec1ce485)

![AUC before and after removing leaked columns](docs/auc_drop.png)

---

## The problem

Leakage hides in ordinary-looking columns:

| Leak pattern | Example | Why it fools you |
|---|---|---|
| Post-outcome event | `exit_date`, `refund_date` | Only populated after the label happens |
| Missingness proxy | `exit_date` is null for every retained customer | The *null itself* is the label |
| Process side effect | `account_status = "closed"`, `winback_offers_sent` | Written by the cancellation workflow |
| Future timestamp | `last_invoice_date` after the snapshot date | Billing kept running for customers who stayed |
| Identifier | `customer_id` | Lets a model memorize rows |

Dropping the one column you already suspect is rarely enough. In the demo below, removing `exit_date` alone leaves the AUC at 1.000, because three other columns carry the same information.

## Approach

Each check looks at one column and answers one question, so every finding is explainable:

| Check | Question | Severity |
|---|---|---|
| `single_feature_auc` | Can this column *alone* predict the target? Out-of-fold AUC of a depth-3 tree, with categorical target encoding fit inside each fold so the check cannot leak itself. | high at >= 0.90, medium at >= 0.80 |
| `missingness_proxy` | Does *whether the value is null* predict the target? | high at AUC >= 0.75 |
| `post_cutoff_dates` | Does a date column hold values after the prediction time (a per-row `--cutoff-col` or a global `--cutoff`)? | high at >= 1% of rows |
| `suspicious_name` | Does the name look like an outcome (`exit`, `cancel`, `refund`, `winback`, ...)? | low (a prompt to confirm, not a verdict) |
| `identifier` | Is the column a near-unique ID? | info, and excluded from scoring |

Dates are scored as *days relative to the prediction time*, which is what lets the tool see that a value sits in the future. Missing values are encoded as a sentinel the tree can split on, because "missing" is often the leak.

## Results (synthetic data)

The demo generates **6,000 synthetic customers** (no real records) with an honest churn signal from tenure, contract, tickets, login recency and autopay, then plants four leaks. The same `HistGradientBoostingClassifier` is trained on the same stratified 75/25 split at each stage. Every number below is produced by `make demo` with seed 42 and saved to [`docs/results.json`](docs/results.json).

| Stage | Features | Holdout AUC |
|---|---:|---:|
| All columns | 11 | 1.000 |
| Drop `exit_date` only | 10 | 1.000 |
| **Drop everything `leakage-audit` flagged high** | **7** | **0.754** |

| Planted leaks | Caught (high) | False positives on honest features |
|---:|---:|---:|
| 4 | 4 | 0 |

The 0.754 is the number you could actually defend in front of stakeholders. Every point above it was the model reading the answer key.

![Single-feature AUC per column](docs/single_feature_auc.png)

The full findings table is in [`docs/audit_report.md`](docs/audit_report.md).

## Quickstart

```bash
git clone https://github.com/cdtalley/leakage-audit.git
cd leakage-audit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make demo        # or: python -m leakage_audit demo --out docs
```

Scan your own data:

```bash
leakage-audit scan data/churn.csv --target churned --cutoff-col snapshot_date
leakage-audit scan events.parquet --target fraud --cutoff 2025-06-30 --json findings.json
```

Use it as a CI gate so a leaky feature cannot reach training:

```bash
leakage-audit scan features.csv --target churned --cutoff-col snapshot_date --fail-on high
# exits 1 if any high-severity finding exists
```

Or from Python:

```python
import pandas as pd
from leakage_audit import AuditConfig, Severity, audit

df = pd.read_csv("churn.csv")
report = audit(df, AuditConfig(target="churned", cutoff_col="snapshot_date"))
print(report.to_markdown())
safe_features = [c for c in df.columns if c not in report.flagged_columns(Severity.HIGH)]
```

## Project structure

```
leakage-audit/
├── src/leakage_audit/
│   ├── audit.py       # checks, Finding / AuditReport, audit() entry point
│   ├── synthetic.py   # synthetic churn generator with planted leaks
│   ├── modeling.py    # feature prep and staged-removal AUC experiment
│   ├── plots.py       # matplotlib charts
│   ├── demo.py        # end-to-end demo that writes docs/
│   └── cli.py         # `leakage-audit scan` and `leakage-audit demo`
├── tests/             # pytest suite (checks, CLI gate, demo artifacts)
├── docs/              # generated charts, report and results.json
├── .github/workflows/ci.yml
├── Makefile
└── pyproject.toml
```

## Development

```bash
make test    # pytest
make lint    # ruff check + ruff format --check
```

CI runs lint, tests and a demo smoke run on Python 3.10 and 3.12.

## Limitations

- Binary targets only for now. Regression and multiclass are natural next steps.
- Single-column checks will not catch a leak that only appears when two columns are combined. Pair this with a time-based validation split.
- A high single-feature AUC can be a legitimately strong feature. The tool flags it; a human confirms it.

## License

MIT. Built by [Drake Talley](https://github.com/cdtalley).
