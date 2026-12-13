# leakage-audit

**[Live demo: https://leakage-audit-eight.vercel.app](https://leakage-audit-eight.vercel.app)** (results from this repo's committed synthetic-data run)

[![Live demo page: top of the page, desktop](docs/demo-screenshot.png)](https://leakage-audit-eight.vercel.app)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Find target leakage, temporal leakage and post-outcome features in tabular ML data before they inflate your metrics.**

A model that scores 0.99 AUC in a notebook and falls apart in production usually is not broken. Its features are. `leakage-audit` is a library and CLI that scans a dataset column by column and tells you which features could not have been known at prediction time, with a plain-English reason for each one.

It grew out of a real incident: an inherited churn model whose best feature was an `exit_date` column that only exists *after* a customer leaves. The write-up is here: [The Model Wasn't Broken. The Features Were.](https://medium.com/@cdraket/the-model-wasnt-broken-the-features-were-ee15ec1ce485)

![AUC before and after removing leaked columns](docs/auc_drop.png)

## In plain language

A prediction model can look nearly perfect in testing because one of its inputs secretly contains the answer, such as a cancellation date in a model that predicts cancellations. This project scans a dataset column by column and flags inputs that could not have been known at prediction time, with a reason for each. On a synthetic dataset with four planted leaks it caught all four, raised no false alarms on the seven honest columns, and the model's score dropped from a fake 1.000 to an honest 0.754. Catching this early keeps a team from shipping a model that fails in its first week of real use.

## Production context

This project grew out of a higher-education client engagement (PrismBase AI) where Drake Talley inherited a churn model stalled on a "not enough data" verdict. The best feature was an `exit_date` column that only exists after a customer leaves. Removing the leak and rebuilding prediction-time features gave a **0.81 test AUC** the team could defend.

That result is from client work, not from this repository, and no client code or data is included. Everything in [Results](#results-synthetic-data) below comes from running this code on synthetic data.

## Design decisions

- Each column is scored by a depth-3 tree with out-of-fold predictions, so a high-cardinality column cannot memorize its way to a high AUC (`single_feature_auc` in the methodology below).
- Near-unique identifiers are reported as info and left out of AUC scoring. A name that looks like an outcome is low severity and does not fail `--fail-on high` by itself.
- Only high findings fail the gate. A strong but legitimate feature stays a review item at medium. Thresholds live on `AuditConfig`.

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

## Methodology

The audit runs five independent checks on every candidate feature. Each check looks at one column and answers one question, so every finding comes with a reason a reviewer can verify by hand.

| Check | How it is detected | Threshold | Severity |
|---|---|---|---|
| `single_feature_auc` | Train a depth-3 decision tree (min 20 rows per leaf) on that column alone with 5-fold stratified CV and score the out-of-fold predictions with ROC AUC. Report `max(AUC, 1 - AUC)` so inverse proxies count too. | >= 0.90 high, >= 0.80 medium | high / medium |
| `missingness_proxy` | Use the null indicator of the column as a score and compute its AUC against the target. | AUC >= 0.75 | high |
| `post_cutoff_dates` | Parse the column as dates and compare each value with the prediction time, either a per-row `--cutoff-col` or a global `--cutoff`. | >= 1% of non-null values in the future | high |
| `suspicious_name` | Regex match on outcome-like names (`exit`, `churn`, `cancel`, `terminat`, `closed`, `refund`, `chargeback`, `winback`, `retention_offer`, `outcome`, `resolution`, `final`, `end_date`). | any match | low |
| `identifier` | Ratio of unique values to rows for non-float, non-date columns. | >= 95% unique | info |

**Encoding.** Numeric and boolean columns are used as is. Date columns become *days relative to the prediction time* when a cutoff is given, which is what lets a tree split on "this happened after the snapshot". Categorical columns are target-encoded *inside each training fold*, so the encoding never sees the rows it is scored on and the check cannot leak itself. Missing values become a sentinel below the observed range, so the tree can split on missingness directly.

**False-positive handling.**

- Out-of-fold scoring with a shallow, regularized tree stops a high-cardinality column from memorizing its way to a high AUC.
- Near-unique ID columns are reported as `info` and excluded from AUC scoring instead of being flagged as leaks.
- Name matches are `low` severity on purpose: a column called `final_score` might be fine. They prompt a check rather than block a build.
- A strong single-feature AUC can be a legitimately strong feature, so medium findings are review items. Only high findings fail the `--fail-on high` gate.
- On the demo data, all 7 honest features score between 0.501 and 0.667 single-feature AUC, well below the 0.80 medium threshold, and none are flagged. On pure Gaussian noise the test suite asserts zero medium or high findings.
- Every threshold is a field on `AuditConfig`, so teams can tune them to their data.

## Example findings format

Each finding is a flat record. In Python it is a frozen `Finding` dataclass; with `--json` it is written as:

```json
{
  "target": "churned",
  "n_rows": 6000,
  "base_rate": 0.2503,
  "findings": [
    {
      "column": "exit_date",
      "check": "single_feature_auc",
      "severity": "high",
      "score": 1.0,
      "detail": "this column alone reaches out-of-fold AUC 1.000"
    }
  ],
  "feature_auc": { "tenure_months": 0.6668, "region": 0.5013, "exit_date": 1.0 }
}
```

| Field | Type | Meaning |
|---|---|---|
| `column` | string | Column the finding is about |
| `check` | string | One of the five checks above |
| `severity` | `info` / `low` / `medium` / `high` | Findings are sorted by severity, then score |
| `score` | float | AUC for AUC checks, fraction for `post_cutoff_dates`, unique ratio for `identifier`, 1.0 for name matches |
| `detail` | string | Human-readable reason |

The markdown renderer (`AuditReport.to_markdown()`, and the default CLI output) turns the same records into a table. A full real example is in [`examples/sample_report.md`](examples/sample_report.md), with the matching JSON in [`examples/sample_findings.json`](examples/sample_findings.json). Both are produced by running the CLI on the synthetic dataset with `python examples/make_sample_report.py`.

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

Numbers were generated on Python 3.12 with scikit-learn 1.9.1. Library versions can move the honest AUC in the third decimal (a clean run on Python 3.10 gave 0.752); the leak detection results are identical.

The 0.754 is the number you could actually defend in front of stakeholders. Every point above it was the model reading the answer key.

![Single-feature AUC per column](docs/single_feature_auc.png)

The full findings table from the demo is in [`docs/audit_report.md`](docs/audit_report.md), and a sample CLI report is in [`examples/sample_report.md`](examples/sample_report.md).

## Architecture

```mermaid
flowchart LR
    D[Tabular dataset<br/>and target column] --> C[Five per-column checks<br/>single-feature AUC, missingness proxy,<br/>post-cutoff dates, suspicious name, identifier]
    X[Prediction cutoff<br/>global or per row] --> C
    C --> F[Findings<br/>severity and a reason per column]
    F --> R[Report<br/>text and JSON]
    F --> G[CLI gate<br/>exit 1 on any high finding]
    F --> E[Staged-removal experiment<br/>holdout AUC before and after]
```

## Quickstart

```bash
git clone https://github.com/cdtalley/leakage-audit.git
cd leakage-audit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make demo        # or: python -m leakage_audit demo --out docs
make sample      # regenerate examples/sample_report.md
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
├── examples/          # sample CLI report + JSON and the script that regenerates them
├── docs/              # generated charts, report and results.json
├── Makefile
└── pyproject.toml
```

## Development

```bash
make test    # pytest
make lint    # ruff check + ruff format --check
```

The test suite has 17 tests covering every check, the CLI gate and the demo artifacts.

## Limitations

- Binary targets only for now. Regression and multiclass are natural next steps.
- Single-column checks will not catch a leak that only appears when two columns are combined. Pair this with a time-based validation split.
- A high single-feature AUC can be a legitimately strong feature. The tool flags it; a human confirms it.

## License

MIT. Built by [Drake Talley](https://github.com/cdtalley).
