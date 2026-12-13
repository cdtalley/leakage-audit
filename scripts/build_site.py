"""Build the static demo page for leakage-audit into site/.

Reads the committed output of `make demo` (docs/results.json, docs/audit_report.md and the
two charts in docs/). Standard library only, so it runs in a plain Vercel build container
with no install step.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from site_lib import (chart_card, code, fig_img, flow, hbar, page, section, stats, table, write_site)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "docs/results.json").read_text())
ST = {s["stage"]: s for s in R["stages"]}
planted, caught, fps = R["planted_leaks"], R["planted_leaks_caught"], R["false_positives"]
auc = R["single_feature_auc"]
honest = {k: v for k, v in auc.items() if k not in planted}

hero = stats(
    [
        (f'{ST["all columns"]["test_auc"]:.3f}', "holdout AUC with every column, leaks included"),
        (f'{ST["drop all flagged (honest)"]["test_auc"]:.3f}', "holdout AUC after dropping what the audit flagged high"),
        (f"{len(caught)} of {len(planted)}", "planted leaks caught at high severity"),
        (f"{len(fps)}", f"false positives across the {len(honest)} honest features"),
    ]
)

arch = flow(
    nodes={
        "data": ("Tabular dataset", "features + target", 0, 0),
        "checks": ("Five per-column checks", "one question each, with a reason", 1, 0),
        "report": ("Findings", "severity, score, plain-English detail", 2, 0),
        "gate": ("CI gate", "--fail-on high exits non-zero", 2, 1),
        "clean": ("Drop flagged columns", "retrain and report the honest AUC", 1, 1),
    },
    edges=[("data", "checks", None), ("checks", "report", None), ("report", "gate", None), ("report", "clean", None)],
    mobile_order=["data", "checks", "report", "gate", "clean"],
)

stage_svg = hbar(
    [
        ("all 11 columns", ST["all columns"]["test_auc"], "#e0707a"),
        ("drop exit_date only", ST["drop exit_date only"]["test_auc"], "#e0707a"),
        ("drop all flagged (7 left)", ST["drop all flagged (honest)"]["test_auc"], "#6d9bff"),
    ],
    vmax=1.0,
    title="Holdout AUC by stage",
    fmt="{:.3f}",
    label_w=200,
)
order = sorted(auc, key=lambda k: -auc[k])
feat_svg = hbar(
    [(k, auc[k], "#e0707a" if k in planted else "#6d9bff") for k in order],
    vmax=1.0,
    title="Single-feature out-of-fold AUC per column",
    fmt="{:.3f}",
    label_w=200,
)

rep = (ROOT / "docs/audit_report.md").read_text().splitlines()
find_rows = []
for ln in rep:
    c = [x.strip() for x in ln.strip().strip("|").split("|")]
    if len(c) == 5 and c[0] in ("high", "medium", "low", "info"):
        find_rows.append([c[0], c[1].replace("`", ""), c[2].replace("_", "_"), c[3], c[4]])
find_tbl = table(["Severity", "Column", "Check", "Score", "Detail"], [[a, f"<code>{b}</code>", f"<code>{c}</code>", d, e] for a, b, c, d, e in find_rows], numeric=(3,))

checks_tbl = table(
    ["Check", "How it is detected", "Threshold"],
    [
        ["<code>single_feature_auc</code>", "Depth-3 decision tree on the column alone, 5-fold stratified CV, out-of-fold ROC AUC reported as max(AUC, 1 - AUC)", "&gt;= 0.90 high, &gt;= 0.80 medium"],
        ["<code>missingness_proxy</code>", "AUC of the column's null indicator against the target", "AUC &gt;= 0.75"],
        ["<code>post_cutoff_dates</code>", "Date values compared with the prediction time", "&gt;= 1% of values in the future"],
        ["<code>suspicious_name</code>", "Regex on outcome-like names such as exit, cancel, refund, winback", "any match (low severity)"],
        ["<code>identifier</code>", "Ratio of unique values to rows", "&gt;= 95% unique (info)"],
    ],
)

body = ""
body += section("plain", "In plain language", "<p>A prediction model can look nearly perfect in testing because one of its inputs secretly contains the answer, such as a cancellation date in a model that predicts cancellations. This project scans a dataset column by column and flags inputs that could not have been known at prediction time, with a reason for each. On a synthetic dataset with four planted leaks it caught all four, raised no false alarms on the seven honest columns, and the model's score dropped from a fake 1.000 to an honest 0.754. Catching this early keeps a team from shipping a model that fails in its first week of real use.</p>")
body += section(
    "what",
    "What it does",
    "<p>A model that scores 0.99 AUC in a notebook and falls apart in production usually is not broken; its features are. <code>leakage-audit</code> is a library and CLI that scans a dataset column by column and reports which features "
    "could not have been known at prediction time, with a plain-English reason for each.</p>"
    "<p>It grew out of a real incident: an inherited churn model whose best feature was an <code>exit_date</code> column that only exists after a customer leaves. "
    'Write-up: <a href="https://medium.com/@cdraket/the-model-wasnt-broken-the-features-were-ee15ec1ce485">The Model Wasn\'t Broken. The Features Were.</a></p>',
)
body += section(
    "arch",
    "Architecture",
    arch
    + "<h3>The five checks</h3>"
    + checks_tbl
    + "<p>Categorical columns are target-encoded inside each training fold so the check cannot leak itself. Near-unique ID columns are reported as info and excluded from scoring. Only high findings fail the gate; medium findings are review items.</p>",
)
body += section(
    "results",
    "Results",
    hero
    + f'<p>The demo generates {R["rows"]:,} synthetic customers ({R["churn_rate"]:.1%} churn) with an honest signal from tenure, contract, tickets, login recency and autopay, then plants four leaks: '
    + ", ".join(f"<code>{p}</code>" for p in planted)
    + ". The same gradient-boosted model is trained on the same split at each stage.</p>"
    + chart_card(
        "Holdout AUC by stage",
        stage_svg,
        f'The {ST["drop all flagged (honest)"]["test_auc"]:.3f} is the number you could defend to stakeholders. Every point above it was the model reading the answer key.',
    )
    + chart_card(
        "Single-feature AUC per column (red: planted leaks)",
        feat_svg,
        f"All {len(honest)} honest features land between {min(honest.values()):.3f} and {max(honest.values()):.3f}, below the 0.80 medium threshold, and none is flagged.",
    )
    + fig_img(
        "img/auc_drop.png",
        "AUC before and after removing leaked columns",
        "Same staged holdout AUC as the bar chart above, from the committed demo run.",
    )
    + fig_img(
        "img/single_feature_auc.png",
        "Single-feature AUC per column",
        "Per-column out-of-fold AUC with the high-risk threshold marked.",
    )
    + "<h3>Findings from the demo run</h3>"
    + find_tbl
    + "<p>Dropping only <code>exit_date</code> changes nothing (1.000): three other planted leaks carry the same information, which is why the audit checks every column rather than the obvious one.</p>",
    "A synthetic customer dataset with planted leaks, seed 42. Detection here tests the audit on data where the answer is known; it is not a claim about your dataset.",
    synthetic=True,
)
body += section(
    "run",
    "Run it",
    code(
        "git clone https://github.com/cdtalley/leakage-audit.git\n"
        "cd leakage-audit\n"
        "python -m venv .venv && source .venv/bin/activate\n"
        'pip install -e ".[dev]"\n\n'
        "make demo      # regenerates docs/results.json, charts and the audit report\n"
        "leakage-audit scan features.csv --target churned --cutoff-col snapshot_date --fail-on high"
    )
    + '<p>Companion repo: <a href="https://github.com/cdtalley/pit-feature-store">pit-feature-store</a> is the prevention half: it builds the training set so these columns cannot get in.</p>',
)

html_text = page(
    repo="leakage-audit",
    title="leakage-audit: find target leakage before it inflates your metrics",
    tagline="Find the columns your model could not have known at prediction time.",
    lede="A library and CLI that audits tabular ML data for target, temporal and post-outcome leakage, with a reason for every finding. Results below come from the repo's demo on a synthetic churn dataset with four planted leaks.",
    sections=body,
    desc="Audit tabular ML data for target leakage, temporal leakage and post-outcome features. Synthetic-data demo by Drake Talley.",
    kicker="leakage-audit / live demo",
)
write_site(ROOT / "site", html_text, copy=[ROOT / "docs/auc_drop.png", ROOT / "docs/single_feature_auc.png"])
print("wrote site/index.html", len(html_text), "bytes")
