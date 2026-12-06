"""Synthetic churn data with planted leaks.

The honest signal comes from features known at the snapshot date. Four columns are
planted to mimic leaks that show up in real churn tables:

* ``exit_date``           - set only for customers who later left, dated after the snapshot
* ``account_status``      - "closed" for most churners; written by the cancellation flow
* ``winback_offers_sent`` - retention offers that are only sent after a cancel request
* ``last_invoice_date``   - billing keeps running for retained customers past the snapshot

All data is synthetic. No real customer records are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEAK_COLUMNS: tuple[str, ...] = (
    "exit_date",
    "account_status",
    "winback_offers_sent",
    "last_invoice_date",
)


def make_churn_dataset(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    month_ends = pd.date_range("2025-01-31", periods=6, freq="ME")
    snapshot = pd.Series(rng.choice(month_ends.to_numpy(), size=n))

    tenure = rng.gamma(shape=2.0, scale=14.0, size=n).round().clip(1, 120)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], size=n, p=[0.55, 0.28, 0.17])
    monthly = rng.normal(68, 22, size=n).clip(15, 160).round(2)
    tickets = rng.poisson(1.1, size=n)
    last_login = rng.exponential(9.0, size=n).round().clip(0, 120)
    autopay = rng.random(n) < 0.6
    region = rng.choice(["northeast", "south", "midwest", "west"], size=n)

    logit = (
        -1.1
        - 0.05 * tenure
        + 0.012 * (monthly - 68)
        + 0.45 * tickets
        + 0.06 * last_login
        - 0.55 * autopay
        + np.select(
            [contract == "month-to-month", contract == "one-year"], [0.9, -0.2], default=-1.0
        )
        + rng.normal(0, 0.5, size=n)
    )
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))

    exit_days = rng.integers(1, 91, size=n)
    exit_date = snapshot + pd.to_timedelta(exit_days, unit="D")
    exit_date = exit_date.where(churned)

    status = np.full(n, "active", dtype=object)
    status[churned & (rng.random(n) < 0.92)] = "closed"
    status[~churned & (rng.random(n) < 0.015)] = "closed"
    status[~churned & (rng.random(n) < 0.05)] = "past_due"

    winback = np.where(churned, rng.poisson(2.2, size=n), rng.poisson(0.08, size=n))

    invoice_offset = np.where(churned, -rng.integers(1, 45, size=n), rng.integers(1, 31, size=n))
    last_invoice = snapshot + pd.to_timedelta(invoice_offset, unit="D")

    df = pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in range(n)],
            "snapshot_date": snapshot.dt.strftime("%Y-%m-%d"),
            "tenure_months": tenure.astype(int),
            "contract": contract,
            "monthly_charges": monthly,
            "support_tickets_90d": tickets,
            "days_since_last_login": last_login.astype(int),
            "autopay": autopay,
            "region": region,
            "exit_date": exit_date.dt.strftime("%Y-%m-%d"),
            "account_status": status,
            "winback_offers_sent": winback,
            "last_invoice_date": last_invoice.dt.strftime("%Y-%m-%d"),
            "churned": churned.astype(int),
        }
    )
    return df
