"""
Turns months of history into the numbers that a model can use.

Training, scoring from a file, and the web service all come through here. That way a customer looks the same everywhere.
Every number for a month is made of that month and earlier ones only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["customer", "month", "plan", "contract", "tenure", "price", "gb", "outage_hours", "calls", "late_payment"]
NUMBERS = ["tenure", "price", "gb", "outage_hours", "calls", "late_payment"]

FEATURES = {
    "tenure": "months as a customer",
    "monthly_contract": "can leave any month",
    "price": "price per month",
    "price_rise": "price rise in the last 3 months, %",
    "gb": "GB a month lately",
    "use_change": "change in use against before, %",
    "outage_hours": "hours of outages in 3 months",
    "calls": "calls to support in 2 months",
    "late_payments": "late payments in 3 months",
    "calls_with_outages": "calls while there were outages",
}
WINDOW = 6
"""No feature looks further back than this many months."""


class BadData(Exception):
    """The table isn't what it should be. The message says how."""


def check(months: pd.DataFrame) -> pd.DataFrame:
    """Looks a table over before anything is worked out from it, and puts it in order."""
    missing = [c for c in COLUMNS if c not in months.columns]
    if missing:
        raise BadData(f"these columns are missing: {', '.join(missing)}")
    if months.empty:
        raise BadData("there are no rows")
    t = months[COLUMNS].copy()
    t["month"] = t["month"].astype(str)
    if not t["month"].str.fullmatch(r"\d{4}-(0[1-9]|1[0-2])").all():
        raise BadData("months have to look like 2026-09")
    for c in NUMBERS:
        t[c] = pd.to_numeric(t[c], errors="coerce").astype(float)
        wrong = ~np.isfinite(t[c]) | (t[c] < 0)
        if wrong.any():
            raise BadData(
                f'"{c}" is empty, negative or not a number in {int(wrong.sum())} rows, first for customer {t["customer"][wrong].iloc[0]}'
            )
    if not t["contract"].isin(["monthly", "yearly"]).all():
        raise BadData('"contract" has to be monthly or yearly')
    t = t.sort_values(["customer", "month"], ignore_index=True)
    if t.duplicated(["customer", "month"]).any():
        raise BadData("a customer has the same month twice")
    t["_n"] = number(t["month"])
    gaps = t.groupby("customer")["_n"].diff().dropna()
    if (gaps != 1).any():
        raise BadData("a customer has months missing in between")
    return t


def number(month: pd.Series) -> pd.Series:
    """Months counted from the year 0, so that they can be subtracted."""
    return month.str[:4].astype(int) * 12 + month.str[5:].astype(int) - 1


def features(months: pd.DataFrame) -> pd.DataFrame:
    """One row of features for each row of history, with the customer and the month."""
    t = check(months)
    by = t.groupby("customer", sort=False)

    def last(column: str, n: int) -> pd.Series:
        return sum((by[column].shift(k, fill_value=0) for k in range(n)), start=pd.Series(0.0, t.index))

    seen = by.cumcount() + 1
    lately = last("gb", 2) / np.minimum(seen, 2)
    before = (last("gb", 6) - last("gb", 2)) / np.clip(seen - 2, 1, 4)
    old_price = by["price"].shift(1).fillna(t["price"])
    for k in (2, 3):
        old_price = by["price"].shift(k).fillna(old_price)
    outages, calls = last("outage_hours", 3), last("calls", 2)
    return pd.DataFrame(
        {
            "customer": t["customer"],
            "month": t["month"],
            "tenure": t["tenure"],
            "monthly_contract": (t["contract"] == "monthly").astype(float),
            "price": t["price"],
            "price_rise": 100 * (t["price"] / old_price.where(old_price > 0, t["price"].clip(lower=1)) - 1),
            "gb": lately,
            "use_change": np.where((seen > 2) & (before > 0), 100 * (lately / before.where(before > 0, 1) - 1), 0.0),
            "outage_hours": outages,
            "calls": calls,
            "late_payments": last("late_payment", 3),
            "calls_with_outages": np.where(outages > 20, calls, 0.0),
        }
    )


def labels(table: pd.DataFrame, horizon: int) -> pd.Series:
    """
    1 if the customer leaves within `horizon` months, 0 if they stay, and empty where it isn't known yet. `table` needs
    the customer and the month. Someone has left if their rows stop before the table does.
    """
    n = number(table["month"])
    end = n.max()
    last = n.groupby(table["customer"]).transform("max")
    # Only what has already had time to happen: at the end of the table nobody can have left yet.
    return ((last - n) < horizon).astype(float).where(n <= end - horizon)
