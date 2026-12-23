"""
Makes up the customers of an internet provider, month by month.

Real customer data can't be put in a public repository. Made-up data has one advantage: the real risk of each customer is
known, so it can be checked how near the model comes to the best that anyone could do.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PLANS = {"Home 10": 1999.0, "Home 20": 2999.0, "Home 40": 4499.0, "Home 100": 6999.0}


def simulate(
    customers: int = 6000, months: int = 24, seed: int = 1, start: str = "2025-01"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One row for each customer and month. A customer whose rows stop has left.

    The second table holds the odds that the simulation used: the chance that a customer with this history is gone next
    month. "visible" leaves out how patient each customer is, which nobody could know. The table is for checking only, and
    no model may see it.
    """
    rng = np.random.default_rng(seed)
    n = customers
    # A third were there from the start, some of them for years. The others joined on the way.
    joined = np.where(rng.random(n) < 0.35, -rng.integers(0, 48, n), rng.integers(0, months, n))
    plan = rng.choice(len(PLANS), n, p=[0.3, 0.4, 0.2, 0.1])
    names, prices = np.array(list(PLANS)), np.array(list(PLANS.values()))
    price = prices[plan]
    yearly = rng.random(n) < 0.35
    usual = rng.lognormal(np.log(np.array([60, 120, 220, 400])[plan]), 0.5)
    patience = rng.normal(0, 0.5, n)  # what nobody can see in the data
    area = rng.integers(0, 40, n)
    use = usual.copy()
    outages = np.zeros((3, n))
    calls = np.zeros((2, n))
    late = np.zeros((3, n))
    since_rise = np.full(n, 99)
    here = np.ones(n, bool)
    names_of_months = pd.period_range(start, periods=months, freq="M").astype(str)
    rows, odds = [], []
    for m in range(months):
        active = here & (joined <= m)
        # Trouble comes to a whole neighbourhood at once.
        bad = rng.random(40) < 0.12
        hours = np.where(bad[area], rng.gamma(2.0, 7.0, n), rng.gamma(0.5, 1.2, n))
        outages = np.vstack([hours, outages[:-1]])
        fading = rng.random(n) < 0.04  # these have begun to use something else
        usual = np.where(active & fading, usual * rng.uniform(0.3, 0.7, n), usual)
        use = usual * rng.lognormal(0, 0.18, n)
        calls = np.vstack([rng.poisson(0.12 + 0.05 * hours), calls[:-1]])
        late = np.vstack([rng.random(n) < 0.06 + 0.1 * (late[0] > 0), late[:-1]])
        since_rise += 1
        if m in (8, 17):  # everyone on a monthly contract pays more from now on
            price = np.where(yearly, price, np.round(price * 1.08))
            since_rise = np.where(yearly, since_rise, 0)
        tenure = m - joined
        rows.append(
            pd.DataFrame(
                {
                    "customer": np.flatnonzero(active) + 1,
                    "month": names_of_months[m],
                    "plan": names[plan[active]],
                    "contract": np.where(yearly, "yearly", "monthly")[active],
                    "tenure": tenure[active],
                    "price": price[active],
                    "gb": use[active].round(1),
                    "outage_hours": hours[active].round(1),
                    "calls": calls[0, active],
                    "late_payment": late[0, active].astype(int),
                }
            )
        )
        drop = 1 - np.clip(usual / (np.array([60, 120, 220, 400])[plan] * 1.13), 0, 1)
        z = (
            -4.6
            + np.where(yearly, -1.1, 0.0)
            + 0.9 * np.exp(-tenure / 6)
            + 1.5 * np.tanh(outages.sum(0) / 25)
            + 0.45 * np.minimum(calls.sum(0), 4)
            + 1.3 * drop
            + 0.5 * late.sum(0)
            + np.where((since_rise < 3) & ~yearly, 0.8, 0.0)
            + np.where((outages.sum(0) > 20) & (calls.sum(0) >= 2), 0.7, 0.0)  # and nobody helped
        )
        risk = 1 / (1 + np.exp(-(z + patience)))
        odds.append(
            pd.DataFrame(
                {
                    "customer": np.flatnonzero(active) + 1,
                    "month": names_of_months[m],
                    "risk": risk[active],
                    "visible": 1 / (1 + np.exp(-z[active])),
                }
            )
        )
        here &= ~(active & (rng.random(n) < risk))
    order = ["customer", "month"]
    return (
        pd.concat(rows).sort_values(order, ignore_index=True),
        pd.concat(odds).sort_values(order, ignore_index=True),
    )
