from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn.features import WINDOW, BadData, check, features, labels


def history(gb: list[float], customer: object = 1, **more: list[float]) -> pd.DataFrame:
    n = len(gb)
    months = pd.period_range("2026-01", periods=n, freq="M").astype(str)
    base = {
        "customer": customer,
        "month": months,
        "plan": "x",
        "contract": "monthly",
        "tenure": range(n),
        "price": 100.0,
        "gb": gb,
        "outage_hours": 0.0,
        "calls": 0,
        "late_payment": 0,
    }
    return pd.DataFrame(base | more)


def test_by_hand() -> None:
    t = history(
        [100, 100, 100, 100, 50, 30],
        price=[100, 100, 100, 110, 110, 110],
        outage_hours=[9, 0, 1, 12, 0, 10],
        calls=[5, 0, 0, 0, 1, 2],
        late_payment=[1, 0, 0, 1, 1, 0],
    )
    x = features(t).iloc[-1]
    assert x["gb"] == 40  # the last two
    assert x["use_change"] == pytest.approx(-60)  # against the four before
    assert x["price_rise"] == pytest.approx(10)
    assert x["outage_hours"] == 22 and x["calls"] == 3 and x["late_payments"] == 2
    assert x["calls_with_outages"] == 3
    first = features(t).iloc[0]
    assert first["use_change"] == 0 and first["price_rise"] == 0 and first["gb"] == 100


def test_nothing_from_the_future_gets_in() -> None:
    """The mistake that makes a model look brilliant until it's used: whatever comes later must change nothing."""
    rng = np.random.default_rng(5)

    def draw(n: int) -> dict[str, list[float]]:
        return {
            "gb": list(rng.gamma(2, 50, n)),
            "price": list(rng.integers(50, 150, n)),
            "outage_hours": list(rng.gamma(1, 9, n)),
            "calls": list(rng.poisson(1, n)),
            "late_payment": list(rng.integers(0, 2, n)),
        }

    for _ in range(50):
        n, now = 12, int(rng.integers(1, 12))
        before, after = draw(n), draw(n)
        mixed = {k: before[k][:now] + after[k][now:] for k in before}
        a, b = (features(history(d["gb"], **{k: v for k, v in d.items() if k != "gb"})) for d in (before, mixed))
        pd.testing.assert_frame_equal(a[:now], b[:now])


def test_the_window_is_as_long_as_it_says() -> None:
    t = history([10, 20, 30, 40, 50, 60, 70, 80], price=[1, 2, 3, 4, 5, 6, 7, 8], calls=[1, 2, 3, 4, 5, 6, 7, 8])
    whole, short = features(t).iloc[-1], features(t.tail(WINDOW)).iloc[-1]
    pd.testing.assert_series_equal(whole, short, check_names=False)


def test_customers_dont_mix_and_order_doesnt_matter() -> None:
    a, b = history([1, 2, 3, 4], "a", calls=[1, 1, 1, 1]), history([50, 60, 70], "b", calls=[9, 9, 9])
    together = features(pd.concat([a, b]).sample(frac=1, random_state=1))
    alone = pd.concat([features(a), features(b)], ignore_index=True)
    pd.testing.assert_frame_equal(together, alone)


def test_labels() -> None:
    stays, goes = history([1] * 6, "stays"), history([1] * 3, "goes")
    y = labels(check(pd.concat([stays, goes])), horizon=2)
    # goes' last month is the 3rd, so in the 2nd and 3rd they were about to leave. What's to come after the 4th isn't known.
    assert y.tolist()[:3] == [0, 1, 1]
    assert y.tolist()[3:7] == [0, 0, 0, 0] and y[7:].isna().all()


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda t: t.drop(columns="gb"), "missing: gb"),
        (lambda t: t[:0], "no rows"),
        (lambda t: t.assign(gb="lots"), '"gb"'),
        (lambda t: t.assign(calls=-1), '"calls"'),
        (lambda t: t.assign(month="Sept"), "2026-09"),
        (lambda t: t.assign(contract="forever"), "contract"),
        (lambda t: pd.concat([t, t]), "same month twice"),
        (lambda t: t.drop(index=1), "missing in between"),
    ],
)
def test_bad_tables_are_refused(change, says: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(BadData, match=says):
        features(change(history([1, 2, 3])))
