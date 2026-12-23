from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from churn.features import BadData
from churn.model import NAMES, Model, Settings, correct, drift, fit, gain, sigmoid, split, table, train
from churn.report import write
from churn.simulate import simulate


def test_nearly_as_good_as_can_be(data: Any, trained: Any) -> None:
    """The simulation knows its own formula. Without the customers' patience, which nobody could know, that's the limit."""
    t = table(data[0], 2).merge(data[1], on=["customer", "month"])
    test = split(t, Settings()).test
    limit = roc_auc_score(test["left"], test["visible"])
    results = trained[1]
    assert limit - 0.04 < results["test"]["auc"] < limit + 0.01
    assert results["test"]["auc"] > results["simple_rule"]["auc"] + 0.05


def test_the_risks_mean_what_they_say(trained: Any) -> None:
    groups = trained[1]["calibration"]
    assert sum(abs(g["said"] - g["happened"]) for g in groups) / len(groups) < 0.02
    assert groups[-1]["happened"] > 5 * groups[0]["happened"]


def test_there_is_nothing_to_find_in_noise(data: Any) -> None:
    """If a shuffled answer can be predicted, something leaks."""
    t = table(data[0], 2)
    t["left"] = t["left"].sample(frac=1, random_state=1).to_numpy()
    parts = split(t, Settings())
    model, _ = fit(parts.learn, parts.tune, Settings())
    assert abs(roc_auc_score(parts.test["left"], model.probability(parts.test)) - 0.5) < 0.04


def test_the_parts_dont_touch(data: Any) -> None:
    s = Settings(horizon=3, test_months=2, tune_months=3)
    parts = split(table(data[0], 3), s)
    # The outcome of the last month in one part is known before the next part begins.
    assert parts.learn["_n"].max() + 3 <= parts.tune["_n"].min()
    assert parts.tune["_n"].max() + 3 <= parts.test["_n"].min()
    assert parts.test["_n"].nunique() == 2 and parts.tune["_n"].nunique() == 3


def test_the_correction_finds_the_line() -> None:
    class Sure:
        """Twice as sure of itself as it should be."""

        def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
            p = sigmoid(2 * x["price"].to_numpy() + 1)
            return np.column_stack([1 - p, p])

    rng = np.random.default_rng(1)
    z = rng.normal(-1, 1, 200_000)
    y = pd.Series((rng.random(len(z)) < sigmoid(z)).astype(float))
    slope, offset = correct(Sure(), pd.DataFrame({n: z for n in NAMES}), y)
    assert slope == pytest.approx(0.5, abs=0.02) and offset == pytest.approx(-0.5, abs=0.03)


def test_reasons_point_at_what_is_odd(trained: Any) -> None:
    model: Model = trained[0]
    usual = pd.DataFrame([model.typical])
    assert model.reasons(usual) == [[]]
    trouble = usual.assign(outage_hours=45.0, calls=4.0, calls_with_outages=4.0)
    why = model.reasons(trouble)[0]
    assert {r["feature"] for r in why} <= {"outage_hours", "calls", "calls_with_outages"} and why[0]["weight"] >= why[
        -1
    ]["weight"] > 0
    assert model.probability(trouble)[0] > 3 * model.probability(usual)[0]


def test_money() -> None:
    s = Settings(offer_cost=100, offer_works=0.5, months_kept=10)
    # Keeping one who'd have left is worth 0.5 x 10 x 50 = 250, so it pays to offer from a risk of 40%.
    g = gain(np.array([0.39, 0.41, 0.9]), np.array([1, 0, 1]), np.array([50.0, 50, 50]), s)
    assert g == {"offers": 2, "by_model": 50.0, "to_all": 200.0, "knowing_the_future": 300.0}


def test_drift(data: Any, trained: Any) -> None:
    model = trained[0]
    worse = data[0].assign(outage_hours=data[0]["outage_hours"] * 6)
    calm = {r["feature"]: r["shift"] for r in drift(model, data[0])}
    storm = {r["feature"]: r["shift"] for r in drift(model, worse)}
    assert calm["outage_hours"] < 0.1 and calm["calls"] < 0.1
    assert storm["outage_hours"] > 0.5 and storm["calls"] == calm["calls"]


def test_too_little_history() -> None:
    with pytest.raises(BadData, match="more history"):
        train(simulate(300, 9, seed=1)[0])


def test_save_and_load(data: Any, trained: Any, tmp_path: Path) -> None:
    model, results = trained
    model.save(tmp_path)
    write(tmp_path, results, model.settings)
    again = Model.load(tmp_path)
    x = table(data[0], 2).tail(100)
    np.testing.assert_array_equal(model.probability(x), again.probability(x))
    assert (
        "0." in (tmp_path / "report.md").read_text()
        and (tmp_path / "calibration.svg").read_text().count("<circle") == 10
    )
    again.info["scikit_learn"] = "0.1"
    again.save(tmp_path)
    with pytest.raises(ValueError, match="train it again"):
        Model.load(tmp_path)


def test_the_same_seed_gives_the_same_customers() -> None:
    a, b, c = (simulate(200, 12, seed)[0] for seed in (1, 1, 2))
    assert a.equals(b) and not a.equals(c)
