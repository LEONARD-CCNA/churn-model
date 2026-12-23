"""Training, testing and explaining."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn.features import FEATURES, BadData, features, labels, number

NAMES = list(FEATURES)


@dataclass
class Settings:
    horizon: int = 2
    """Predict who leaves within this many months."""
    test_months: int = 4
    tune_months: int = 4
    offer_cost: float = 500
    offer_works: float = 0.3
    """How many of those who were about to leave stay if they get an offer."""
    months_kept: float = 8
    """How many months' price a customer who was talked into staying still pays."""
    seed: int = 1


@dataclass
class Model:
    """A classifier, and a correction that makes 20% mean 20%."""

    kind: str
    classifier: Any
    slope: float
    offset: float
    typical: dict[str, float]
    settings: Settings
    spread: dict[str, tuple[list[float], list[float]]]
    """Where each feature's tenths begin in training, and how many customers are in each, to notice when they change."""
    info: dict[str, Any] = field(default_factory=dict)

    def probability(self, x: pd.DataFrame) -> np.ndarray:
        return sigmoid(self.log_odds(x))

    def log_odds(self, x: pd.DataFrame) -> np.ndarray:
        return self.slope * raw(self.classifier, x) + self.offset

    def reasons(self, x: pd.DataFrame, most: int = 3) -> list[list[dict[str, Any]]]:
        """
        What raises each customer's risk. Each feature in turn is set to what's usual, and the more that lowers the risk,
        the more it mattered. This says what the model went by. It doesn't prove that it's why someone leaves.
        """
        x = x[NAMES].reset_index(drop=True)
        whole = self.log_odds(x)
        effect = np.empty((len(x), len(NAMES)))
        for i, name in enumerate(NAMES):
            effect[:, i] = whole - self.log_odds(x.assign(**{name: self.typical[name]}))
        out = []
        for row, e in zip(x.itertuples(index=False), effect, strict=True):
            best = [i for i in np.argsort(-e)[:most] if e[i] > 0.1]
            out.append(
                [
                    {
                        "feature": NAMES[i],
                        "what": FEATURES[NAMES[i]],
                        "value": round(float(row[i]), 1),
                        "usual": round(self.typical[NAMES[i]], 1),
                        "weight": round(float(e[i]), 2),
                    }
                    for i in best
                ]
            )
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, folder / "model.joblib")
        about = {"kind": self.kind, "settings": asdict(self.settings), "features": FEATURES, **self.info}
        (folder / "model.json").write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def load(folder: Path) -> Model:
        """Only load models that you made: a joblib file can run any code."""
        model = joblib.load(folder / "model.joblib")
        if not isinstance(model, Model):
            raise ValueError("that file holds something else")
        if model.info["scikit_learn"] != sklearn.__version__:
            raise ValueError(
                f"the model was made with scikit-learn {model.info['scikit_learn']} and this is {sklearn.__version__}: train it again"
            )
        return model


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def raw(classifier: Any, x: pd.DataFrame) -> np.ndarray:
    p = np.clip(classifier.predict_proba(x[NAMES])[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def candidates(seed: int) -> dict[str, Any]:
    return {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=180,
            max_leaf_nodes=12,
            min_samples_leaf=80,
            l2_regularization=5,
            early_stopping=False,
            random_state=seed,
        ),
    }


def correct(classifier: Any, x: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    """
    Fits a line through the log odds on customers that the classifier hasn't seen (Platt's way, solved with Newton's
    steps). A classifier that's too sure of itself gets a slope under 1.
    """
    z = np.column_stack([raw(classifier, x), np.ones(len(x))])
    line = np.array([1.0, 0.0])
    for _ in range(50):
        p = sigmoid(z @ line)
        step = np.linalg.solve((z * (p * (1 - p))[:, None]).T @ z + 1e-9 * np.eye(2), z.T @ (y.to_numpy() - p))
        line += step
        if np.abs(step).max() < 1e-10:
            break
    return float(line[0]), float(line[1])


@dataclass
class Split:
    learn: pd.DataFrame
    tune: pd.DataFrame
    test: pd.DataFrame


def table(months: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Features and labels for every month whose end is known."""
    t = features(months)
    t["left"] = labels(t, horizon)
    t["_n"] = number(t["month"])
    return t.dropna(subset=["left"])


def split(t: pd.DataFrame, s: Settings) -> Split:
    """
    By time, as in real use: learn from the past and test on what came after. Between the parts there's a gap as long as
    the horizon, since on the day of the first test month, later outcomes weren't known.
    """
    end = t["_n"].max()
    test = t["_n"] > end - s.test_months
    tune_end = end - s.test_months - s.horizon + 1
    tune = (t["_n"] <= tune_end) & (t["_n"] > tune_end - s.tune_months)
    learn = t["_n"] <= tune_end - s.tune_months - s.horizon + 1
    out = Split(t[learn], t[tune], t[test])
    for name, part in asdict_parts(out).items():
        if part["left"].nunique() < 2:
            raise BadData(
                f"the months to {name} have too few customers in them, or nobody who left. It takes more history, or a smaller horizon."
            )
    return out


def asdict_parts(s: Split) -> dict[str, pd.DataFrame]:
    return {"learn from": s.learn, "tune on": s.tune, "test on": s.test}


def fit(
    learn: pd.DataFrame, tune: pd.DataFrame, s: Settings, only: str | None = None
) -> tuple[Model, dict[str, float]]:
    """Fits each kind of model, corrects it, and keeps the one that does best on the months to tune on."""
    tried: dict[str, float] = {}
    best: Model | None = None
    for kind, classifier in candidates(s.seed).items():
        if only and kind != only:
            continue
        classifier.fit(learn[NAMES], learn["left"])
        slope, offset = correct(classifier, tune, tune["left"])
        model = Model(
            kind,
            classifier,
            slope,
            offset,
            {n: float(learn[n].median()) for n in NAMES},
            s,
            {n: tenths(learn[n]) for n in NAMES},
        )
        tried[kind] = float(log_loss(tune["left"], model.probability(tune)))
        if best is None or tried[kind] < min(v for k, v in tried.items() if k != kind):
            best = model
    assert best is not None
    return best, tried


def gain(p: np.ndarray, left: np.ndarray, price: np.ndarray, s: Settings) -> dict[str, float]:
    """What offers would have brought, going by what really happened. It rests on the three guesses in the settings."""
    worth = s.offer_works * s.months_kept * price
    each = left * worth - s.offer_cost
    pick = p * worth > s.offer_cost
    return {
        "offers": int(pick.sum()),
        "by_model": float(each[pick].sum()),
        "to_all": float(each.sum()),
        "knowing_the_future": float(each[left == 1].clip(min=0).sum()),
    }


def measure(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    top = np.argsort(-p, kind="stable")[: max(1, len(p) // 10)]
    return {
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "top_tenth_catches": float(y[top].sum() / y.sum()),
        "top_tenth_leave": float(y[top].mean()),
    }


def between(t: pd.DataFrame, p: np.ndarray, seed: int, rounds: int = 200) -> dict[str, list[float]]:
    """
    How far off the numbers may be. It draws customers, not rows, because the months of one customer are alike and
    counting them as separate would make everything look more certain than it is.
    """
    rng = np.random.default_rng(seed)
    y = t["left"].to_numpy()
    groups = list(t.reset_index(drop=True).groupby("customer").indices.values())
    seen: dict[str, list[float]] = {}
    for _ in range(rounds):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if 0 < y[rows].sum() < len(rows):
            for k, v in measure(p[rows], y[rows]).items():
                seen.setdefault(k, []).append(v)
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in seen.items()}


def rule(t: pd.DataFrame) -> np.ndarray:
    """What someone would do without a model: worry about those who call a lot or pay late."""
    return (t["calls"] + t["late_payments"] + (t["outage_hours"] > 20)).to_numpy(float)


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Customers in ten groups of equal size by predicted risk, with what was said and what happened."""
    return [
        {"said": float(p[i].mean()), "happened": float(y[i].mean()), "customers": len(i)}
        for i in np.array_split(np.argsort(p, kind="stable"), bins)
        if len(i)
    ]


def train(months: pd.DataFrame, s: Settings | None = None) -> tuple[Model, dict[str, Any]]:
    """Tests on the latest months, then trains once more a few months later, so that the model in use is as recent as can be."""
    s = s or Settings()
    t = table(months, s.horizon)
    parts = split(t, s)
    model, tried = fit(parts.learn, parts.tune, s)
    test = parts.test
    p, y = model.probability(test), test["left"].to_numpy()
    results = {
        "chosen": model.kind,
        "log_loss_on_tuning_months": tried,
        "rows": {k: len(v) for k, v in asdict_parts(parts).items()},
        "months": {k: [v["month"].min(), v["month"].max()] for k, v in asdict_parts(parts).items()},
        "leave_rate": float(y.mean()),
        "test": measure(p, y) | {"brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p))},
        "test_between": between(test, p, s.seed),
        "simple_rule": measure(rule(test), y),
        "calibration": calibration(p, y),
        "money": gain(p, y, test["price"].to_numpy(), s),
    }
    end = t["_n"].max()
    cut = end - s.tune_months - s.horizon + 1
    final, _ = fit(t[t["_n"] <= cut], t[t["_n"] > end - s.tune_months], s, only=model.kind)
    final.info = {
        "scikit_learn": sklearn.__version__,
        "trained_on_months_up_to": str(months["month"].astype(str).max()),
        "results": results,
    }
    return final, results


def shares(values: pd.Series, edges: list[float]) -> list[float]:
    return [
        float(v)
        for v in np.bincount(np.searchsorted(edges, values, side="left"), minlength=len(edges) + 1) / len(values)
    ]


def tenths(values: pd.Series) -> tuple[list[float], list[float]]:
    """Tenths can fall together: most customers never call, so for calls there are only two or three."""
    edges = [float(v) for v in np.unique(np.quantile(values, np.linspace(0.1, 0.9, 9)))]
    return edges, shares(values, edges)


def drift(model: Model, months: pd.DataFrame) -> list[dict[str, Any]]:
    """
    How much the customers of the latest month differ from those the model learned from (the population stability index:
    under 0.1 is nothing, over 0.25 means train again).
    """
    now = features(months)
    now = now[now["month"] == now["month"].max()]
    out = []
    for name, (edges, before) in model.spread.items():
        a, b = np.clip(before, 1e-3, None), np.clip(shares(now[name], edges), 1e-3, None)
        out.append({"feature": name, "shift": round(float(((b - a) * np.log(b / a)).sum()), 3)})
    return sorted(out, key=lambda r: -r["shift"])
