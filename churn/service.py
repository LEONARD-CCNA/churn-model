"""The web service: send a customer's last months, get the risk and what raises it."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from churn.features import BadData, features
from churn.model import Model, drift

Number = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt field is an error, and not a zero


class Month(Strict):
    month: Annotated[str, Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$", examples=["2026-11"])]
    plan: str = ""
    contract: Literal["monthly", "yearly"]
    tenure: Number
    price: Number
    gb: Number
    outage_hours: Number = 0
    calls: Number = 0
    late_payment: Annotated[int, Field(ge=0, le=1)] = 0


class Customer(Strict):
    customer: Annotated[str, Field(min_length=1, max_length=100)]
    months: Annotated[list[Month], Field(min_length=1, max_length=120)]


class Batch(Strict):
    customers: Annotated[list[Customer], Field(min_length=1, max_length=1000)]


class Reason(BaseModel):
    feature: str
    what: str
    value: float
    usual: float
    weight: float


class Score(BaseModel):
    customer: str
    month: str
    risk: float
    make_offer: bool
    reasons: list[Reason]


def score(model: Model, months: pd.DataFrame) -> list[Score]:
    """The latest month of each customer, riskiest first."""
    x = features(months).groupby("customer", sort=False).tail(1).reset_index(drop=True)
    p, s = model.probability(x), model.settings
    out = [
        Score(
            customer=str(c),
            month=m,
            risk=round(float(r), 4),
            make_offer=bool(r * s.offer_works * s.months_kept * price > s.offer_cost),
            reasons=[Reason(**e) for e in why],
        )
        for c, m, r, price, why in zip(x["customer"], x["month"], p, x["price"], model.reasons(x), strict=True)
    ]
    return sorted(out, key=lambda r: -r.risk)


def create(model: Model) -> FastAPI:
    app = FastAPI(title="Churn", version="1.0.0", description="Who is about to leave, and what raises the risk.")

    def run(customers: list[Customer]) -> list[Score]:
        rows = [{"customer": c.customer, **m.model_dump()} for c in customers for m in c.months]
        try:
            return score(model, pd.DataFrame(rows))
        except BadData as e:
            raise HTTPException(422, str(e)) from e

    @app.post("/score")
    def one(customer: Customer) -> Score:
        return run([customer])[0]

    @app.post("/score/batch")
    def many(batch: Batch) -> list[Score]:
        if len({c.customer for c in batch.customers}) < len(batch.customers):
            raise HTTPException(422, "a customer is there twice")
        return run(batch.customers)

    @app.post("/drift")
    def changed(batch: Batch) -> list[dict[str, float | str]]:
        rows = [{"customer": c.customer, **m.model_dump()} for c in batch.customers for m in c.months]
        try:
            return drift(model, pd.DataFrame(rows))
        except BadData as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/model")
    def about() -> dict[str, object]:
        results = model.info["results"]
        return {
            "kind": model.kind,
            "horizon_months": model.settings.horizon,
            "trained_on_months_up_to": model.info["trained_on_months_up_to"],
            "test": results["test"],
            "test_between": results["test_between"],
        }

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def from_environment() -> FastAPI:
    """For a web server that starts several processes: uvicorn --factory churn.service:from_environment"""
    return create(Model.load(Path(os.environ.get("CHURN_MODEL", "model"))))
