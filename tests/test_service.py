from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.cli import main
from churn.service import create, score


def as_json(months: pd.DataFrame, customer: int) -> dict[str, Any]:
    rows = months[months["customer"] == customer].drop(columns="customer")
    return {"customer": str(customer), "months": json.loads(rows.to_json(orient="records"))}


@pytest.fixture(scope="module")
def client(trained: Any) -> TestClient:
    return TestClient(create(trained[0]))


def test_the_service_says_the_same_as_the_file(client: TestClient, data: Any, trained: Any) -> None:
    some = data[0][data[0]["customer"].isin(range(1, 40))]
    expected = {s.customer: s.risk for s in score(trained[0], some)}
    r = client.post("/score/batch", json={"customers": [as_json(some, c) for c in some["customer"].unique()]})
    assert r.status_code == 200
    got = {s["customer"]: s["risk"] for s in r.json()}
    assert got == expected
    assert list(got.values()) == sorted(got.values(), reverse=True)
    one = client.post("/score", json=as_json(some, 5)).json()
    assert one["risk"] == expected["5"] and one["month"] == some[some["customer"] == 5]["month"].max()


def test_order_of_months_doesnt_matter(client: TestClient, data: Any) -> None:
    c = as_json(data[0], 7)
    assert client.post("/score", json=c).json() == client.post("/score", json={**c, "months": c["months"][::-1]}).json()


MONTH = {"month": "2026-11", "contract": "monthly", "tenure": 3, "price": 2999, "gb": 80}


@pytest.mark.parametrize(
    "month",
    [
        {**MONTH, "month": "November"},
        {**MONTH, "contract": "weekly"},
        {**MONTH, "gb": -1},
        {**MONTH, "outage_hour": 5},  # misspelt
        {k: v for k, v in MONTH.items() if k != "price"},
    ],
)
def test_bad_input_is_refused(client: TestClient, month: dict[str, Any]) -> None:
    assert client.post("/score", json={"customer": "x", "months": [month]}).status_code == 422


def test_more_bad_input(client: TestClient) -> None:
    assert client.post("/score", json={"customer": "x", "months": []}).status_code == 422
    r = client.post("/score", json={"customer": "x", "months": [MONTH, {**MONTH, "month": "2026-08"}]})
    assert r.status_code == 422 and "missing in between" in r.json()["detail"]
    twice = {"customers": [{"customer": "x", "months": [MONTH]}] * 2}
    assert client.post("/score/batch", json=twice).status_code == 422


def test_about(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    about = client.get("/model").json()
    assert about["horizon_months"] == 2 and 0.6 < about["test"]["auc"] < 0.9
    r = client.post("/drift", json={"customers": [{"customer": str(i), "months": [MONTH]} for i in range(30)]})
    assert r.json()[0]["shift"] > 0.25


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file, model = str(tmp_path / "d" / "months.csv"), str(tmp_path / "model")
    assert main(["make-data", file, "--customers", "2500"]) == 0
    assert main(["train", file, "--model", model]) == 0
    assert "AUC" in capsys.readouterr().out
    assert main(["score", file, "--model", model, "--top", "3", "--csv", str(tmp_path / "out.csv")]) == 0
    out = capsys.readouterr().out
    assert out.count("%  ") == 3 and "worth an offer" in out
    months, scores = pd.read_csv(file), pd.read_csv(tmp_path / "out.csv")
    assert len(scores) == (months["month"] == months["month"].max()).sum()  # those who have left aren't scored
    assert main(["drift", file, "--model", model]) in (0, 2)
    assert main(["train", str(tmp_path / "none.csv")]) == 1
