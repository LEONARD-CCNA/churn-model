"""The command line."""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

import pandas as pd

from churn import report
from churn.features import BadData
from churn.model import Model, Settings, drift, train
from churn.simulate import simulate


def read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"month": str})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="churn", description="Predicts which customers are about to leave, and says why."
    )
    todo = parser.add_subparsers(dest="do", required=True)
    p = todo.add_parser("make-data", help="make up the customers of an internet provider")
    p.add_argument("file")
    p.add_argument("--customers", type=int, default=6000)
    p.add_argument("--months", type=int, default=24)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--odds", metavar="FILE", help="also write down the real risks, for checking")
    p = todo.add_parser("train", help="train a model and test it on the latest months")
    p.add_argument("file")
    p.add_argument("--model", type=Path, default=Path("model"))
    for f in fields(Settings):
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    p = todo.add_parser("score", help="the customers most at risk now")
    p.add_argument("file")
    p.add_argument("--model", type=Path, default=Path("model"))
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--csv", metavar="FILE", help="write everyone's risk to a file")
    p = todo.add_parser("drift", help="have the customers changed since the training?")
    p.add_argument("file")
    p.add_argument("--model", type=Path, default=Path("model"))
    p = todo.add_parser("serve", help="start the web service")
    p.add_argument("--model", type=Path, default=Path("model"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = parser.parse_args(argv)
    try:
        return int(globals()["do_" + a.do.replace("-", "_")](a) or 0)
    except (BadData, OSError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1


def do_make_data(a: argparse.Namespace) -> None:
    months, odds = simulate(a.customers, a.months, a.seed)
    Path(a.file).parent.mkdir(parents=True, exist_ok=True)
    months.to_csv(a.file, index=False)
    if a.odds:
        odds.to_csv(a.odds, index=False)
    print(f"{months['customer'].nunique():,} customers over {a.months} months: {len(months):,} rows in {a.file}")


def do_train(a: argparse.Namespace) -> None:
    settings = Settings(**{f.name: getattr(a, f.name) for f in fields(Settings)})
    model, results = train(read(a.file), settings)
    model.save(a.model)
    report.write(a.model, results, settings)
    t, b = results["test"], results["test_between"]
    print(f"Chosen: {model.kind}")
    print(f"AUC on months it hadn't seen: {t['auc']:.3f} ({b['auc'][0]:.3f} to {b['auc'][1]:.3f})")
    print(
        f"The riskiest tenth holds {report.percent(t['top_tenth_catches'])} of those who left; the simple rule's holds {report.percent(results['simple_rule']['top_tenth_catches'])}"
    )
    print(f"The model and the whole report are in {a.model}/")


def do_score(a: argparse.Namespace) -> None:
    from churn.service import score

    months = read(a.file)
    now = months.groupby("customer")["month"].transform("max") == months["month"].max()
    scores = score(Model.load(a.model), months[now])  # those whose rows stopped earlier have left already
    if a.csv:
        pd.DataFrame(
            [
                {
                    "customer": s.customer,
                    "month": s.month,
                    "risk": s.risk,
                    "make_offer": s.make_offer,
                    "reasons": "; ".join(r.what for r in s.reasons),
                }
                for s in scores
            ]
        ).to_csv(a.csv, index=False)
    for s in scores[: a.top]:
        why = ", ".join(
            f"{r.what} {r.value:g} (usual {r.usual:g})" if r.feature != "monthly_contract" else r.what
            for r in s.reasons
        )
        print(f"{s.customer:>8}  {report.percent(s.risk):>6}  {why}")
    print(f"\n{sum(s.make_offer for s in scores):,} of {len(scores):,} customers are worth an offer")


def do_drift(a: argparse.Namespace) -> int:
    rows = drift(Model.load(a.model), read(a.file))
    for r in rows:
        print(
            f"{r['shift']:6.3f}  {r['feature']:20} {'train again' if r['shift'] > 0.25 else 'keep an eye on it' if r['shift'] > 0.1 else ''}".rstrip()
        )
    return 2 if rows[0]["shift"] > 0.25 else 0


def do_serve(a: argparse.Namespace) -> None:
    import uvicorn

    from churn.service import create

    uvicorn.run(create(Model.load(a.model)), host=a.host, port=a.port)
