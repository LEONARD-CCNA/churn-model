# churn-model

Predicts which customers will leave in the next two months, and says for each one what raises the risk. It works from a plain table of monthly history: what they pay, how much they use, outages, calls to support, late payments. You train it from the command line, get a report on how good it really is, and serve it over HTTP.

```
$ churn score data/months.csv --top 3
    2446   64.6%  hours of outages in 3 months 29.9 (usual 1.7), calls to support in 2 months 5 (usual 0), GB a month lately 11.9 (usual 106.1)
    5380   62.6%  GB a month lately 9.7 (usual 106.1), hours of outages in 3 months 20.9 (usual 1.7), calls to support in 2 months 2 (usual 0)
    4936   57.6%  hours of outages in 3 months 23.5 (usual 1.7), calls to support in 2 months 3 (usual 0), GB a month lately 26.4 (usual 106.1)

1,310 of 3,334 customers are worth an offer
```

The customers here are made up. A script simulates an internet provider with 6,000 of them, because real customer data doesn't belong in a public repository. So the numbers below show that the method works, and not how well it would do for a real company.

## Try it

It needs Python 3.12 or newer.

```bash
pip install .
churn make-data data/months.csv      # or bring your own
churn train data/months.csv          # writes model/, with a report
churn score data/months.csv
churn serve                          # http://localhost:8000/docs
```

Your own table needs these columns, with a row for each customer and month: `customer, month (2026-11), plan, contract (monthly or yearly), tenure, price, gb, outage_hours, calls, late_payment (0 or 1)`. A customer whose rows stop before the table ends has left.

## How good is it?

| | the model | could be anywhere from | a simple rule |
|---|---|---|---|
| Picks the one who leaves out of two (AUC) | 0.745 | 0.725 to 0.761 | 0.628 |
| Of those who leave, in the riskiest tenth | 30.5% | 27.0% to 33.3% | 25.1% |

Is 0.745 good? With made-up customers that can be answered. The simulation knows its own formula, and someone who also knew it, but not how patient each customer happens to be, would get 0.763. So little is left to find.

The risks also mean what they say: of customers with a risk of about 14%, about 14% leave.

![What the model said, and what happened](docs/calibration.svg)

The whole report is in [docs/report.md](docs/report.md).

## What it takes care of

- **No peeking at the future.** Every number for a month is made of that month and earlier ones. A test replaces everything that comes later with something else and checks that nothing changes.
- **Tested as it would be used.** It learns from older months and is tested on later ones, with a gap in between, because on the day you score someone you don't yet know who left last month.
- **One path for all.** Training, scoring a file, and the web service all make their numbers with the same code. A test checks that they agree to the last digit.
- **Honest margins.** The "anywhere from" column draws customers again and again, not rows, since the months of one customer are alike.
- **Two kinds of model.** It tries logistic regression and gradient boosting, and keeps the one that does better on the tuning months. Here they're nearly equal, which is worth knowing too.
- **Whether an offer pays.** An offer costs something and doesn't always work. From your guesses about both, it works out at which risk it's worth making.
- **Noticing change.** `churn drift` compares today's customers with those it learned from. On the made-up data it asks for new training, and it's right: the provider raised its prices after the months it learned from.

## The web service

```bash
curl localhost:8000/score -H 'content-type: application/json' -d '{"customer": "C-104", "months": [
  {"month": "2026-09", "contract": "monthly", "tenure": 14, "price": 2999, "gb": 130},
  {"month": "2026-10", "contract": "monthly", "tenure": 15, "price": 2999, "gb": 125, "outage_hours": 19, "calls": 1},
  {"month": "2026-11", "contract": "monthly", "tenure": 16, "price": 2999, "gb": 60, "outage_hours": 12, "calls": 2}]}'
```

```json
{"customer": "C-104", "month": "2026-11", "risk": 0.4548, "make_offer": true, "reasons": [
  {"feature": "outage_hours", "what": "hours of outages in 3 months", "value": 31.0, "usual": 1.7, "weight": 1.35}, ...]}
```

Send up to six months, since no feature looks further back. There's also `/score/batch`, `/drift`, `/model`, and `/health`. Misspelt fields and impossible values get an error that says what's wrong.

## What it can't do

- The reasons say what the model went by. They don't prove why someone leaves, or that fixing it would keep them. Only a trial shows that, with some customers left alone.
- It has no login. Put it behind something that has one.
- Load only models that you made yourself. The file format can run code.

## Tests

```bash
pip install . pytest httpx
pytest
```

Besides the ones above, they train on shuffled answers and check that nothing can be predicted then, compare features with sums done by hand, and send the service bad input.

## Licence

MIT
