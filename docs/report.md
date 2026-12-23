# How good is it?

The question: will this customer leave within 2 months? On average 7.7% do.

Chosen: gradient boosting, by the log loss on the tuning months (logistic regression 0.2226, gradient boosting 0.2188). The numbers below are from the test months, which came later and played no part in choosing.

| | the model | could be anywhere from | a simple rule |
|---|---|---|---|
| Picks the one who leaves out of two (AUC) | 0.745 | 0.725 to 0.761 | 0.628 |
| Average precision | 0.237 | 0.205 to 0.270 | 0.154 |
| Of those who leave, in the riskiest tenth | 30.5% | 27.0% to 33.3% | 25.1% |
| Of the riskiest tenth, leave | 23.5% | 20.7% to 26.3% | 19.4% |

The simple rule adds up calls, late payments, and long outages. The model's squared error (Brier score) is 0.0655; saying "7.7%" of everyone would give 0.0712.

![What the model said, and what happened](calibration.svg)

## If you made offers

Suppose an offer costs 500, 30.0% of those about to leave stay because of it, and then pay for 8 more months. On the test rows:

| | brings in |
|---|---|
| an offer to the 5,631 the model picks | 4,242,146 |
| an offer to everyone | 2,446,686 |
| an offer to exactly those who left | 8,350,186 |

These three guesses decide the outcome, so put in your own. Only a trial, with some customers left without an offer, can show how many really stay.

## What it learned from

- to learn from: 2025-01 to 2025-12, 32,375 rows
- to tune on: 2026-02 to 2026-05, 12,398 rows
- to test on: 2026-07 to 2026-10, 12,794 rows
