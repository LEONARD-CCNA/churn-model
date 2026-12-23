"""Writes down how well a model does, in words and one picture."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def percent(x: float) -> str:
    return f"{100 * x:.1f}%"


def text(r: dict[str, Any], s: Any) -> str:
    t, b, rule, money = r["test"], r["test_between"], r["simple_rule"], r["money"]

    def line(name: str, key: str, show: Any) -> str:
        return f"| {name} | {show(t[key])} | {show(b[key][0])} to {show(b[key][1])} | {show(rule[key])} |"

    tried = ", ".join(f"{k} {v:.4f}" for k, v in r["log_loss_on_tuning_months"].items())
    parts = "\n".join(f"- to {k}: {r['months'][k][0]} to {r['months'][k][1]}, {r['rows'][k]:,} rows" for k in r["rows"])
    return f"""# How good is it?

The question: will this customer leave within {s.horizon} months? On average {percent(r["leave_rate"])} do.

Chosen: {r["chosen"]}, by the log loss on the tuning months ({tried}). The numbers below are from the test months, which came later and played no part in choosing.

| | the model | could be anywhere from | a simple rule |
|---|---|---|---|
{line("Picks the one who leaves out of two (AUC)", "auc", lambda v: f"{v:.3f}")}
{line("Average precision", "average_precision", lambda v: f"{v:.3f}")}
{line("Of those who leave, in the riskiest tenth", "top_tenth_catches", percent)}
{line("Of the riskiest tenth, leave", "top_tenth_leave", percent)}

The simple rule adds up calls, late payments, and long outages. The model's squared error (Brier score) is {t["brier"]:.4f}; saying "{percent(r["leave_rate"])}" of everyone would give {r["leave_rate"] * (1 - r["leave_rate"]):.4f}.

![What the model said, and what happened](calibration.svg)

## If you made offers

Suppose an offer costs {s.offer_cost:,.0f}, {percent(s.offer_works)} of those about to leave stay because of it, and then pay for {s.months_kept:g} more months. On the test rows:

| | brings in |
|---|---|
| an offer to the {money["offers"]:,} the model picks | {money["by_model"]:,.0f} |
| an offer to everyone | {money["to_all"]:,.0f} |
| an offer to exactly those who left | {money["knowing_the_future"]:,.0f} |

These three guesses decide the outcome, so put in your own. Only a trial, with some customers left without an offer, can show how many really stay.

## What it learned from

{parts}
"""


def picture(groups: list[dict[str, float]]) -> str:
    """Said against happened. On the diagonal, 20% means 20%."""
    top = max(max(g["said"], g["happened"]) for g in groups) * 1.08
    step = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2) if top / s <= 6)
    x0, y0, size = 62, 20, 330

    def at(said: float, happened: float) -> tuple[float, float]:
        return round(x0 + size * said / top, 1), round(y0 + size - size * happened / top, 1)

    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 410" width="560" font-family="system-ui, sans-serif" font-size="13">',
        "<style>text{fill:#191c22}.q{fill:#5f6570}.g{stroke:#dfe2e8}.d{stroke:#8a919e;stroke-dasharray:5 5}.p{fill:#257de0;stroke:#fff;stroke-width:2}"
        "@media(prefers-color-scheme:dark){text{fill:#eceef2}.q{fill:#9ca3af}.g{stroke:#2c3037}.p{fill:#338ced;stroke:#0d1117}}</style>",
    ]
    for i in range(int(top / step) + 1):
        v = i * step
        x, y = at(v, v)
        out.append(
            f'<line class="g" x1="{x0}" x2="{x0 + size}" y1="{y}" y2="{y}"/><text class="q" x="{x0 - 8}" y="{y + 4}" text-anchor="end">{100 * v:.0f}%</text>'
        )
        out.append(f'<text class="q" x="{x}" y="{y0 + size + 20}" text-anchor="middle">{100 * v:.0f}%</text>')
    (a, b), (c, d) = at(0, 0), at(top, top)
    out.append(f'<line class="d" x1="{a}" y1="{b}" x2="{c}" y2="{d}"/>')
    for g in groups:
        x, y = at(g["said"], g["happened"])
        out.append(
            f'<circle class="p" cx="{x}" cy="{y}" r="6"><title>said {percent(g["said"])}, happened {percent(g["happened"])}, {g["customers"]:.0f} rows</title></circle>'
        )
    out.append(f'<text x="{x0 + size / 2}" y="{y0 + size + 44}" text-anchor="middle">the model said</text>')
    out.append(f'<text transform="translate(14 {y0 + size / 2}) rotate(-90)" text-anchor="middle">really left</text>')
    notes = [
        "Each dot is a tenth of the",
        "customers, from the safest",
        "to the riskiest.",
        "",
        "On the dashed line the",
        "model is exactly right.",
    ]
    out += [f'<text class="q" x="{x0 + size + 14}" y="{y0 + 14 + 18 * i}">{n}</text>' for i, n in enumerate(notes) if n]
    return "\n".join([*out, "</svg>", ""])


def write(folder: Path, results: dict[str, Any], settings: Any) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text(text(results, settings), encoding="utf-8")
    (folder / "calibration.svg").write_text(picture(results["calibration"]), encoding="utf-8")
