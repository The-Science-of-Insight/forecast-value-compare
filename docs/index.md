# forecast-value-compare

[![CI](https://github.com/The-Science-of-Insight/forecast-value-compare/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/forecast-value-compare/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-forecast-value-compare.svg)](https://pypi.org/project/soi-forecast-value-compare/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/forecast-value-compare/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, accuracy misranked forecasts by value mainly when accuracy was close.**

decision_value_audit is a Python tool: given 0/1 outcomes, two or more probability forecasts and the cost of acting, it returns each forecast's accuracy, its value under an act-or-wait rule and a paired test of which earns more. Use it to choose between forecasts that trigger an action. Tested only in simulation; a winner on a short window is provisional.

In its case study, and in the docstring below, this tool is called `decision_value_audit`. Import it as `forecast_value_compare`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Data science methods case study (2026-12-13): [overview](https://insight.agenticstandardmodel.ai/datascience/2026-12-13/case/) · [paper](https://insight.agenticstandardmodel.ai/datascience/2026-12-13/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/datascience/2026-12-13/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/datascience/2026-12-13/case/graph/).

## Install

```bash
pip install soi-forecast-value-compare
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import forecast_value_compare
```

```bash
forecast-value-compare --help          # or: python -m forecast_value_compare --help
```

| Function |
|---|
| `decision_value(f, y, threshold, cost)` |
| `brier(f, y)` |
| `value_curve(f, gain, grid=GRID)` |
| `tune_threshold(f, y, cost, grid=GRID)` |
| `block_bootstrap_means(d, block, n_boot, rng)` |
| `paired_value_test(va, vb, block=7, n_boot=2000, level=0.95, rng=None)` |
| `newey_west_lag(n)` |
| `hac_value_test(va, vb, lag=None, z=1.959964)` |
| `audit(y, forecasts, cost, thresholds=None, benefit=1.0, method="hac", level=0.95, lag=None, block=7, n_boot=2000, seed=0)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
decision_value_audit: compare probability forecasts by what they earn under your act-or-wait rule.

Version 0.1.0, prototype. From the case study "forecast-decision-value" (The Science of Insight, Data Science
Methods, 2026-12-13). Tested only in that study's simulations.

The setting is a cost-loss decision. Each day (or case) a forecast gives a probability that an event happens;
you act when the probability is at or above a threshold. `cost` is the cost of acting divided by the benefit
of acting on an event day. The daily value of a forecast is act * (event - cost), in units of the benefit
(the report's value_total is multiplied by `benefit` to give money); never acting is worth 0. The tool
scores every forecast by accuracy (Brier) and by value under the rule, then compares every pair on the same
days with a paired interval for the mean daily value difference, and names a winner only when the interval
excludes zero.

    from decision_value_audit import audit, tune_threshold

    rep = audit(y, {"model_a": pa, "model_b": pb}, cost=0.3)
    print(rep.summary())
    rep.pairs[0]["verdict"]          # 'model_a', 'model_b', 'unclear' or 'tie'

    # per-forecast thresholds, tuned on a separate validation window, never on the test days
    th = {k: tune_threshold(val_p[k], val_y, cost=0.3) for k in val_p}
    rep = audit(y, {"model_a": pa, "model_b": pb}, cost=0.3, thresholds=th)

    # from a shell: one row per day, a 0/1 event column and one column per forecast
    # python decision_value_audit.py days.csv --event y --cost 0.3 --forecasts model_a,model_b

When to trust it (in the study's simulations, 180 and 720 simulated days with serially correlated events):
  * A named winner was almost never the wrong one: at most 1% of random pairs.
  * The interval covered the true expected difference in 89% to 93% of pairs, a little below the
    nominal 95%.
When not to:
  * On about 180 days with forecast errors that persist from day to day, the block bootstraps named a winner
    between two forecasts of equal expected value clearly more often than the nominal 5% (38 and 41 of 400
    null windows with 1-day and 14-day blocks, 33 of 400 with 7-day blocks). The default HAC (Newey-West)
    interval named one in 29 of 400: its Wilson 95% interval (5.1% to 10.2%) barely excludes 5%, while an
    exact equal-tailed binomial test does not reject 5% at the two-sided 5% level, so the evidence of excess
    is marginal. Treat a winner on a short window as provisional; at 720 days the default named one in 20
    of 400.
  * The choice of HAC over a 7-day bootstrap as the default rests on differences within simulation noise, and
    power was compared only against the 1-day bootstrap.
  * If the daily value difference is the same on every day, the interval has zero width; the tool then
    reports 'unclear' with a warning instead of naming a winner.
  * level=0.90 and level=0.99 are accepted but were never tested in the study; only 0.95 was.
  * 'unclear' is the usual answer on short windows: on 180 days the test named a winner in only about a
    quarter of random pairs. It is not evidence that the forecasts are equal.
  * Thresholds tuned on the same days you score inflate the tuned forecast. Tune on a separate window: in the
    study, thresholds tuned on 180 validation days did worse than the plain cost threshold for about a third of
    forecasts, and changed which forecast ranked first in 14% of pairs.
  * Brier and value can rank forecasts differently, mostly when their Brier scores are within a few percent;
    the tool reports both and flags the disagreement, it does not say which to believe for your business.
  * One threshold rule with a fixed cost and benefit only. No multi-step plans, no inventory, no capacity
    limits, no costs that vary by day: `cost` must be a single number (a per-day array is refused).
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/forecast-value-compare/](https://the-science-of-insight.github.io/forecast-value-compare/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
