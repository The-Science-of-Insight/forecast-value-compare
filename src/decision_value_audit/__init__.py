"""decision_value_audit: compare probability forecasts by what they earn under your act-or-wait rule.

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
"""
import csv
import sys
from dataclasses import dataclass, field

import numpy as np

__version__ = "0.1.0"


# ---------- core functions (identical to investigate.py) ----------
def decision_value(f, y, threshold, cost):
    """Daily value of the rule act-if-f>=threshold: act * (y - cost), with the benefit scaled to 1."""
    return (np.asarray(f) >= threshold) * (np.asarray(y, float) - cost)


def brier(f, y):
    """Daily Brier loss (f - y) ** 2."""
    return (np.asarray(f, float) - np.asarray(y, float)) ** 2


GRID = np.round(np.arange(0.02, 0.985, 0.01), 2)


def value_curve(f, gain, grid=GRID):
    """Total of `gain` over days with f >= t, for every threshold t in grid."""
    order = np.argsort(-f)
    fs, cs = f[order], np.concatenate([[0.0], np.cumsum(gain[order])])
    k = np.searchsorted(-fs, -grid, side="right")
    return cs[k]


def tune_threshold(f, y, cost, grid=GRID):
    """Threshold that maximises realised value on (f, y); ties go to the threshold nearest the cost. Use a
    validation window that is not the one you score."""
    f, y = _check_pair(f, y)
    _check_cost(cost)
    v = value_curve(f, y - cost, grid)
    best = np.flatnonzero(v >= v.max() - 1e-12)
    return float(grid[best[np.argmin(np.abs(grid[best] - cost))]])


def block_bootstrap_means(d, block, n_boot, rng):
    """Moving-block bootstrap of the mean of d (circular blocks of length `block`)."""
    d = np.asarray(d, float)
    n = len(d)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, (n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return d[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)


def paired_value_test(va, vb, block=7, n_boot=2000, level=0.95, rng=None):
    """Block-bootstrap percentile interval for the mean of va - vb; verdict 'a', 'b', 'unclear' or 'tie'."""
    rng = np.random.default_rng(0) if rng is None else rng
    d = np.asarray(va, float) - np.asarray(vb, float)
    if np.all(d == 0):
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "verdict": "tie", "days_differ": 0}
    m = block_bootstrap_means(d, block, n_boot, rng)
    lo, hi = np.quantile(m, [(1 - level) / 2, 1 - (1 - level) / 2])
    verdict = "a" if lo > 0 else "b" if hi < 0 else "unclear"
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "verdict": verdict,
            "days_differ": int(np.sum(d != 0))}


def newey_west_lag(n):
    """Rule-of-thumb lag 4 * (n / 100) ** (2 / 9), at least 1."""
    return max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))


def hac_value_test(va, vb, lag=None, z=1.959964):
    """Newey-West (Bartlett) interval for the mean of va - vb; verdict 'a', 'b', 'unclear' or 'tie'."""
    d = np.asarray(va, float) - np.asarray(vb, float)
    n = len(d)
    if np.all(d == 0):
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "verdict": "tie", "days_differ": 0, "lag": 0}
    lag = newey_west_lag(n) if lag is None else int(lag)
    e = d - d.mean()
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(max(v, 0.0) / n)
    lo, hi = d.mean() - z * se, d.mean() + z * se
    verdict = "a" if lo > 0 else "b" if hi < 0 else "unclear"
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "verdict": verdict,
            "days_differ": int(np.sum(d != 0)), "lag": lag}


# ---------- input checks ----------
def _check_pair(f, y):
    f = np.asarray(f, float)
    y = np.asarray(y, float)
    if f.ndim != 1 or y.ndim != 1 or len(f) != len(y):
        raise ValueError("forecast and event must be one-dimensional and of the same length")
    if len(y) == 0:
        raise ValueError("no days given")
    if not np.all(np.isfinite(f)) or not np.all(np.isfinite(y)):
        raise ValueError("forecast and event must not contain missing or infinite values")
    if np.any((f < 0) | (f > 1)):
        raise ValueError("forecasts must be probabilities between 0 and 1")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("event must be 0 or 1 on every day")
    return f, y


def _check_cost(cost):
    if isinstance(cost, (bool, np.bool_)) or not (isinstance(cost, (int, float, np.integer, np.floating))
                                                   and 0 < cost < 1):
        raise ValueError("cost must be a number strictly between 0 and 1 (cost of acting / benefit)")


# ---------- the audit ----------
_Z = {0.90: 1.644854, 0.95: 1.959964, 0.99: 2.575829}


@dataclass
class Report:
    n: int
    cost: float
    method: str
    level: float
    forecasts: dict
    pairs: list
    warnings: list = field(default_factory=list)

    def summary(self):
        lines = [f"decision_value_audit {__version__}: {self.n} days, cost/benefit {self.cost:g}, "
                 f"{self.method} interval at {self.level:.0%}"]
        lines.append(f"{'forecast':<20}{'threshold':>10}{'act rate':>10}{'Brier':>10}{'value/day':>11}")
        for k, s in self.forecasts.items():
            lines.append(f"{k:<20}{s['threshold']:>10.2f}{s['act_rate']:>10.1%}{s['brier']:>10.4f}"
                         f"{s['value_per_day']:>11.4f}")
        for p in self.pairs:
            flag = "  [Brier and value rank them differently]" if p["brier_value_disagree"] else ""
            lines.append(f"{p['a']} vs {p['b']}: value difference {p['diff']:+.4f}/day "
                         f"[{p['lo']:+.4f}, {p['hi']:+.4f}], decisions differ on {p['days_differ']} days: "
                         f"{p['verdict']}{flag}")
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def audit(y, forecasts, cost, thresholds=None, benefit=1.0, method="hac", level=0.95, lag=None, block=7,
          n_boot=2000, seed=0):
    """Score each forecast by Brier and by value under act-if-p>=threshold, and compare every pair.

    y          0/1 events, one per day, in time order.
    forecasts  {name: probabilities}, each the same length as y.
    cost       cost of acting divided by benefit of acting on an event (0 < cost < 1): one number, a Python
               or numpy scalar; per-day costs are not supported.
    thresholds optional {name: threshold}; default is the cost (the right threshold for a calibrated forecast).
    method     'hac' (Newey-West interval, the default) or 'bootstrap' (moving-block bootstrap).
    level      0.95 (tested in the study); 0.90 and 0.99 are accepted but untested.
    Daily value is act * (event - cost), in units of the benefit; value_total is multiplied by `benefit`.
    """
    if not isinstance(forecasts, dict) or len(forecasts) < 2:
        raise ValueError("give at least two forecasts as {name: probabilities}")
    _check_cost(cost)
    if method not in ("hac", "bootstrap"):
        raise ValueError("method must be 'hac' or 'bootstrap'")
    if level not in _Z:
        raise ValueError(f"level must be one of {sorted(_Z)}")
    if isinstance(benefit, (bool, np.bool_)) or not (isinstance(benefit, (int, float, np.integer, np.floating))
                                                     and benefit > 0):
        raise ValueError("benefit must be a positive number")
    thresholds = dict(thresholds or {})
    unknown = set(thresholds) - set(forecasts)
    if unknown:
        raise ValueError(f"thresholds given for unknown forecasts {sorted(unknown)}")
    y_arr = None
    scored, vals = {}, {}
    for name, f in forecasts.items():
        f, y_arr = _check_pair(f, y)
        th = float(thresholds.get(name, cost))
        if not 0 <= th <= 1:
            raise ValueError(f"threshold for {name} must be between 0 and 1")
        v = decision_value(f, y_arr, th, cost)
        vals[name] = v
        scored[name] = {"threshold": th, "act_rate": float(np.mean(f >= th)), "brier": float(brier(f, y_arr).mean()),
                        "value_per_day": float(v.mean()), "value_total": float(v.sum()) * benefit}
    n = len(y_arr)
    if n < 30:
        raise ValueError("at least 30 days are needed for a paired interval")
    rng = np.random.default_rng(seed)
    names = list(forecasts)
    pairs, warnings = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if method == "hac":
                t = hac_value_test(vals[a], vals[b], lag=lag, z=_Z[level])
            else:
                t = paired_value_test(vals[a], vals[b], block=block, n_boot=n_boot, level=level, rng=rng)
            verdict = {"a": a, "b": b}.get(t["verdict"], t["verdict"])
            d = vals[a] - vals[b]
            if verdict != "tie" and np.all(d == d[0]):
                # constant daily difference: the variance is zero and the interval collapses to a point
                verdict = "unclear"
                warnings.append(f"{a} vs {b}: the daily value difference is the same on every day, so the "
                                "interval has zero width (degenerate); no winner is named")
            sa, sb = scored[a], scored[b]
            disagree = (sa["brier"] != sb["brier"] and sa["value_per_day"] != sb["value_per_day"]
                        and (sa["brier"] < sb["brier"]) != (sa["value_per_day"] > sb["value_per_day"]))
            pairs.append({"a": a, "b": b, "diff": t["diff"], "lo": t["lo"], "hi": t["hi"], "verdict": verdict,
                          "days_differ": t["days_differ"], "brier_value_disagree": bool(disagree)})
    if n < 720:
        warnings.append(f"{n} days: in the study's simulations on about 180 days with persistent forecast "
                        "errors, block bootstraps named a winner between equally valuable forecasts clearly more "
                        "often than the nominal rate, and the HAC interval in 29 of 400 windows, marginal evidence "
                        "of a rate above the nominal one; treat a winner as provisional")
    if thresholds:
        warnings.append("thresholds supplied: they must be tuned on days other than these, or the tuned "
                        "forecasts are flattered")
    if y_arr.mean() in (0.0, 1.0):
        warnings.append("the event never (or always) happened on these days; values say little")
    return Report(n, float(cost), method, level, scored, pairs, warnings)


# ---------- command line ----------
def _read_csv(path, cols):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path} has no rows")
    missing = [c for c in cols if c not in rows[0]]
    if missing:
        raise ValueError(f"{path} has no column(s) {missing}")
    try:
        return {c: np.array([float(r[c]) for r in rows]) for c in cols}
    except ValueError as e:
        raise ValueError(f"{path}: a value is not a number ({e})")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Compare probability forecasts by value under an act-or-wait rule.")
    ap.add_argument("csv", help="one row per day, in time order")
    ap.add_argument("--event", required=True, help="0/1 event column")
    ap.add_argument("--forecasts", required=True, help="comma-separated forecast columns")
    ap.add_argument("--cost", type=float, required=True, help="cost of acting / benefit of acting on an event")
    ap.add_argument("--tune-on", help="validation csv with the same columns; thresholds are tuned there")
    ap.add_argument("--method", default="hac", choices=["hac", "bootstrap"])
    ap.add_argument("--level", type=float, default=0.95)
    a = ap.parse_args(argv)
    cols = [c.strip() for c in a.forecasts.split(",") if c.strip()]
    try:
        d = _read_csv(a.csv, [a.event] + cols)
        th = None
        if a.tune_on:
            v = _read_csv(a.tune_on, [a.event] + cols)
            th = {c: tune_threshold(v[c], v[a.event], a.cost) for c in cols}
        rep = audit(d[a.event], {c: d[c] for c in cols}, a.cost, thresholds=th, method=a.method, level=a.level)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(rep.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
