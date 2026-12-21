"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

Data Science Methods, issue 15 (2026-12-13), theme "forecast-decision-value" (lower forecast error can mean
worse decisions; the operating rule matters). Our own simulations, not peer reviewed, not evidence for the
theme's grade.

Opening question: when a team compares two probability forecasts that drive an act-or-wait rule, can a
paired check on its own decision days tell which forecast earns more under that rule, and when do accuracy,
a tuned threshold or a short test window mislead the comparison? We set no expected answer. Each round's
question was chosen after reading the previous round's result, and every round is reported.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

Setting (a cost-loss decision): on each day a forecaster issues a probability f that an event happens; the
team acts when f >= threshold. Acting costs r (in units of the benefit); acting on an event day earns 1.
Daily value = act * (event - r). Never acting has value 0. The functions decision_value(), brier() and
paired_value_test() are the ones the tool decision_value_audit.py packages; the tests check that the tool
reproduces them exactly.
"""
import json, sys, time
import numpy as np

SEED, SCALE = 20261213, 1.0
PHI, SD, MU = 0.7, 1.2, -1.8     # latent log-odds: AR(1) around MU
R_COST = 0.3                     # cost of acting, in units of the benefit of acting on an event day
WINDOW = 180                     # test window in days (about six months of daily decisions)


def reps(n):
    return max(20, int(n * SCALE))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------- simulated world ----------
def latent(rng, T, burn=50):
    """Latent log-odds of the event: a stationary AR(1) (serially correlated days) around MU."""
    e = rng.normal(0, SD * np.sqrt(1 - PHI ** 2), T + burn)
    x = np.zeros(T + burn)
    x[0] = rng.normal(0, SD)
    for i in range(1, T + burn):
        x[i] = PHI * x[i - 1] + e[i]
    return MU + x[burn:]


def draw_forecaster(rng):
    """Slope a (resolution and over/under confidence), bias b (calibration in level) and noise s. Both
    members of a pair come from the same distribution, so neither is favoured by construction."""
    return {"a": rng.uniform(0.5, 1.5), "b": rng.uniform(-1.0, 1.0), "s": rng.uniform(0.0, 1.5)}


def forecast(z, par, rng, rho=0.0):
    """A forecaster's probability: sigmoid(a (z - MU) + MU + b + s e), e unit-variance noise, AR(1) with
    coefficient rho when rho > 0 (forecast errors that persist from day to day)."""
    e = rng.normal(0, 1, len(z))
    if rho > 0:
        e[1:] *= np.sqrt(1 - rho ** 2)
        for i in range(1, len(e)):
            e[i] += rho * e[i - 1]
    return sigmoid(par["a"] * (z - MU) + MU + par["b"] + par["s"] * e)


# ---------- the method packaged in the tool ----------
def decision_value(f, y, threshold, cost):
    """Daily value of the rule act-if-f>=threshold: act * (y - cost)."""
    return (np.asarray(f) >= threshold) * (np.asarray(y, float) - cost)


def brier(f, y):
    return (np.asarray(f, float) - np.asarray(y, float)) ** 2


def block_bootstrap_means(d, block, n_boot, rng):
    """Moving-block bootstrap of the mean of d (circular blocks of length `block`)."""
    d = np.asarray(d, float)
    n = len(d)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, (n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return d[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)


def paired_value_test(va, vb, block=7, n_boot=2000, level=0.95, rng=None):
    """Paired comparison of daily values of two forecasts on the same days: mean difference (a minus b), a
    block-bootstrap percentile interval, and a verdict: 'a' or 'b' when the interval excludes zero,
    'tie' when every daily difference is zero, otherwise 'unclear'."""
    rng = np.random.default_rng(0) if rng is None else rng
    d = np.asarray(va, float) - np.asarray(vb, float)
    if np.all(d == 0):
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "verdict": "tie", "days_differ": 0}
    m = block_bootstrap_means(d, block, n_boot, rng)
    lo, hi = np.quantile(m, [(1 - level) / 2, 1 - (1 - level) / 2])
    verdict = "a" if lo > 0 else "b" if hi < 0 else "unclear"
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "verdict": verdict,
            "days_differ": int(np.sum(d != 0))}


GRID = np.round(np.arange(0.02, 0.985, 0.01), 2)


def value_curve(f, gain, grid=GRID):
    """Total of `gain` over days with f >= t, for every threshold t in grid (one sort, no loop)."""
    order = np.argsort(-f)
    fs, cs = f[order], np.concatenate([[0.0], np.cumsum(gain[order])])
    k = np.searchsorted(-fs, -grid, side="right")      # number of days with f >= t
    return cs[k]


def tune_threshold(f, y, cost, grid=GRID):
    """Threshold that maximises realised value on (f, y); ties go to the threshold nearest the cost."""
    v = value_curve(np.asarray(f, float), np.asarray(y, float) - cost, grid)
    best = np.flatnonzero(v >= v.max() - 1e-12)
    return float(grid[best[np.argmin(np.abs(grid[best] - cost))]])


def newey_west_lag(n):
    """Rule-of-thumb lag 4 * (n / 100) ** (2 / 9), at least 1."""
    return max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))


def hac_value_test(va, vb, lag=None, z=1.959964):
    """Paired comparison of daily values with a Newey-West (Bartlett) standard error for the mean difference
    (a minus b) and a normal interval; verdict as in paired_value_test()."""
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


def wilson(k, n, z=1.959964):
    """Wilson score 95% interval for a binomial share k / n (used for every false-winner rate)."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"lo": float(c - h), "hi": float(c + h)}


# ---------- population (expected) scores ----------
def expected_scores(z, f, threshold):
    """Expected Brier and expected daily value given the true event probabilities on a long path."""
    p = sigmoid(z)
    eb = np.mean((f - p) ** 2 + p * (1 - p))
    ev = np.mean((f >= threshold) * (p - R_COST))
    return eb, ev


# ---------- rounds ----------
def round1(rng):
    """Does the Brier ranking agree with the value ranking, in the population and in 180-day windows?"""
    P, W, L = reps(400), 20, 40000
    gaps = [0.0, 0.02, 0.05, 0.10, np.inf]
    labels = ["under_2pct", "2_to_5pct", "5_to_10pct", "over_10pct"]
    pop_dis, pop_n = np.zeros(4), np.zeros(4)
    pop_ties = 0
    win = {"brier_vs_value_disagree": 0, "value_tie": 0, "n": 0, "value_matches_pop": 0,
           "brier_matches_pop_value": 0}
    win_by_gap = {k: [0, 0, 0] for k in labels}   # value matches pop, brier matches pop, n (non-tied pairs)
    for _ in range(P):
        A, B = draw_forecaster(rng), draw_forecaster(rng)
        z = latent(rng, L)
        fa, fb = forecast(z, A, rng), forecast(z, B, rng)
        eba, eva = expected_scores(z, fa, R_COST)
        ebb, evb = expected_scores(z, fb, R_COST)
        if eva == evb:
            pop_ties += 1
            continue
        rel = abs(eba - ebb) / max(eba, ebb)
        g = int(np.searchsorted(gaps, rel, side="right") - 1)
        pop_n[g] += 1
        better_brier_a = eba < ebb
        better_value_a = eva > evb
        pop_dis[g] += int(better_brier_a != better_value_a)
        for _ in range(W):
            zw = latent(rng, WINDOW)
            y = rng.random(WINDOW) < sigmoid(zw)
            ga, gb = forecast(zw, A, rng), forecast(zw, B, rng)
            ba, bb = brier(ga, y).mean(), brier(gb, y).mean()
            va, vb = decision_value(ga, y, R_COST, R_COST).sum(), decision_value(gb, y, R_COST, R_COST).sum()
            win["n"] += 1
            if va == vb:
                win["value_tie"] += 1
                continue
            win_by_gap[labels[g]][2] += 1
            win["brier_vs_value_disagree"] += int((ba < bb) != (va > vb))
            vm = int((va > vb) == better_value_a)
            bm = int((ba < bb) == better_value_a)
            win["value_matches_pop"] += vm
            win["brier_matches_pop_value"] += bm
            win_by_gap[labels[g]][0] += vm
            win_by_gap[labels[g]][1] += bm
    nn = win["n"] - win["value_tie"]
    return {
        "pairs": P, "windows_per_pair": W, "window_days": WINDOW, "cost": R_COST,
        "pop_value_ties": pop_ties,
        "pop_disagree_rate": float(pop_dis.sum() / pop_n.sum()),
        "pop_disagree_by_gap": {k: float(pop_dis[i] / pop_n[i]) if pop_n[i] else None for i, k in enumerate(labels)},
        "pairs_by_gap": {k: int(pop_n[i]) for i, k in enumerate(labels)},
        "window_value_tie_rate": win["value_tie"] / win["n"],
        "window_disagree_rate": win["brier_vs_value_disagree"] / nn,
        "window_value_matches_pop_value": win["value_matches_pop"] / nn,
        "window_brier_matches_pop_value": win["brier_matches_pop_value"] / nn,
        "by_gap_value_matches_pop": {k: v[0] / v[2] if v[2] else None for k, v in win_by_gap.items()},
        "by_gap_brier_matches_pop": {k: v[1] / v[2] if v[2] else None for k, v in win_by_gap.items()},
        "base_rate": float(np.mean(sigmoid(latent(rng, 200000)))),
    }


def round2(rng):
    """Per-model thresholds tuned on a validation window: do they recover value or add noise, and do they
    reverse the ranking each forecast earns at its best threshold?"""
    P, L = reps(400), 40000
    out = {}
    share = {"common": [], "oracle": [], "tuned_180": [], "tuned_720": []}
    rev = {"common": 0, "tuned_180": 0, "tuned_720": 0}
    brier_dis_oracle = 0
    nties = 0
    for _ in range(P):
        z = latent(rng, L)
        p = sigmoid(z)
        perfect = np.mean(np.maximum(p - R_COST, 0))
        ev = {}
        eb = []
        for _k in range(2):
            par = draw_forecaster(rng)
            f = forecast(z, par, rng)
            curve = value_curve(f, p - R_COST) / L
            e = {"common": float(curve[np.argmin(np.abs(GRID - R_COST))]), "oracle": float(curve.max())}
            for n in (180, 720):
                zv = latent(rng, n)
                yv = rng.random(n) < sigmoid(zv)
                t = tune_threshold(forecast(zv, par, rng), yv, R_COST)
                e[f"tuned_{n}"] = float(curve[np.argmin(np.abs(GRID - t))])
            for k in share:
                share[k].append(e[k] / perfect)
            ev[_k] = e
            eb.append(np.mean((f - p) ** 2 + p * (1 - p)))
        if ev[0]["oracle"] == ev[1]["oracle"]:
            nties += 1
            continue
        a_best = ev[0]["oracle"] > ev[1]["oracle"]
        for k in rev:
            if ev[0][k] != ev[1][k]:
                rev[k] += int((ev[0][k] > ev[1][k]) != a_best)
            else:
                rev[k] += 0
        brier_dis_oracle += int((eb[0] < eb[1]) != a_best)
    n = P - nties
    for k, v in share.items():
        v = np.array(v)
        out[f"share_{k}_median"] = float(np.median(v))
        out[f"share_{k}_p10"] = float(np.quantile(v, 0.1))
    out["oracle_minus_tuned180_median"] = float(np.median(np.array(share["oracle"]) - np.array(share["tuned_180"])))
    out["tuned180_below_common"] = float(np.mean(np.array(share["tuned_180"]) < np.array(share["common"])))
    out["tuned720_below_common"] = float(np.mean(np.array(share["tuned_720"]) < np.array(share["common"])))
    out["reversal_vs_oracle"] = {k: v / n for k, v in rev.items()}
    out["brier_disagree_with_oracle_value"] = brier_dis_oracle / n
    out["pairs"], out["oracle_ties"], out["forecasters"] = P, nties, 2 * P
    return out


def round3(rng):
    """Does the paired block-bootstrap test of daily value keep its false-winner rate when two forecasts have
    equal expected value, cover the true difference, and name the right winner when they differ?"""
    NN, P, L = reps(500), reps(300), 40000
    out = {"null": {}, "random_pairs": {}}
    # null: two forecasters with the same parameters, so equal expected value; separate noise draws
    for block in (1, 7):
        fw, ties = 0, 0
        for _ in range(NN):
            par = draw_forecaster(rng)
            zw = latent(rng, WINDOW)
            y = rng.random(WINDOW) < sigmoid(zw)
            t = paired_value_test(decision_value(forecast(zw, par, rng), y, R_COST, R_COST),
                                  decision_value(forecast(zw, par, rng), y, R_COST, R_COST),
                                  block=block, n_boot=1000, rng=rng)
            ties += t["verdict"] == "tie"
            fw += t["verdict"] in ("a", "b")
        out["null"][f"block_{block}"] = {"false_winner_rate": fw / NN, "tie_rate": ties / NN, "n": NN,
                                         "ci95": wilson(fw, NN)}
    # random pairs as in round 1: coverage of the true difference, and verdicts
    for n in (180, 720):
        res = {"correct": 0, "wrong": 0, "unclear": 0, "tie": 0, "covered": 0}
        big = {"correct": 0, "n": 0}
        for _ in range(P):
            A, B = draw_forecaster(rng), draw_forecaster(rng)
            z = latent(rng, L)
            _, eva = expected_scores(z, forecast(z, A, rng), R_COST)
            _, evb = expected_scores(z, forecast(z, B, rng), R_COST)
            zw = latent(rng, n)
            y = rng.random(n) < sigmoid(zw)
            t = paired_value_test(decision_value(forecast(zw, A, rng), y, R_COST, R_COST),
                                  decision_value(forecast(zw, B, rng), y, R_COST, R_COST),
                                  block=7, n_boot=1000, rng=rng)
            truth = eva - evb
            res["covered"] += int(t["lo"] <= truth <= t["hi"])
            if t["verdict"] in ("a", "b"):
                ok = (t["verdict"] == "a") == (truth > 0)
                res["correct" if ok else "wrong"] += 1
            else:
                res[t["verdict"]] += 1
            if abs(truth) >= 0.02:
                big["n"] += 1
                big["correct"] += int(t["verdict"] in ("a", "b") and (t["verdict"] == "a") == (truth > 0))
        r = {k: v / P for k, v in res.items()}
        r["named_right_when_gap_ge_002"] = big["correct"] / big["n"] if big["n"] else None
        r["pairs_gap_ge_002"] = big["n"]
        r["n"] = P
        out["random_pairs"][f"days_{n}"] = r
    return out


def round4(rng):
    """Which interval keeps the false-winner rate at or below 5% when forecast errors persist, and what does
    that cost in power?"""
    NN, P = reps(400), reps(300)
    methods = {"boot_block_1": lambda a, b, r: paired_value_test(a, b, block=1, n_boot=1000, rng=r),
               "boot_block_7": lambda a, b, r: paired_value_test(a, b, block=7, n_boot=1000, rng=r),
               "boot_block_14": lambda a, b, r: paired_value_test(a, b, block=14, n_boot=1000, rng=r),
               "hac": lambda a, b, r: hac_value_test(a, b)}
    out = {"null": {}, "null_ci95": {}, "random_pairs": {}}
    for rho in (0.0, 0.8):
        for n in (180, 720):
            fw = {m: 0 for m in methods}
            for _ in range(NN):
                par = draw_forecaster(rng)
                zw = latent(rng, n)
                y = rng.random(n) < sigmoid(zw)
                va = decision_value(forecast(zw, par, rng, rho), y, R_COST, R_COST)
                vb = decision_value(forecast(zw, par, rng, rho), y, R_COST, R_COST)
                for m, fn in methods.items():
                    fw[m] += fn(va, vb, rng)["verdict"] in ("a", "b")
            out["null"][f"rho_{int(rho * 10):02d}_days_{n}"] = {m: v / NN for m, v in fw.items()}
            out["null_ci95"][f"rho_{int(rho * 10):02d}_days_{n}"] = {m: wilson(v, NN) for m, v in fw.items()}
    L = 40000
    for n in (180, 720):
        res = {m: {"correct": 0, "wrong": 0, "covered": 0} for m in ("boot_block_1", "hac")}
        for _ in range(P):
            A, B = draw_forecaster(rng), draw_forecaster(rng)
            z = latent(rng, L)
            _, eva = expected_scores(z, forecast(z, A, rng, 0.8), R_COST)
            _, evb = expected_scores(z, forecast(z, B, rng, 0.8), R_COST)
            zw = latent(rng, n)
            y = rng.random(n) < sigmoid(zw)
            va = decision_value(forecast(zw, A, rng, 0.8), y, R_COST, R_COST)
            vb = decision_value(forecast(zw, B, rng, 0.8), y, R_COST, R_COST)
            for m in res:
                t = methods[m](va, vb, rng)
                res[m]["covered"] += int(t["lo"] <= eva - evb <= t["hi"])
                if t["verdict"] in ("a", "b"):
                    res[m]["correct" if (t["verdict"] == "a") == (eva > evb) else "wrong"] += 1
        out["random_pairs"][f"rho_08_days_{n}"] = {m: {k: v / P for k, v in d.items()} for m, d in res.items()}
    z = latent(rng, 200000)
    out["perfect_value_per_day"] = float(np.mean(np.maximum(sigmoid(z) - R_COST, 0)))
    out["n_null"], out["n_pairs"] = NN, P
    return out


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = _clean(r)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
