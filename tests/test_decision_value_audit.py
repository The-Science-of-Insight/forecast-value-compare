"""Tests for decision_value_audit: it must reproduce the case study's four rounds exactly and refuse bad input.

Run: python test_decision_value_audit.py   (or pytest). The four-round reproduction takes about 100 seconds."""
from conftest import load_study
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

inv = load_study()
import forecast_value_compare as dva

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = ("decision_value", "brier", "value_curve", "tune_threshold", "block_bootstrap_means",
          "paired_value_test", "newey_west_lag", "hac_value_test")


def _results():
    with open(os.path.join(HERE, "results.json")) as fh:
        return json.load(fh)


def _rerun_with_tool(rid):
    """Run one round of investigate.py with every shared function swapped for the tool's."""
    saved = {k: getattr(inv, k) for k in SHARED}
    try:
        for k in SHARED:
            setattr(inv, k, getattr(dva, k))
        inv.SCALE = 1.0
        r = inv.ROUNDS[rid](np.random.default_rng([inv.SEED, int(rid[1])]))
        return inv._clean(r)
    finally:
        for k, v in saved.items():
            setattr(inv, k, v)


def _same_round(rid):
    res = _results()
    assert res["seed"] == inv.SEED and res["scale"] == 1.0
    want = {k: v for k, v in res["results"][rid].items() if k != "seconds"}
    got = {k: v for k, v in _rerun_with_tool(rid).items() if k != "seconds"}
    assert got == want, (rid, got, want)


def test_same_functions_as_investigation():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = int(rng.integers(30, 400))
        f, g = rng.random(n), rng.random(n)
        y = (rng.random(n) < 0.3).astype(float)
        c = float(rng.uniform(0.05, 0.9))
        assert np.array_equal(inv.decision_value(f, y, c, c), dva.decision_value(f, y, c, c))
        assert np.array_equal(inv.brier(f, y), dva.brier(f, y))
        assert np.array_equal(inv.value_curve(f, y - c), dva.value_curve(f, y - c))
        assert inv.tune_threshold(f, y, c) == dva.tune_threshold(f, y, c)
        va, vb = dva.decision_value(f, y, c, c), dva.decision_value(g, y, c, c)
        assert inv.paired_value_test(va, vb, rng=np.random.default_rng(5)) == \
            dva.paired_value_test(va, vb, rng=np.random.default_rng(5))
        assert inv.hac_value_test(va, vb) == dva.hac_value_test(va, vb)


def test_reproduces_round1_exactly():
    _same_round("R1")


def test_reproduces_round2_exactly():
    _same_round("R2")


def test_reproduces_round3_exactly():
    _same_round("R3")


def test_reproduces_round4_exactly():
    _same_round("R4")


def test_audit_hand_computed_case():
    # cost 0.25: a acts on days 0,1 (event, no event); b acts on days 0,2 (event, event)
    y = np.array([1, 0, 1, 0] * 10, float)
    pa = np.array([0.9, 0.8, 0.1, 0.1] * 10)
    pb = np.array([0.9, 0.1, 0.8, 0.1] * 10)
    rep = dva.audit(y, {"a": pa, "b": pb}, cost=0.25)
    assert abs(rep.forecasts["a"]["value_per_day"] - (0.75 - 0.25) / 4) < 1e-12
    assert abs(rep.forecasts["b"]["value_per_day"] - (0.75 + 0.75) / 4) < 1e-12
    p = rep.pairs[0]
    assert abs(p["diff"] - (-1.0 / 4)) < 1e-12
    assert p["verdict"] == "b"
    assert p["brier_value_disagree"] is False
    assert any("provisional" in w for w in rep.warnings)


def test_identical_forecasts_tie_and_flag_disagreement():
    rng = np.random.default_rng(3)
    y = (rng.random(200) < 0.3).astype(float)
    f = rng.random(200)
    rep = dva.audit(y, {"a": f, "b": f.copy()}, cost=0.3, method="bootstrap")
    assert rep.pairs[0]["verdict"] == "tie" and rep.pairs[0]["days_differ"] == 0
    # decision-equivalent forecast with worse Brier: same value, so no disagreement flag and a tie
    g = np.where(f >= 0.3, np.maximum(f, 0.99), np.minimum(f, 0.01))
    rep = dva.audit(y, {"a": f, "g": g}, cost=0.3)
    assert rep.pairs[0]["verdict"] == "tie" and rep.forecasts["g"]["brier"] != rep.forecasts["a"]["brier"]


def test_cli_runs_and_tunes_on_separate_file():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as td:
        for name, n in (("test.csv", 300), ("val.csv", 200)):
            with open(os.path.join(td, name), "w") as fh:
                fh.write("y,m1,m2\n")
                for _ in range(n):
                    fh.write(f"{int(rng.random() < 0.3)},{rng.random():.4f},{rng.random():.4f}\n")
        cmd = [sys.executable, "-B", dva.__file__, os.path.join(td, "test.csv"),
               "--event", "y", "--forecasts", "m1,m2", "--cost", "0.3", "--tune-on", os.path.join(td, "val.csv")]
        out = subprocess.run(cmd, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert "m1 vs m2" in out.stdout and "tuned on days other" in out.stdout
        bad = subprocess.run(cmd[:4] + ["--event", "nope", "--forecasts", "m1,m2", "--cost", "0.3"],
                             capture_output=True, text=True)
        assert bad.returncode == 2 and "no column" in bad.stderr


def test_constant_difference_is_unclear_not_a_winner():
    # every day is an event; a always acts, b never: the daily difference is 0.7 on every day, so the
    # Newey-West variance is zero and the interval has zero width
    y = np.ones(60)
    rep = dva.audit(y, {"a": np.full(60, 0.9), "b": np.full(60, 0.1)}, cost=0.3)
    p = rep.pairs[0]
    assert abs(p["hi"] - p["lo"]) < 1e-12 and p["verdict"] == "unclear"
    assert any("degenerate" in w for w in rep.warnings)
    rep = dva.audit(y, {"a": np.full(60, 0.9), "b": np.full(60, 0.1)}, cost=0.3, method="bootstrap")
    assert rep.pairs[0]["verdict"] == "unclear"


def _raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError:
        return True
    return False


def test_accepts_numpy_scalar_cost():
    rng = np.random.default_rng(6)
    y = (rng.random(200) < 0.3).astype(float)
    f, g = rng.random(200), rng.random(200)
    want = dva.audit(y, {"a": f, "b": g}, 0.3)
    for c in (np.float64(0.3), np.float32(0.3)):
        got = dva.audit(y, {"a": f, "b": g}, c)
        assert abs(got.forecasts["a"]["value_per_day"] - want.forecasts["a"]["value_per_day"]) < 1e-6
        assert got.pairs[0]["verdict"] == want.pairs[0]["verdict"]
    assert dva.tune_threshold(f, y, np.float64(0.3)) == dva.tune_threshold(f, y, 0.3)
    assert _raises(dva.audit, y, {"a": f, "b": g}, np.full(200, 0.3))           # per-day cost array refused
    assert _raises(dva.audit, y, {"a": f, "b": g}, True)


def test_refuses_bad_input():
    y = np.array([0, 1] * 50, float)
    f = np.linspace(0.01, 0.99, 100)
    g = f[::-1].copy()
    ok = {"a": f, "b": g}
    assert _raises(dva.audit, y, {"a": f}, 0.3)                                  # one forecast
    assert _raises(dva.audit, y, [f, g], 0.3)                                    # not a dict
    assert _raises(dva.audit, y, {"a": f, "b": g[:-1]}, 0.3)                     # lengths differ
    assert _raises(dva.audit, y, {"a": f, "b": g + 0.5}, 0.3)                    # not probabilities
    assert _raises(dva.audit, y, {"a": f, "b": np.where(g > 0.5, np.nan, g)}, 0.3)
    assert _raises(dva.audit, y * 2, ok, 0.3)                                    # event not 0/1
    assert _raises(dva.audit, y, ok, 0.0)
    assert _raises(dva.audit, y, ok, 1.0)
    assert _raises(dva.audit, y, ok, "0.3")
    assert _raises(dva.audit, y, ok, 0.3, method="t")
    assert _raises(dva.audit, y, ok, 0.3, level=0.8)
    assert _raises(dva.audit, y, ok, 0.3, benefit=0)
    assert _raises(dva.audit, y, ok, 0.3, thresholds={"c": 0.5})
    assert _raises(dva.audit, y, ok, 0.3, thresholds={"a": 1.5})
    assert _raises(dva.audit, y[:20], {"a": f[:20], "b": g[:20]}, 0.3)          # too few days
    assert _raises(dva.audit, y.reshape(10, 10), {"a": f.reshape(10, 10), "b": g.reshape(10, 10)}, 0.3)
    assert _raises(dva.tune_threshold, f, y, 1.2)
    assert _raises(dva.tune_threshold, f, y[:-1], 0.3)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception as e:                                          # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__, repr(e)[:300])
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
