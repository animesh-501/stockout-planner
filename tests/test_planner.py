"""Run with:  python -m pytest"""
import itertools, json, subprocess, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from planner.checks import clean_sales
from planner.forecast import H, MODELS, Panel, all_models
from planner.inventory import plan_sku, simulate

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "output/results.json").read_text())


def load():
    skus = pd.read_csv(ROOT / "data/skus.csv")
    return skus, *clean_sales(pd.read_csv(ROOT / "data/sales_raw.csv"), skus)


def test_every_planted_error_is_found_and_nothing_else():
    _, _, log = load()
    planted = pd.read_csv(ROOT / "data/planted_errors.csv", parse_dates=["week"])
    found = set(zip(log.week, log.sku, log.issue))
    assert found == set(zip(planted.week, planted.sku, planted.error))


def test_clean_rows_are_unchanged():
    _, clean, log = load()
    truth = pd.read_csv(ROOT / "data/sales_truth.csv", parse_dates=["week"])
    m = clean.merge(truth, on=["week", "sku"], suffixes=("", "_true"))
    touched = set(zip(log.week, log.sku))
    same = [(w, s) in touched or u == t for w, s, u, t in zip(m.week, m.sku, m.units, m.units_true)]
    assert len(m) == len(truth) and all(same)


def test_forecast_cannot_see_the_future():
    skus, clean, _ = load()
    P = Panel(clean, skus)
    o = 210
    before = all_models(P, o, {})
    P.units[:, o:] = 999999          # wreck everything after the forecast date
    P.promo[:, o:] = 1
    after = all_models(P, o, {})
    for m in MODELS:
        assert np.allclose(before[m], after[m]), m


def test_order_by_hand():
    # 100 a week, 2-week lead time, no forecast error: need 3 weeks = 300, have 120 + 50.
    p = plan_sku([100] * H, [0.0] * H, 120, [(50, 1)], lead=2, pallet=20, price=10)
    assert p["target"] == 300 and p["position"] == 170 and p["order"] == 140
    # Stock lasts week 0 (120 vs 100) but not week 1 (170 vs 200): certain stockout, 30 short.
    assert p["risk"] == pytest.approx(1) and p["risk_week"] == 1 and p["units_short"] == pytest.approx(30)


def test_more_stock_never_raises_risk():
    cv = [0.2] * H
    risks = [plan_sku([100] * H, cv, s, [], 4, 10, 1)["risk"] for s in range(0, 900, 50)]
    assert all(a >= b for a, b in zip(risks, risks[1:]))


def test_simulation_keeps_every_unit():
    d = np.full((1, 10), 10.0)
    r = simulate(d, dict(on_hand=np.array([35.0]), weekly=np.array([0.0])), np.array([3]), np.array([1.0]), lambda t: np.zeros(1))
    assert r["lost_units"] == 65 and r["stockout_weeks"] == 7   # 35 units cover 3.5 weeks


@pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")
def test_browser_math_matches_python():
    cases = list(itertools.product((0.8, 0.95, 0.99), (-0.2, 0.0, 0.3), (0, 2, 6)))
    js = """const P=require('./web/planner.js'),R=require('./output/results.json'),C=%s;
    console.log(JSON.stringify(R.skus.map(s=>C.map(([a,b,c])=>{const p=P.plan(s,R.cv[s.cat],{service:a,demand:b,delay:c});
    return [p.risk,p.short,p.target,p.order]}))))""" % json.dumps(cases)
    out = json.loads(subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    for s, row in zip(R["skus"], out):
        for (a, b, c), got in zip(cases, row):
            p = plan_sku(s["fc"], R["cv"][s["cat"]], s["onHand"], s["orders"], s["lead"], s["pallet"], s["price"], a, b, c)
            assert got[0] == pytest.approx(p["risk"], abs=1e-6)
            assert got[1] == pytest.approx(p["units_short"], abs=1e-3)
            assert got[2] == pytest.approx(p["target"], rel=1e-6)
            assert got[3] == p["order"]
