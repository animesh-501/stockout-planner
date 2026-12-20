"""Run with:  python -m pytest"""
import itertools, json, subprocess, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from planner.checks import clean_sales
from planner.forecast import H, MODELS, Panel, all_models
from planner.inventory import plan_sku, simulate, supplier_reliability
from planner.make_data import RELIABILITY
from scipy.stats import norm
import math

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


def old_plan(fc, cv, on_hand, orders, lead, pallet, service=0.95):
    """The planner before supplier reliability, kept to prove nothing changes when it is switched off."""
    cum = np.cumsum(np.asarray(fc, float))
    worst, short = 0.0, 0.0
    for w in range(lead):
        have = on_hand + sum(q for q, a in orders if a <= w)
        mu, sd = cum[w], max(cum[w] * cv[w], 1e-9)
        z = (have - mu) / sd
        if float(norm.sf(z)) > worst + 1e-12:
            worst = float(norm.sf(z))
        short = max(short, sd * (norm.pdf(z) - z * norm.sf(z)))
    sd = cum[lead] * cv[lead]
    target = cum[lead] + norm.ppf(service) * sd
    need = max(0.0, target - on_hand - sum(q for q, _ in orders))
    return worst, short, target, math.ceil(round(need / pallet, 9)) * pallet


def test_reliability_switched_off_changes_nothing():
    for s in R["skus"]:
        old = old_plan(s["fc"], R["cv"][s["cat"]], s["onHand"], s["orders"], s["lead"], s["pallet"])
        for on_time, late_by in ((1.0, 3), (0.7, 0)):
            p = plan_sku(s["fc"], R["cv"][s["cat"]], s["onHand"], s["orders"], s["lead"], s["pallet"], s["price"],
                         on_time=on_time, late_by=late_by)
            assert (p["risk"], p["units_short"], p["target"], p["order"]) == old, s["sku"]


def test_late_order_by_hand():
    # 100 a week, no forecast error, 150 on hand, 300 promised for week 1, 3-week lead time.
    # On time (half the time) stock never runs out. Late by 2 weeks, the 300 lands in week 3,
    # so weeks 1 and 2 run short (50 and 150 units).
    args = dict(fc=[100] * H, cv=[0.0] * H, on_hand=150, orders=[(300, 1)], lead=3, pallet=50, price=1, on_time=0.5, late_by=2)
    p = plan_sku(**args)
    assert p["risk"] == pytest.approx(0.5) and p["risk_week"] == 1 and p["units_short"] == pytest.approx(75)
    # The order covers 4 weeks (400) if on time or 6 weeks (600) if late; 450 already in hand or on order.
    assert p["target"] == pytest.approx(600) and p["order"] == 150
    assert plan_sku(**{**args, "service": 0.4})["order"] == 0


def test_less_reliable_suppliers_never_lower_risk_or_order():
    for s in R["skus"]:
        args = (s["fc"], R["cv"][s["cat"]], s["onHand"], s["orders"], s["lead"], s["pallet"], s["price"])
        by_rate = [plan_sku(*args, on_time=p, late_by=3) for p in (1.0, 0.9, 0.75, 0.5, 0.25)]
        by_delay = [plan_sku(*args, on_time=0.75, late_by=d) for d in (1, 2, 3, 5)]
        for seq in (by_rate, by_delay):
            assert all(b["risk"] >= a["risk"] - 1e-9 and b["order"] >= a["order"] for a, b in zip(seq, seq[1:])), s["sku"]


def test_reliability_is_measured_from_deliveries():
    d = pd.read_csv(ROOT / "data/deliveries.csv")
    rel = supplier_reliability(d)
    expect_delay = {"Domestic plant": 1, "Import": 3}
    for src, (on_time, _, _) in RELIABILITY.items():
        assert abs(rel[src]["on_time"] - on_time) < 0.03 and rel[src]["late_by"] == expect_delay[src], src
    assert R["suppliers"] == {k: dict(onTime=v["on_time"], lateBy=v["late_by"], deliveries=v["deliveries"]) for k, v in rel.items()}
    # The 2026 replay may only use deliveries that had arrived before 2026.
    early = supplier_reliability(d, before="2026-01-01")
    later = d[pd.to_datetime(d.arrived_week) >= "2026-01-01"].index
    wrecked = d.copy()
    wrecked.loc[later, "arrived_week"] = (pd.to_datetime(d.loc[later, "arrived_week"]) + pd.Timedelta(weeks=20)).dt.date.astype(str)
    assert supplier_reliability(wrecked, before="2026-01-01") == early


def test_simulation_keeps_every_unit():
    d = np.full((1, 10), 10.0)
    r = simulate(d, dict(on_hand=np.array([35.0]), weekly=np.array([0.0])), np.array([3]), np.array([1.0]), lambda t: np.zeros(1))
    assert r["lost_units"] == 65 and r["stockout_weeks"] == 7   # 35 units cover 3.5 weeks


def test_simulation_with_a_late_order():
    # 10 a week, 25 in stock, 2-week lead time. One order of 30 placed in week 0, 2 weeks late:
    # it lands in week 4 instead of week 2, so weeks 2 and 3 run short (5 + 10 units lost).
    d = np.full((1, 6), 10.0)
    late = np.zeros((1, 6), int); late[0, 0] = 2
    def target(t):
        return np.array([55.0 if t == 0 else 0.0])
    on_time = simulate(d, dict(on_hand=np.array([25.0]), weekly=np.array([0.0])), np.array([2]), np.array([1.0]), target)
    r = simulate(d, dict(on_hand=np.array([25.0]), weekly=np.array([0.0])), np.array([2]), np.array([1.0]), target, late)
    assert on_time["lost_units"] == 5 and r["lost_units"] == 15     # 25 + 30 = 55 units either way, 60 wanted
    assert r["stockout_weeks"] == 2 and on_time["stockout_weeks"] == 1


@pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")
def test_browser_math_matches_python():
    rels = [None, (0.5, 4)]   # None = the measured rate for the product's supplier type
    cases = list(itertools.product((0.8, 0.95, 0.99), (-0.2, 0.0, 0.3), (0, 2, 6), rels + [(1.0, 0)]))
    js = """const P=require('./web/planner.js'),R=require('./output/results.json'),C=%s;
    console.log(JSON.stringify(R.skus.map(s=>C.map(([a,b,c,r])=>{const rel=r?{onTime:r[0],lateBy:r[1]}:R.suppliers[s.source];
    const p=P.plan(s,R.cv[s.cat],{service:a,demand:b,delay:c},rel);
    return [p.risk,p.short,p.target,p.order]}))))""" % json.dumps(cases)
    out = json.loads(subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    for s, row in zip(R["skus"], out):
        for (a, b, c, r), got in zip(cases, row):
            sup = R["suppliers"][s["source"]]
            on_time, late_by = r if r else (sup["onTime"], sup["lateBy"])
            p = plan_sku(s["fc"], R["cv"][s["cat"]], s["onHand"], s["orders"], s["lead"], s["pallet"], s["price"], a, b, c, on_time, late_by)
            assert got[0] == pytest.approx(p["risk"], abs=1e-6)
            assert got[1] == pytest.approx(p["units_short"], abs=1e-3)
            assert got[2] == pytest.approx(p["target"], rel=1e-6)
            assert got[3] == p["order"]


def test_replay_compares_at_equal_stock():
    from planner.run import at_stock
    rp, cu = R["replay"], R["curve"]
    assert rp["ruleCover"] == 2                       # the usual rule, not one picked to fit the result
    # The headline runs are the same simulations as the curve points, so they faced the same late deliveries.
    assert rp["rule"] == {k: v for k, v in next(q for q in cu["rule"] if q["level"] == 2).items() if k != "level"}
    assert rp["tool"] == {k: v for k, v in next(q for q in cu["tool"] if q["level"] == 0.95).items() if k != "level"}
    # The tool is read off its own curve at exactly the stock the rule holds.
    e = rp["equalStock"]
    assert e["stock_value"] == rp["rule"]["stock_value"]
    xs = [q["stock_value"] for q in cu["tool"]]
    assert e["fill"] == pytest.approx(np.interp(e["stock_value"], xs, [q["fill"] for q in cu["tool"]]))
    assert e["lost_value"] == pytest.approx(np.interp(e["stock_value"], xs, [q["lost_value"] for q in cu["tool"]]))
    # By hand: halfway between two settings gives the halfway result; outside the curve gives nothing.
    toy = [dict(stock_value=10, fill=0.90, lost_value=100), dict(stock_value=20, fill=0.96, lost_value=40)]
    assert at_stock(toy, 15) == dict(stock_value=15, fill=pytest.approx(0.93), lost_value=pytest.approx(70))
    assert at_stock(toy, 25) is None
