"""Run everything: check data, test the models, replay 2026, plan today's orders."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from .checks import clean_sales
from .forecast import H, MODELS, STEP, Panel, all_models, bias, forest, mape, wape
from .inventory import error_by_span, plan_sku, simulate

ROOT = Path(__file__).resolve().parent.parent


def backtest(P, start, end, cache):
    dates, act, fcs = [], [], {m: [] for m in MODELS}
    for o in range(start, end - H + 1, STEP):
        r = all_models(P, o, cache)
        dates.append(o); act.append(P.units[:, o:o + H])
        for m in MODELS:
            fcs[m].append(r[m])
    return dates, np.array(act), {m: np.array(v) for m, v in fcs.items()}


def pick(fcs, choice):
    return np.stack([fcs[m][:, i] for i, m in enumerate(choice)], 1)


def main():
    skus = pd.read_csv(ROOT / "data/skus.csv")
    raw = pd.read_csv(ROOT / "data/sales_raw.csv")
    sales, log = clean_sales(raw, skus)
    P = Panel(sales, skus)
    S = skus.set_index("sku").loc[P.skus]
    lead, price = S.lead_time_weeks.to_numpy(), S.unit_price.to_numpy()
    w25 = int(np.argmax(P.weeks >= "2025-01-01")); w26 = int(np.argmax(P.weeks >= "2026-01-01"))
    cache = {}

    # 1. Decide on 2025 only, then score that decision on 2026.
    _, a25, f25 = backtest(P, w25, w26, cache)
    _, a26, f26 = backtest(P, w26, P.T, cache)
    score25 = {m: wape(a25, f) for m, f in f25.items()}
    best = min(score25, key=score25.get)
    # Would a separate model per SKU be better? Choose on early 2025, check on late 2025.
    half = len(a25) // 2 + 1
    def per_sku(a, f):
        return [min(MODELS, key=lambda m: wape(a[:, i], f[m][:, i])) for i in range(P.n)]
    early = per_sku(a25[:half], {m: f[:half] for m, f in f25.items()})
    late = {m: f[half:] for m, f in f25.items()}
    per_sku_check = dict(per_sku=wape(a25[half:], pick(late, early)), one_model=wape(a25[half:], late[best]))
    choice = per_sku(a25, f25) if per_sku_check["per_sku"] < per_sku_check["one_model"] else [best] * P.n
    f26["chosen"] = pick(f26, choice)
    scores = {m: dict(wape=wape(a26, f), mape=mape(a26, f), bias=bias(a26, f)) for m, f in f26.items()}
    by_cat = {c: dict(base=wape(a26[:, P.cat == c], f26["last_year"][:, P.cat == c]),
                      chosen=wape(a26[:, P.cat == c], f26["chosen"][:, P.cat == c])) for c in np.unique(P.cat)}

    # 2. Replay 2026 week by week using only what was known at the time.
    cv25 = error_by_span(a25, pick(f25, choice), P.cat)
    demand = P.units[:, w26:]
    vint = {}
    for o in range(w26, P.T, STEP):
        r = all_models(P, o, cache)
        vint[o] = np.stack([r[m][i] for i, m in enumerate(choice)])
    avg8 = lambda t: P.units[:, w26 + t - 8:w26 + t].mean(1)
    start = dict(on_hand=5 * avg8(0), weekly=avg8(0))

    def tool(service):
        z = norm.ppf(service)
        def f(t):
            o = w26 + (t // STEP) * STEP
            k = t % STEP
            out = np.zeros(P.n)
            for i in range(P.n):
                mu = vint[o][i, k:k + lead[i] + 1].sum()
                out[i] = mu * (1 + z * cv25[P.cat[i]][lead[i]])
            return out
        return f

    def rule(cover):
        """Common planner rule: last year's sales for the same weeks, plus N weeks of average cover."""
        def f(t):
            o = w26 + t
            ly = np.array([P.units[i, o - 52:o - 52 + lead[i] + 1].sum() for i in range(P.n)])
            return ly + cover * P.units[:, o - 52:o].mean(1)
        return f
    replay = dict(tool=simulate(demand, start, lead, price, tool(0.95)),
                  rule=simulate(demand, start, lead, price, rule(2)))  # 2 weeks of cover ties up about the same stock
    curve = dict(tool=[dict(level=s, **simulate(demand, start, lead, price, tool(s))) for s in (.6, .7, .8, .85, .9, .95, .975, .99)],
                 rule=[dict(level=c, **simulate(demand, start, lead, price, rule(c))) for c in (0, 1, 2, 3, 4, 5, 6, 8, 10)])

    # 3. Plan from today with every week of data.
    r = all_models(P, P.T, cache)
    fc = np.stack([r[m][i] for i, m in enumerate(choice)])
    both_a = np.concatenate([a25, a26]); both_f = np.concatenate([pick(f25, choice), f26["chosen"]])
    cv = error_by_span(both_a, both_f, P.cat)
    stock = pd.read_csv(ROOT / "data/stock.csv").set_index("sku").on_hand
    pos = pd.read_csv(ROOT / "data/open_orders.csv")
    rows, plan = [], []
    for i, sku in enumerate(P.skus):
        s = S.loc[sku]
        orders = [(int(q), int(a)) for q, a in pos[pos.sku == sku][["qty", "arrives_in_weeks"]].to_numpy()]
        p = plan_sku(fc[i], cv[s.category], int(stock[sku]), orders, int(s.lead_time_weeks), int(s.pallet_qty), float(s.unit_price))
        plan.append(dict(sku=sku, name=s["name"], category=s.category, **p))
        rows.append(dict(sku=sku, name=s["name"], cat=s.category, price=float(s.unit_price), lead=int(s.lead_time_weeks),
                         source=s.source, pallet=int(s.pallet_qty), onHand=int(stock[sku]), orders=orders,
                         model=choice[i], wape=round(wape(a26[:, i], f26["chosen"][:, i]), 4),
                         baseWape=round(wape(a26[:, i], f26["last_year"][:, i]), 4),
                         fc=[round(float(x), 2) for x in fc[i]], hist=[int(x) for x in P.units[i, -72:]]))
    plan = pd.DataFrame(plan).sort_values("value_at_risk", ascending=False)
    (ROOT / "output").mkdir(exist_ok=True)
    plan.to_csv(ROOT / "output/order_plan.csv", index=False)
    log.to_csv(ROOT / "output/data_fixes.csv", index=False)
    result = dict(asOf=str((P.weeks[-1] + pd.Timedelta(days=7)).date()), histStart=str(P.weeks[-72].date()),
                  rows=len(raw), fixes=log.issue.value_counts().to_dict(), choice=pd.Series(choice).value_counts().to_dict(),
                  testDates=len(a26), score25=score25, perSkuCheck=per_sku_check, scores=scores, byCat=by_cat, replay=replay, curve=curve,
                  cv={c: [round(float(x), 5) for x in v] for c, v in cv.items()}, skus=rows)
    (ROOT / "output/results.json").write_text(json.dumps(result))
    return result, plan


if __name__ == "__main__":
    res, plan = main()
    print("Data fixes:", res["fixes"])
    print("2025 scores:", {k: round(v, 4) for k, v in res["score25"].items()}, "per-SKU check:", {k: round(v, 4) for k, v in res["perSkuCheck"].items()})
    print("Model picked:", res["choice"])
    for m, s in res["scores"].items():
        print(f"  2026 test  {m:10s} WAPE {s['wape']:.1%}  MAPE {s['mape']:.1%}  bias {s['bias']:+.1%}")
    for k in ("rule", "tool"):
        x = res["replay"][k]
        print(f"  2026 replay {k}: fill {x['fill']:.1%}, average stock ${x['stock_value']:,.0f}, stockout SKU-weeks {x['stockout_weeks']} of {x['sku_weeks']}, lost sales ${x['lost_value']:,.0f}")
    print(plan.head(10)[["sku", "name", "risk", "risk_week", "units_short", "value_at_risk", "order"]].to_string(index=False))
