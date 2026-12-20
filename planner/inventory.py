"""Turn a forecast and its past errors into stockout risk and an order quantity."""
import itertools
import math
import numpy as np
import pandas as pd
from scipy.stats import norm


def order_target(p, mu1, sd1, mu2, sd2, service):
    """Stock level that covers demand with probability `service` when the new order is
    on time (probability p, demand mu1 +- sd1) or late (demand mu2 +- sd2).

    Solves p*cdf((T-mu1)/sd1) + (1-p)*cdf((T-mu2)/sd2) = service by 80 halvings between
    the two single-case targets. Works on arrays. web/planner.js does the same steps.
    """
    z = norm.ppf(service)
    a, b = mu1 + z * sd1, mu2 + z * sd2
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    for _ in range(80):
        m = (lo + hi) / 2
        low = p * norm.cdf((m - mu1) / sd1) + (1 - p) * norm.cdf((m - mu2) / sd2) < service
        lo, hi = np.where(low, m, lo), np.where(low, hi, m)
    return (lo + hi) / 2


def plan_sku(fc, cv, on_hand, orders, lead, pallet, price, service=0.95, demand_change=0.0, delay=0,
             on_time=1.0, late_by=0):
    """Plan one SKU.

    fc       weekly forecast, week 0 = next week
    cv       cv[k] = typical % error of the forecast summed over k+1 weeks (from the backtest)
    orders   list of (qty, arrives_in_weeks); arrives_in_weeks=1 means usable in week index 1 if on time
    delay    extra weeks added to open orders and to the new order (the page's what-if slider)
    on_time  share of this supplier's orders that arrive on time; the rest arrive `late_by` weeks late.
             Each order is late or not independently. on_time=1 or late_by=0 gives the old results exactly.
    """
    fc = np.asarray(fc, float) * (1 + demand_change)
    lead = lead + delay
    if lead + late_by >= len(fc):
        raise ValueError(f"forecast covers {len(fc)} weeks but lead + delay + late_by needs {lead + late_by + 1}")
    cum = np.cumsum(fc)
    # Every on-time/late combination of the open orders, with its probability.
    cases = []
    p_on = 1.0 if late_by == 0 else on_time      # no delay: every combination is the same, so use one
    for late in itertools.product((0, 1), repeat=len(orders)):
        prob = math.prod(1 - p_on if x else p_on for x in late)
        if prob > 0:
            cases.append((prob, [(q, a + delay + late_by * x) for (q, a), x in zip(orders, late)]))
    worst, worst_week, short = 0.0, None, 0.0
    # Until a new order can land (week index `lead`) we live on stock and open orders.
    for w in range(lead):
        mu, sd = cum[w], max(cum[w] * cv[w], 1e-9)
        risk = gap = 0.0
        for prob, arrivals in cases:
            have = on_hand + sum(q for q, a in arrivals if a <= w)
            z = (have - mu) / sd
            tail = norm.sf(z)
            risk += prob * tail
            gap += prob * sd * (norm.pdf(z) - z * tail)
        risk = float(risk)
        if risk > worst + 1e-12:
            worst, worst_week = risk, w
        short = max(short, gap)
    # A weekly review means this order has to cover the lead time plus one week,
    # or plus `late_by` more weeks if it arrives late.
    if on_time >= 1 or late_by == 0:
        mu, sd = cum[lead], cum[lead] * cv[lead]
        safety = norm.ppf(service) * sd
        target = mu + safety
    else:
        mu1, mu2 = cum[lead], cum[lead + late_by]
        sd1, sd2 = max(mu1 * cv[lead], 1e-9), max(mu2 * cv[lead + late_by], 1e-9)
        target = float(order_target(on_time, mu1, sd1, mu2, sd2, service))
        mu = on_time * mu1 + (1 - on_time) * mu2
        safety = target - mu
    position = on_hand + sum(q for q, _ in orders)
    need = max(0.0, target - position)
    order = math.ceil(round(need / pallet, 9)) * pallet
    return dict(risk=worst, risk_week=worst_week, units_short=short, value_at_risk=short * price,
                demand=mu, safety=safety, target=target, position=position, order=int(order))


def supplier_reliability(deliveries, before=None):
    """{source: dict(on_time, late_by, deliveries)} measured from past deliveries.

    on_time: share that arrived by the promised week. late_by: median whole weeks late among
    the late ones (at least 1). `before` keeps only deliveries that arrived before that date,
    so a replay of the past never sees later deliveries.
    """
    d = deliveries.copy()
    for c in ("promised_week", "arrived_week"):
        d[c] = pd.to_datetime(d[c])
    if before is not None:
        d = d[d.arrived_week < pd.Timestamp(before)]
    d["weeks_late"] = ((d.arrived_week - d.promised_week).dt.days // 7).clip(lower=0)
    out = {}
    for src, g in d.groupby("source"):
        late = g.weeks_late[g.weeks_late > 0]
        out[src] = dict(on_time=float((g.weeks_late == 0).mean()),
                        late_by=max(1, int(round(late.median()))) if len(late) else 1, deliveries=len(g))
    return out


def error_by_span(actuals, forecasts, cats):
    """cv[category][k]: root-mean-square % error of demand summed over k+1 weeks.

    actuals, forecasts: (dates, skus, weeks). Measured, not assumed: errors in
    neighboring weeks move together, so the textbook sqrt(lead time) rule is too low.
    """
    ca, cf = actuals.cumsum(2), forecasts.cumsum(2)
    e = (ca - cf) / np.maximum(cf, 1)
    return {c: np.sqrt((e[:, cats == c] ** 2).mean((0, 1))) for c in np.unique(cats)}


def simulate(demand, start, lead, price, target_fn, late=None):
    """Run weekly ordering against real demand. demand: (skus, weeks). Returns results dict.

    late: (skus, weeks) whole weeks that the order placed in each week arrives late (default none).
    """
    n, T = demand.shape
    late = np.zeros((n, T), int) if late is None else late
    on_hand = start["on_hand"].astype(float).copy()
    pipe = np.zeros((n, T + 60))
    for i in range(n):
        pipe[i, 1:lead[i]] = start["weekly"][i]
    sold = np.zeros((n, T)); held = np.zeros((n, T))
    for t in range(T):
        on_hand += pipe[:, t]
        pos = on_hand + pipe[:, t + 1:].sum(1)
        q = np.maximum(0, target_fn(t) - pos)
        pipe[np.arange(n), t + lead + late[:, t]] += q
        sold[:, t] = np.minimum(on_hand, demand[:, t])
        on_hand -= sold[:, t]
        held[:, t] = on_hand
    return dict(fill=sold.sum() / demand.sum(), stock_value=(held * price[:, None]).sum(0).mean(),
                stockout_weeks=int((sold < demand).sum()), sku_weeks=n * T,
                lost_units=int((demand - sold).sum()), lost_value=float(((demand - sold) * price[:, None]).sum()))
