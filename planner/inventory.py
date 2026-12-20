"""Turn a forecast and its past errors into stockout risk and an order quantity."""
import math
import numpy as np
from scipy.stats import norm


def plan_sku(fc, cv, on_hand, orders, lead, pallet, price, service=0.95, demand_change=0.0, delay=0):
    """Plan one SKU.

    fc      weekly forecast, week 0 = next week
    cv      cv[k] = typical % error of the forecast summed over k+1 weeks (from the backtest)
    orders  list of (qty, arrives_in_weeks); arrives_in_weeks=1 means usable in week index 1
    delay   extra weeks added to open orders and to the new order
    """
    fc = np.asarray(fc, float) * (1 + demand_change)
    lead = lead + delay
    cum = np.cumsum(fc)
    worst, worst_week, short = 0.0, None, 0.0
    # Until a new order can land (week index `lead`) we live on stock and open orders.
    for w in range(lead):
        have = on_hand + sum(q for q, a in orders if a + delay <= w)
        mu, sd = cum[w], max(cum[w] * cv[w], 1e-9)
        z = (have - mu) / sd
        risk = float(norm.sf(z))
        if risk > worst + 1e-12:
            worst, worst_week = risk, w
        short = max(short, sd * (norm.pdf(z) - z * norm.sf(z)))
    # A weekly review means this order has to cover the lead time plus one week.
    mu, sd = cum[lead], cum[lead] * cv[lead]
    safety = norm.ppf(service) * sd
    target = mu + safety
    position = on_hand + sum(q for q, _ in orders)
    need = max(0.0, target - position)
    order = math.ceil(round(need / pallet, 9)) * pallet
    return dict(risk=worst, risk_week=worst_week, units_short=short, value_at_risk=short * price,
                demand=mu, safety=safety, target=target, position=position, order=int(order))


def error_by_span(actuals, forecasts, cats):
    """cv[category][k]: root-mean-square % error of demand summed over k+1 weeks.

    actuals, forecasts: (dates, skus, weeks). Measured, not assumed: errors in
    neighboring weeks move together, so the textbook sqrt(lead time) rule is too low.
    """
    ca, cf = actuals.cumsum(2), forecasts.cumsum(2)
    e = (ca - cf) / np.maximum(cf, 1)
    return {c: np.sqrt((e[:, cats == c] ** 2).mean((0, 1))) for c in np.unique(cats)}


def simulate(demand, start, lead, price, target_fn):
    """Run weekly ordering against real demand. demand: (skus, weeks). Returns results dict."""
    n, T = demand.shape
    on_hand = start["on_hand"].astype(float).copy()
    pipe = np.zeros((n, T + 60))
    for i in range(n):
        pipe[i, 1:lead[i]] = start["weekly"][i]
    sold = np.zeros((n, T)); held = np.zeros((n, T))
    for t in range(T):
        on_hand += pipe[:, t]
        pos = on_hand + pipe[:, t + 1:].sum(1)
        q = np.maximum(0, target_fn(t) - pos)
        pipe[np.arange(n), t + lead] += q
        sold[:, t] = np.minimum(on_hand, demand[:, t])
        on_hand -= sold[:, t]
        held[:, t] = on_hand
    return dict(fill=sold.sum() / demand.sum(), stock_value=(held * price[:, None]).sum(0).mean(),
                stockout_weeks=int((sold < demand).sum()), sku_weeks=n * T,
                lost_units=int((demand - sold).sum()), lost_value=float(((demand - sold) * price[:, None]).sum()))
