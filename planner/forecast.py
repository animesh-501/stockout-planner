"""Four ways to forecast weekly demand, tested the same way.

  last_year  - same week last year (the baseline to beat)
  smoothing  - seasonal index times a smoothed recent level
  forest     - random forest on the ratio of demand to the recent level
  blend      - plain average of smoothing and forest
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

H = 26           # weeks ahead: longest lead (11) + delay slider (6) + typical import delay (3), with room
STEP = 4         # weeks between forecast dates
MODELS = ["last_year", "smoothing", "forest", "blend"]


class Panel:
    """Sales as arrays: units[sku, week]. `o` below means 'data up to, not including, week o'."""

    def __init__(self, sales, skus):
        u = sales.pivot(index="sku", columns="week", values="units")
        p = sales.pivot(index="sku", columns="week", values="promo")
        self.skus = list(u.index)
        self.weeks = pd.DatetimeIndex(u.columns)
        self.units = u.to_numpy(float).copy()
        self.promo = p.loc[u.index].to_numpy(float).copy()
        cat = skus.set_index("sku").category.loc[self.skus]
        self.cat = cat.to_numpy()
        self.cat_id = pd.factorize(self.cat)[0]
        self.n, self.T = self.units.shape

    def woy(self, idx):
        """Week of year 0-51 for column numbers, including future ones."""
        idx = np.asarray(idx)
        dates = self.weeks[0] + pd.to_timedelta(idx * 7, unit="D")
        return np.minimum(pd.DatetimeIndex(dates).isocalendar().week.to_numpy().astype(int), 52) - 1


def last_year(P, o):
    return np.stack([P.units[:, o + h - 52] for h in range(H)], 1)


def seasonal_index(P, o):
    """Week-of-year index per SKU, pulled halfway towards its category, using only data before o."""
    years = o // 52
    hist = P.units[:, o - years * 52:o]
    w = P.woy(np.arange(o - years * 52, o))
    level = np.stack([hist[:, y * 52:(y + 1) * 52].mean(1) for y in range(years)], 1)
    ratio = hist / np.repeat(level, 52, axis=1).clip(1)
    ratio = ratio / np.where(P.promo[:, o - years * 52:o] > 0, 1.4, 1.0)
    idx = np.ones((P.n, 52))
    for k in range(52):
        m = w == k
        if m.any():
            idx[:, k] = ratio[:, m].mean(1)
    pad = np.concatenate([idx[:, -2:], idx, idx[:, :2]], 1)
    idx = np.stack([pad[:, i:i + 5].mean(1) for i in range(52)], 1)
    for c in np.unique(P.cat_id):
        m = P.cat_id == c
        idx[m] = 0.5 * idx[m] + 0.5 * idx[m].mean(0)
    return (idx / idx.mean(1, keepdims=True)).clip(0.1)


def level_now(P, o, idx, alpha=0.15, back=40):
    w = P.woy(np.arange(o - back, o))
    des = P.units[:, o - back:o] / idx[:, w] / np.where(P.promo[:, o - back:o] > 0, 1.4, 1.0)
    wt = (1 - alpha) ** np.arange(back)[::-1]
    return (des * wt).sum(1) / wt.sum()


def smoothing(P, o):
    idx = seasonal_index(P, o)
    lev = level_now(P, o, idx)
    return lev[:, None] * idx[:, P.woy(np.arange(o, o + H))]


def _features(P, o):
    idx = seasonal_index(P, o)
    slow, fast = level_now(P, o, idx, 0.06), level_now(P, o, idx, 0.3)
    base = level_now(P, o, idx).clip(1)
    w = P.woy(np.arange(o, o + H))
    rows = []
    for h in range(H):
        ly = P.units[:, o + h - 52]
        around = P.units[:, o + h - 54:o + h - 49].mean(1)
        rows.append(np.column_stack([
            np.full(P.n, h), np.full(P.n, np.sin(2 * np.pi * w[h] / 52)), np.full(P.n, np.cos(2 * np.pi * w[h] / 52)),
            P.cat_id, idx[:, w[h]], ly / base, around / base, fast / base, slow / base,
            P.promo[:, o + h - 52]]))
    return np.stack(rows, 1), base          # (n, H, features)


def forest(P, o, cache):
    X, y = [], []
    for t in range(104, o - H + 1, STEP):   # only targets fully known before o
        if t not in cache:
            cache[t] = _features(P, t)
        f, base = cache[t]
        X.append(f.reshape(-1, f.shape[-1]))
        y.append((P.units[:, t:t + H] / base[:, None]).reshape(-1))
    m = RandomForestRegressor(150, min_samples_leaf=12, max_features=0.5, n_jobs=-1, random_state=0)
    m.fit(np.concatenate(X), np.concatenate(y))
    f, base = _features(P, o)
    return m.predict(f.reshape(-1, f.shape[-1])).reshape(P.n, H) * base[:, None]


def all_models(P, o, cache):
    s, f = smoothing(P, o), forest(P, o, cache)
    return {"last_year": last_year(P, o), "smoothing": s, "forest": f, "blend": (s + f) / 2}


def wape(actual, fc):
    return np.abs(actual - fc).sum() / actual.sum()


def bias(actual, fc):
    return (fc - actual).sum() / actual.sum()


def mape(actual, fc):
    m = actual > 0
    return (np.abs(actual - fc)[m] / actual[m]).mean()
