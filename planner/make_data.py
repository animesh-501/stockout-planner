"""Create made-up sales, stock, purchase-order and delivery data for a seasonal outdoor range.

Nothing here comes from a real company. Errors are planted on purpose so the
data checks in checks.py have something real to find.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 7
DELIVERY_SEED = 11   # separate generator, so adding deliveries leaves the other files unchanged
WEEKS = pd.date_range("2022-01-03", "2026-12-07", freq="W-MON")
OUT = Path(__file__).resolve().parent.parent / "data"

# category: (peak week of year, how peaky, width in weeks, price range, weekly volume range)
CATS = {
    "Sheds":             (18, 1.9, 7, (380, 1150), (25, 110)),
    "Deck boxes":        (19, 1.6, 7, (80, 230), (120, 520)),
    "Patio furniture":   (21, 2.6, 6, (60, 340), (90, 420)),
    "Garden planters":   (17, 2.2, 5, (30, 95), (140, 600)),
    "Indoor storage":    (2, 0.6, 5, (40, 160), (110, 380)),
}
NAMES = {
    "Sheds": ["Shed 4x6", "Shed 6x8", "Shed 7x7", "Shed 8x10", "Bin store low", "Bin store tall", "Tool tower", "Bike store"],
    "Deck boxes": ["Deck box 80 gal", "Deck box 120 gal", "Deck box 150 gal", "Deck box 230 gal", "Bench box 2-seat", "Bench box 3-seat", "Cushion box", "Side box"],
    "Patio furniture": ["Lounge chair", "Rocker", "Dining chair 4pk", "Dining table", "Side table", "Sofa set 4pc", "Cooler table", "Sun lounger"],
    "Garden planters": ["Raised bed S", "Raised bed L", "Planter tall", "Planter square", "Rail planter", "Herb table", "Planter bench", "Pot set 3pk"],
    "Indoor storage": ["Cabinet base", "Cabinet tall", "Shelving 4-tier", "Shelving 5-tier", "Tote 27 gal 4pk", "Workbench", "Laundry sorter", "Drawer tower"],
}

# Made-up supplier reliability: share of orders on time, then how late the late ones are.
# Domestic plant: late ones 1-2 weeks (median 1). Import: late ones 1-6 weeks (median 3).
RELIABILITY = {
    "Domestic plant": (0.90, [1, 2], [0.7, 0.3]),
    "Import":         (0.75, [1, 2, 3, 4, 5, 6], [0.10, 0.15, 0.30, 0.20, 0.15, 0.10]),
}


def weeks_late(source, rng, size):
    """Draw how many weeks late each order is (0 = on time), using the made-up rates."""
    on_time, late, probs = RELIABILITY[source]
    return np.where(rng.random(size) < on_time, 0, rng.choice(late, size, p=probs))


def deliveries(skus, rng):
    """Past deliveries: about one order every 4 weeks per SKU, each arriving on time or late."""
    rows = []
    for s in skus.itertuples():
        for o in range(int(rng.integers(0, 4)), len(WEEKS), 4):
            promised = o + s.lead_time_weeks
            arrived = promised + int(weeks_late(s.source, rng, 1)[0])
            if arrived < len(WEEKS):          # only deliveries that have already arrived
                rows.append((s.sku, s.source, WEEKS[o].date(), WEEKS[promised].date(), WEEKS[arrived].date()))
    return pd.DataFrame(rows, columns=["sku", "source", "order_week", "promised_week", "arrived_week"])


def build():
    rng = np.random.default_rng(SEED)
    woy = WEEKS.isocalendar().week.to_numpy().astype(float)
    years = WEEKS.year.to_numpy()
    skus, sales, n = [], [], 0
    spring_shift = {y: rng.normal(0, 1.4) for y in range(2022, 2027)}  # early or late spring
    for cat, (peak, amp, width, price_r, vol_r) in CATS.items():
        for name in NAMES[cat]:
            n += 1
            sku = f"SKU-{n:03d}"
            price = round(rng.uniform(*price_r), 2)
            base = rng.uniform(*vol_r)
            imported = rng.random() < 0.4
            lead = int(rng.integers(8, 12)) if imported else int(rng.integers(3, 7))
            skus.append(dict(sku=sku, name=name, category=cat, unit_price=price,
                             lead_time_weeks=lead, source="Import" if imported else "Domestic plant",
                             pallet_qty=int(rng.choice([4, 6, 12, 20, 24]))))
            pk = peak + rng.normal(0, 1.0)
            a = amp * rng.uniform(0.75, 1.25)
            growth = rng.normal(0.04, 0.07)
            step_at = rng.integers(120, 235) if rng.random() < 0.2 else None  # listing won or lost
            step = rng.choice([0.65, 1.4])
            promo = np.zeros(len(WEEKS), int)
            for y in range(2022, 2027):
                for p in rng.choice(np.arange(8, 48), 3, replace=False):
                    promo[(years == y) & (np.abs(woy - p) < 1)] = 1
            lift = rng.uniform(1.25, 1.75)
            for i, wk in enumerate(WEEKS):
                d = (woy[i] - pk - spring_shift[years[i]] + 26) % 52 - 26
                mu = base * (1 + a * np.exp(-0.5 * (d / width) ** 2)) * (1 + growth) ** (i / 52)
                if step_at is not None and i >= step_at:
                    mu *= step
                if promo[i]:
                    mu *= lift
                r = 14.0  # over-dispersion: real sales vary more than Poisson
                units = rng.negative_binomial(r, r / (r + mu))
                sales.append((wk, sku, int(units), int(promo[i])))
    skus = pd.DataFrame(skus)
    sales = pd.DataFrame(sales, columns=["week", "sku", "units", "promo"])

    # stock position today: sized around last year's sales for the weeks ahead, some short, some long
    units = sales.pivot(index="sku", columns="week", values="units")
    stock, pos = [], []
    for s in skus.itertuples():
        ahead = units.loc[s.sku].to_numpy()[-52:-52 + s.lead_time_weeks + 1].sum()
        cover = ahead * rng.uniform(0.75, 1.75)
        k = int(rng.integers(0, 3))
        on_hand = cover * (1 if k == 0 else rng.uniform(0.45, 0.8))
        stock.append((s.sku, int(on_hand)))
        for _ in range(k):
            pos.append((s.sku, max(1, round((cover - on_hand) / k / s.pallet_qty)) * s.pallet_qty,
                        int(rng.integers(1, s.lead_time_weeks))))
    stock = pd.DataFrame(stock, columns=["sku", "on_hand"])
    pos = pd.DataFrame(pos, columns=["sku", "qty", "arrives_in_weeks"])
    clean = sales.copy()

    # planted errors
    dirty = sales.copy()
    dup = dirty.sample(25, random_state=1)
    neg = dirty.drop(dup.index).sample(12, random_state=2).index
    big = dirty[dirty.units > 40].drop(dup.index, errors="ignore").drop(neg, errors="ignore").sample(8, random_state=3).index
    gone = dirty.drop(dup.index).drop(neg).drop(big).sample(30, random_state=4).index
    dirty.loc[neg, "units"] *= -1
    dirty.loc[neg, "units"] = dirty.loc[neg, "units"].where(dirty.loc[neg, "units"] < 0, -5)
    dirty.loc[big, "units"] *= 10                      # extra zero typed in
    dirty = pd.concat([dirty.drop(gone), dup]).sample(frac=1, random_state=5)
    OUT.mkdir(exist_ok=True)
    planted = pd.concat([dirty.loc[[]],
                         sales.loc[neg].assign(error="negative"), sales.loc[big].assign(error="ten_times"),
                         sales.loc[gone].assign(error="missing"), dup.assign(error="duplicate")])
    dirty.to_csv(OUT / "sales_raw.csv", index=False)
    clean.to_csv(OUT / "sales_truth.csv", index=False)
    planted.to_csv(OUT / "planted_errors.csv", index=False)
    skus.to_csv(OUT / "skus.csv", index=False)
    stock.to_csv(OUT / "stock.csv", index=False)
    pos.to_csv(OUT / "open_orders.csv", index=False)
    deliveries(skus, np.random.default_rng(DELIVERY_SEED)).to_csv(OUT / "deliveries.csv", index=False)


if __name__ == "__main__":
    build()
    print("sample data written to", OUT)
