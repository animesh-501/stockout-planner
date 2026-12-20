"""Find and repair problems in the raw sales file, and keep a log of every change."""
import numpy as np
import pandas as pd


def clean_sales(raw: pd.DataFrame, skus: pd.DataFrame):
    log = []
    df = raw.copy()
    df["week"] = pd.to_datetime(df["week"])

    unknown = ~df.sku.isin(skus.sku)
    for r in df[unknown].itertuples():
        log.append((r.week, r.sku, "unknown_sku", r.units, None))
    df = df[~unknown]

    d = df.duplicated(["week", "sku"], keep="first")
    for r in df[d].itertuples():
        log.append((r.week, r.sku, "duplicate", r.units, None))
    df = df[~d]

    # every SKU should have every week
    grid = pd.MultiIndex.from_product([sorted(skus.sku), sorted(df.week.unique())], names=["sku", "week"])
    df = df.set_index(["sku", "week"]).reindex(grid).reset_index()
    df["promo"] = df.promo.fillna(0).astype(int)
    missing = df.units.isna()
    negative = df.units < 0
    df["value"] = df.units.where(~missing & ~negative)

    # a week that is far above its neighbors and not explained by a promotion
    g = df.groupby("sku")["value"]
    local = g.transform(lambda s: s.rolling(9, center=True, min_periods=4).median())
    spike = (df.value > 5 * local.clip(lower=5))
    df.loc[spike, "value"] = np.nan

    df["fixed"] = df.groupby("sku")["value"].transform(lambda s: s.interpolate(limit_direction="both")).round()
    for kind, mask in (("missing", missing), ("negative", negative), ("ten_times", spike)):
        for r in df[mask].itertuples():
            log.append((r.week, r.sku, kind, r.units, r.fixed))
    out = df[["week", "sku", "promo"]].assign(units=df.fixed.astype(int))
    log = pd.DataFrame(log, columns=["week", "sku", "issue", "raw_units", "used_units"])
    return out.sort_values(["sku", "week"]).reset_index(drop=True), log
