"""Turn the Futbin price history into model-ready tables.

Input: data/price_history.jsonl, one row per card with pc_points = [[ms, price], ...].
A price of 0 means Futbin had no price at that time and is treated as missing.

- daily_prices:       card x UTC day, the median price that day ("the price on a day")
- card_summary:       one row per card with the median / min / max / last price (the median-price target)
- direction_samples:  one row per (card, day, horizon) with features known on that day and whether the
                      price was lower or higher `h` days later

Every feature on day t uses prices up to and including day t only, so nothing looks ahead.
"""
import json

import numpy as np
import pandas as pd

HISTORY = "data/price_history.jsonl"
HORIZONS = (1, 3, 7)
DEAD_BAND = 0.02  # |log change| below this counts as "flat": not up, not down, not scored


def load_points(path=HISTORY):
    """Long table (player_id, ts, price). Keeps the latest scrape per card."""
    latest = {}
    for line in open(path):
        r = json.loads(line)
        if r["player_id"] not in latest or r["scraped_at"] > latest[r["player_id"]]["scraped_at"]:
            latest[r["player_id"]] = r
    recs = [(pid, t, p) for pid, r in latest.items() for t, p in r["pc_points"]]
    df = pd.DataFrame(recs, columns=["player_id", "ts_ms", "price"])
    df["player_id"] = df["player_id"].astype(str)
    df["ts"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df["price"] = df["price"].astype(float).where(df["price"] > 0)
    return df.drop(columns="ts_ms")


def daily_prices(points):
    """Median price per card per UTC day. A trailing partial day (e.g. a pull at 13:00) is dropped."""
    d = points.assign(date=points["ts"].dt.floor("D").dt.tz_localize(None))
    table = d.groupby(["player_id", "date"])["price"].median().unstack("date")
    n = d.groupby("date")["ts"].nunique()
    if len(n) > 1 and n.iloc[-1] < 0.9 * n.iloc[-2]:
        table = table.iloc[:, :-1]
    return table


def card_summary(points, days=14):
    """Median, min, max and last price over the last `days` days, per card."""
    w = points.dropna(subset=["price"]).sort_values("ts")
    w = w[w["ts"] > w["ts"].max() - pd.Timedelta(days=days)]
    g = w.groupby("player_id")["price"]
    return pd.DataFrame({"median_price": g.median(), "min_price": g.min(),
                         "max_price": g.max(), "last_price": g.last(), "n_points": g.size()})


def _price_features(daily):
    """Dict of name -> (card x day) frames, each using only data up to that day."""
    L = np.log(daily)
    T = daily.T  # day x card, for rolling windows
    f = {"lp0": L}
    for k in (1, 3, 7):
        f[f"ret{k}"] = L - L.shift(k, axis=1)
    f["dev7"] = L - np.log(T.rolling(7, min_periods=4).median().T)
    f["dev14"] = L - np.log(T.rolling(14, min_periods=7).median().T)
    f["vol7"] = L.diff(axis=1).T.rolling(7, min_periods=4).std().T
    lo, hi = T.rolling(14, min_periods=7).min().T, T.rolling(14, min_periods=7).max().T
    f["pos14"] = ((daily - lo) / (hi - lo)).where(hi > lo, 0.5)
    f["days_since_high"] = T.rolling(14, min_periods=7).apply(
        lambda x: len(x) - 1 - np.nanargmax(x), raw=True).T
    return f


def feature_table(daily):
    """Features known at the end of each (card, day), including the latest day, which has no outcome yet."""
    feats = _price_features(daily)
    mkt = {f"mkt_{k}": feats[k].median(axis=0) for k in ("ret1", "ret3", "ret7", "dev7")}
    base = pd.DataFrame({k: v.stack(future_stack=True) for k, v in feats.items()})
    base.index.names = ["player_id", "date"]
    base = base.reset_index()
    base["dow"] = base["date"].dt.dayofweek
    for k, s in mkt.items():
        base[k] = base["date"].map(s)
    return base[base["lp0"].notna()]


def direction_samples(daily, horizons=HORIZONS, dead_band=DEAD_BAND):
    """One row per (card, day, horizon) whose outcome is known. `down` is 1 if the price fell by more than
    the dead band, 0 if it rose by more, NaN if it stayed flat. `end_date` is when the outcome becomes
    known, so a time split can keep training outcomes from overlapping the test period."""
    base = feature_table(daily)
    L = np.log(daily)
    out = []
    for h in horizons:
        chg = (L.shift(-h, axis=1) - L).stack(future_stack=True).rename("chg").reset_index()
        chg.columns = ["player_id", "date", "chg"]
        s = base.merge(chg, on=["player_id", "date"])
        s = s[s["chg"].notna()].copy()
        s["horizon"] = h
        s["end_date"] = s["date"] + pd.Timedelta(days=h)
        s["down"] = np.select([s["chg"] < -dead_band, s["chg"] > dead_band], [1.0, 0.0], default=np.nan)
        out.append(s)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    pts = load_points()
    d = daily_prices(pts)
    s = direction_samples(d)
    print(f"{pts['player_id'].nunique()} cards, {d.shape[1]} days ({d.columns.min().date()} to {d.columns.max().date()})")
    print(card_summary(pts)["median_price"].describe().round(0).to_string())
    print(s.groupby("horizon")["down"].agg(["size", "count", "mean"]).rename(
        columns={"size": "samples", "count": "scored", "mean": "share_down"}).round(3).to_string())
