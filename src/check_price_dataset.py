"""Self-check for price_dataset and the direction model's time split, on synthetic histories.
No network and no real data.

Run:  PYTHONPATH=src .venv/bin/python src/check_price_dataset.py
"""
import json
import os
import shutil

import numpy as np
import pandas as pd

import price_dataset as pdset

D = "data/_check_tmp"
shutil.rmtree(D, ignore_errors=True)
os.makedirs(D)
DAY = 86_400_000
T0 = int(pd.Timestamp("2026-10-01", tz="UTC").timestamp() * 1000)


def card(pid, daily, hourly_last=None, scraped="2026-10-20T10:00:00"):
    """daily: price at 00:00 on each day. hourly_last: extra hourly prices on the day after the last."""
    pts = [[T0 + i * DAY, p] for i, p in enumerate(daily)]
    day = T0 + len(daily) * DAY
    pts += [[day + h * 3_600_000, p] for h, p in enumerate(hourly_last or [])]
    return {"player_id": pid, "fb_id": pid, "pc_points": pts, "scraped_at": scraped}


n = 20
rows = [
    card("up", [1000 * 1.1 ** i for i in range(n)]),                      # rises 10% a day
    card("down", [5000 * 0.9 ** i for i in range(n)]),                    # falls 10% a day
    card("flat", [3000] * n),                                             # never moves
    card("gap", [2000 + i for i in range(n)]),                            # has one 0-price point
    card("old", [1] * n, scraped="2026-10-01T00:00:00"),                  # superseded by the next row
    card("old", [800] * n, scraped="2026-10-20T00:00:00"),
]
rows[3]["pc_points"][5][1] = 0  # Futbin's "no price"
with open(f"{D}/h.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)

pts = pdset.load_points(f"{D}/h.jsonl")
assert pts[pts.player_id == "old"]["price"].eq(800).all(), "latest scrape must win"
assert pts["price"].isna().sum() == 1, "a 0 price becomes missing"

daily = pdset.daily_prices(pts)
assert daily.shape[1] == n
assert np.isnan(daily.loc["gap", daily.columns[5]]) and daily.loc["gap", daily.columns[6]] == 2006

# a full hourly day: median of the hours
h = [100 + i for i in range(24)]
tmp = pd.DataFrame({"player_id": "x", "ts": pd.to_datetime([T0 + i * 3_600_000 for i in range(24)], unit="ms", utc=True),
                    "price": [float(v) for v in h]})
assert pdset.daily_prices(tmp).iloc[0, 0] == np.median(h), "daily price is the median of the day's points"

# a trailing partial day (14 of 24 hours) is dropped; a full one is kept
hrs = lambda days: pd.to_datetime([T0 + i * 3_600_000 for i in range(days)], unit="ms", utc=True)
full = pd.DataFrame({"player_id": "x", "ts": hrs(48 + 14), "price": 1.0})
assert pdset.daily_prices(full).shape[1] == 2, "partial trailing day must be dropped"
assert pdset.daily_prices(full.iloc[:48]).shape[1] == 2, "complete days must stay"

# card_summary: median over the last 14 days
s = pdset.card_summary(pts)
assert s.loc["flat", "median_price"] == 3000 and s.loc["old", "median_price"] == 800
assert s.loc["up", "min_price"] < s.loc["up", "median_price"] < s.loc["up", "max_price"]

# direction labels
smp = pdset.direction_samples(daily, horizons=(1, 3))
get = lambda pid, h: smp[(smp.player_id == pid) & (smp.horizon == h)]
assert get("up", 1)["down"].eq(0).all(), "rising card: never down"
assert get("down", 3)["down"].eq(1).all(), "falling card: always down"
assert get("flat", 1)["down"].isna().all(), "unchanged card: flat, not scored"
assert (smp["end_date"] - smp["date"]).dt.days.eq(smp["horizon"]).all(), "end_date = date + horizon"
assert smp["date"].max() <= daily.columns[-2], "no sample may use a day whose outcome is beyond the data"

# no look-ahead: changing prices after day j must not change any feature on or before day j
j = 12
cut = daily.columns[j]
future = daily.copy()
future.iloc[:, j + 1:] = future.iloc[:, j + 1:] * 5
a = pdset.direction_samples(daily, horizons=(1,))
b = pdset.direction_samples(future, horizons=(1,))
feat = [c for c in a.columns if c not in ("chg", "down", "end_date")]
a, b = a[a["date"] <= cut], b[b["date"] <= cut]
keys = ["player_id", "date"]
m = a.merge(b, on=keys, suffixes=("_a", "_b"))
for c in feat:
    if c in keys:
        continue
    x, y = m[c + "_a"].astype(float), m[c + "_b"].astype(float)
    assert np.allclose(x.fillna(-9), y.fillna(-9)), f"feature {c} changed when only future prices changed"

# the latest day has features but no outcome, so it can be predicted but never trained on
ft = pdset.feature_table(daily)
assert ft["date"].max() == daily.columns[-1] and smp["date"].max() < daily.columns[-1]

# walk-forward split: training outcomes must be known before the test start
import direction
start = daily.columns[10]
tr = direction.train_before(smp, 1, start)
assert len(tr) and tr["end_date"].max() < start, "training outcomes must end before the test start"
assert not (smp[(smp.horizon == 1) & (smp.date >= start - pd.Timedelta(days=1)) & smp.down.notna()]
            .index.isin(tr.index)).any(), "a sample whose outcome is unknown at the test start leaked into training"

shutil.rmtree(D)
print("price dataset check: ok")
