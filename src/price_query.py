"""Look up a card's price on a given day and the model's call on whether it goes down next.

Run:  PYTHONPATH=src .venv/bin/python src/price_query.py "Haaland" [--date 2026-10-20] [--h 1] [--id PLAYER_ID]

The price is the median of that UTC day's Futbin PC prices. The call comes from a price-only model
trained on outcomes that were already known by the end of that day, so asking about a past day never
uses what happened afterwards. Only the 1-day call has a tested edge (see direction.py); 3 and 7 day
calls are shown but flagged.
"""
import sys

import numpy as np
import pandas as pd

from direction import PRICE, fit_predict
from kaggle_players import load_players, norm_name
from price_dataset import card_summary, daily_prices, direction_samples, feature_table, load_points


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def pick_card(query, kg, daily, pid=None):
    kg = kg[kg["player_id"].isin(daily.index)]
    if pid:
        return kg[kg["player_id"] == pid]
    q = norm_name(query)
    return kg[kg["name_key"].str.contains(q) | kg["full_name_key"].str.contains(q)]


def main():
    query = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ""
    h = int(arg("--h", 1))
    pts = load_points()
    daily = daily_prices(pts)
    kg = load_players()
    hit = pick_card(query, kg, daily, arg("--id"))
    if hit.empty:
        sys.exit(f"no card with price history matches '{query}'")
    if len(hit) > 1:
        print("several cards match, pass --id:")
        print(hit[["player_id", "name", "overall_rating", "position"]].to_string(index=False))
        return
    c = hit.iloc[0]
    row = daily.loc[c["player_id"]]
    date = pd.Timestamp(arg("--date", row.index[-1]))
    if date not in row.index:
        sys.exit(f"no price for {date.date()}; history covers {row.index[0].date()} to {row.index[-1].date()}")
    p0 = row[date]
    print(f"{c['name']} ({c['overall_rating']} {c['position']}), {date.date()} {date.day_name()}")
    if np.isnan(p0):
        sys.exit("  no price recorded that day")
    ago = lambda k: row.get(date - pd.Timedelta(days=k))
    print(f"  price on the day:  {p0:,.0f}")
    for k in (1, 3, 7):
        v = ago(k)
        if v is not None and not np.isnan(v):
            print(f"  {k}d earlier:        {v:,.0f}  ({(p0 / v - 1) * 100:+.1f}% to the day)")
    window = row[(row.index > date - pd.Timedelta(days=14)) & (row.index <= date)].dropna()
    print(f"  14d to that day:   median {window.median():,.0f}, range {window.min():,.0f} - {window.max():,.0f}")

    samples = direction_samples(daily)
    ft = feature_table(daily)
    test = ft[(ft["player_id"] == c["player_id"]) & (ft["date"] == date)]
    p = fit_predict(samples, PRICE, h, date + pd.Timedelta(days=1), test)
    if p is None:
        print(f"  {h}d call: not enough history before {date.date()} to train on")
    else:
        print(f"  chance it is lower in {h}d: {p[0] * 100:.0f}%  (higher: {100 - p[0] * 100:.0f}%)")
        if h > 1:
            print("  note: no reliable edge at this horizon in walk-forward tests; treat as a guess")
    end = date + pd.Timedelta(days=h)
    if end in row.index and not np.isnan(row[end]):
        chg = row[end] / p0 - 1
        word = "down" if chg < -0.02 else "up" if chg > 0.02 else "flat (within 2%)"
        print(f"  what happened by {end.date()}: {row[end]:,.0f} ({chg * 100:+.1f}%), {word}")


if __name__ == "__main__":
    main()
