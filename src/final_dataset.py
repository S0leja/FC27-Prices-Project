"""Loader for the 2026-11-10 pull (data/pulls/20261110): 446 exact-Normal base golds rated 82+.

final_cards.csv          one row per card (list data + top-5 role ratings with rank)
final_daily_prices.csv   PC daily price per card, 16 Sep..9 Nov 2026 (0 = Futbin recorded no price)

load_cards() links every card to its Kaggle player with price_join.link (exact Normal only, stats must agree).
daily_matrix() is cards x days with 0 -> NaN. targets() builds the price targets, all from days that
are known at the time they describe (no look-ahead between a target and the features of the same card).
role_features() uses Futbin role rating/rank, which come from stats and not from price.
"""
import numpy as np
import pandas as pd

from kaggle_players import load_players
from price_join import link

DIR = "data/pulls/20261110/"
LAUNCH_DAYS = 3  # "start of game" = median of the first 3 days that have a price (16-18 Sep)


def load_cards(directory=DIR):
    """Cards with Kaggle player_id (None where the join gate refuses)."""
    c = pd.read_csv(directory + "final_cards.csv", dtype={"fb_id": str})
    fb = pd.DataFrame({
        "fb_id": c["fb_id"], "name_raw": c["rating"].astype(str) + " " + c["name"] + " Normal",
        "pos_raw": c["pos"], "pac": c["pac"], "sho": c["sho"], "pas": c["pas"], "dri": c["dri"],
        "def": c["def"], "phy": c["phy"], "sm": c["sm"], "wf": c["wf"]})
    j = link(fb, load_players()).set_index("fb_id")
    c = c.set_index("fb_id")
    c["player_id"] = j["player_id"]
    c["link_status"] = j["status"]
    c["pop"] = pd.to_numeric(c["pop"], errors="coerce")
    return c


def daily_matrix(directory=DIR):
    """Cards (rows, fb_id) x days (columns), price 0 -> NaN."""
    d = pd.read_csv(directory + "final_daily_prices.csv", dtype={"fb_id": str}, parse_dates=["date"])
    m = d.pivot(index="fb_id", columns="date", values="price")
    return m.mask(m == 0)


def targets(m):
    """Three price targets per card, all in coins:
    start   median of the first LAUNCH_DAYS priced days (launch spike included)
    first7  median of the first 7 priced days
    last14  median of the last 14 days (the settled price, comparable to the older 14-day target)"""
    out = pd.DataFrame(index=m.index)
    out["start"] = m.apply(lambda r: r.dropna().iloc[:LAUNCH_DAYS].median(), axis=1)
    out["first7"] = m.apply(lambda r: r.dropna().iloc[:7].median(), axis=1)
    out["last14"] = m.iloc[:, -14:].median(axis=1)
    out["n_priced"] = m.notna().sum(axis=1)
    return out


def role_features(cards):
    """Role features per fb_id from the top-5 role ratings in final_cards.csv."""
    f = pd.DataFrame(index=cards.index)
    f["fbr"] = cards["role1_rating"]
    f["fbr_gap"] = cards["role1_rating"] - cards["rating"]
    ranks = cards[[f"role{i}_rank" for i in range(1, 6)]].apply(pd.to_numeric, errors="coerce")
    f["lrank_best"] = np.log(cards["role1_rank"].astype(float))
    f["lrank_min"] = np.log(ranks.min(axis=1))
    f["top10_roles"] = (ranks <= 10).sum(axis=1).where(ranks.notna().any(axis=1))
    f["top50_roles"] = (ranks <= 50).sum(axis=1).where(ranks.notna().any(axis=1))
    f["role_plus"] = cards["pos"].str.split().str[0].str.count(r"\+")
    f["best_role"] = cards["best_role"].str.split(" - ").str[-1].astype("category")
    return f
