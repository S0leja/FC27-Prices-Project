"""Median-price model: Kaggle attributes -> log median PC price over the last 14 days.

Run:  PYTHONPATH=src .venv/bin/python src/train.py

Attributes come from the Kaggle ratings (kaggle_features), prices from the Futbin history
(price_dataset.card_summary). Reports out-of-fold error against simple baselines, repeated over
several fold splits because there are only a few hundred cards.

Popularity (`pop`, Futbin votes from the 2026-10-20 list snapshot) is the strongest extra signal, but it
reflects demand and is partly caused by price, so results are reported with and without it. Futbin role
features (futbin_features: role rating and rank among all players at that role) come from stats, not price,
and take most of the gain without popularity; they need data/futbin_details.jsonl.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

from futbin_features import role_features
from kaggle_features import CAT, build_features, prep
from kaggle_players import load_players
from price_dataset import card_summary, load_points

IDS = ["club", "nationality", "league"]  # who the player plays for; skipped in "attributes only"
SMALL = ["rating", "skill_moves", "weak_foot", "female", "sm_wf_44", "sm_wf_55", "age"]
SEEDS = (0, 1, 2)
RAW = "data/raw_futbin.jsonl"
HISTORY = "data/price_history.jsonl"


def model():
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=8,
        l2_regularization=1.0, categorical_features="from_dtype", random_state=0)


def oof_predict(X, y):
    """Out-of-fold predictions averaged over several 5-fold splits (every card is scored by a
    model that never saw it)."""
    preds = []
    for seed in SEEDS:
        p = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
            p[te] = model().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        preds.append(p)
    return np.mean(preds, axis=0)


def report(name, y, pred, price):
    err = np.abs(np.exp(pred) - price) / price
    print(f"{name:34s} MAE(log)={np.mean(np.abs(pred - y)):.3f}  "
          f"median %err={np.median(err)*100:5.1f}  within 20%={np.mean(err < .2)*100:4.1f}%")


def by_bucket(y, price, oof, label):
    for lo, hi, name in [(0, 3_000, "< 3K"), (3_000, 20_000, "3K-20K"), (20_000, 1e9, "20K+")]:
        m = (price >= lo) & (price < hi)
        if m.sum() >= 10:
            report(f"  {label}, {name} ({m.sum()} cards)", y[m], oof[m], price[m])


def load_labelled():
    """Kaggle features for every card with a price history, y = log(median price, last 14 days)."""
    kg = load_players()
    summ = card_summary(load_points())
    X = build_features(kg).loc[summ.index].copy()
    X["name"] = kg.set_index("player_id").loc[summ.index, "name"].values
    X["price"] = summ["median_price"].values
    X["y"] = np.log(X["price"])
    return X


def load_popularity(player_ids, raw=RAW, history=HISTORY):
    """Futbin `pop` per player_id, joined through the fb_id stored with each price history row."""
    fb = {}
    for line in open(history):
        r = json.loads(line)
        fb[str(r["player_id"])] = str(r["fb_id"])
    snap = pd.read_json(raw, lines=True, dtype={"fb_id": str}).sort_values("scraped_at")
    pop = snap.drop_duplicates("fb_id", keep="last").set_index("fb_id")["pop"]
    return pd.Series([pop.get(fb.get(p), np.nan) for p in player_ids], index=player_ids, name="pop")


def main():
    df = load_labelled()
    y, price = df["y"].values, df["price"].values
    full = prep(df.drop(columns=["y", "price", "name"]))
    print(f"{len(df)} cards, median price {price.min():,.0f}..{price.max():,.0f} (median of cards: {np.median(price):,.0f})\n")

    report("predict the median of all cards", y, np.full(len(y), np.median(y)), price)
    report("rating only (baseline)", y, oof_predict(df[["rating"]], y), price)
    report("rating + skill/weak foot/age/sex", y, oof_predict(df[SMALL], y), price)
    attrs = full.drop(columns=IDS)
    report("attributes only (no club/league)", y, oof_predict(attrs, y), price)
    report("all features", y, oof_predict(full, y), price)
    pop = load_popularity(df.index).values
    oof_pop = oof_predict(attrs.assign(pop=pop), y)
    report("attributes + popularity", y, oof_pop, price)
    best, oof = attrs.assign(pop=pop), oof_pop
    try:
        with_roles = attrs.join(role_features(df.index, rating=df["rating"]))
    except FileNotFoundError as e:
        print(f"(skipping Futbin role features: {e.filename} not found)")
    else:
        oof_roles = oof_predict(with_roles, y)
        report("attributes + Futbin roles (no pop)", y, oof_roles, price)
        best = with_roles.assign(pop=pop)
        oof = oof_predict(best, y)
        report("attributes + roles + popularity", y, oof, price)
        by_bucket(y, price, oof_roles, "+ roles (no pop)")
    by_bucket(y, price, oof, "best model")

    imp = permutation_importance(model().fit(best, y), best, y, n_repeats=5, random_state=0)
    ranked = pd.Series(imp.importances_mean, index=best.columns).sort_values(ascending=False)
    print("\npermutation importance (drop in R^2), top 12:\n", ranked.head(12).round(3).to_string())

    df["pred"] = np.exp(oof).round(-2)
    df["resid"] = oof - y  # positive => the model thinks the card is worth more than its price
    cols = ["name", "rating", "price", "pred"]
    print("\nmost UNDERvalued by the model (median price well below prediction):")
    print(df.sort_values("resid", ascending=False)[cols].head(8).to_string(index=False))
    print("\nmost OVERvalued (median price well above prediction):")
    print(df.sort_values("resid")[cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
