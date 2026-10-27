"""Median-price model: Kaggle attributes -> log median PC price over the last 14 days.

Run:  PYTHONPATH=src .venv/bin/python src/train.py

Attributes come from the Kaggle ratings (kaggle_features), prices from the Futbin history
(price_dataset.card_summary). Reports out-of-fold error against simple baselines, repeated over
several fold splits because there are only a few hundred cards.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

from kaggle_features import CAT, build_features, prep
from kaggle_players import load_players
from price_dataset import card_summary, load_points

IDS = ["club", "nationality", "league"]  # who the player plays for; skipped in "attributes only"
SMALL = ["rating", "skill_moves", "weak_foot", "female", "sm_wf_44", "sm_wf_55", "age"]
SEEDS = (0, 1, 2)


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


def load_labelled():
    """Kaggle features for every card with a price history, y = log(median price, last 14 days)."""
    kg = load_players()
    summ = card_summary(load_points())
    X = build_features(kg).loc[summ.index].copy()
    X["name"] = kg.set_index("player_id").loc[summ.index, "name"].values
    X["price"] = summ["median_price"].values
    X["y"] = np.log(X["price"])
    return X


def main():
    df = load_labelled()
    y, price = df["y"].values, df["price"].values
    full = prep(df.drop(columns=["y", "price", "name"]))
    print(f"{len(df)} cards, median price {price.min():,.0f}..{price.max():,.0f} (median of cards: {np.median(price):,.0f})\n")

    report("predict the median of all cards", y, np.full(len(y), np.median(y)), price)
    report("rating only (baseline)", y, oof_predict(df[["rating"]], y), price)
    report("rating + skill/weak foot/age/sex", y, oof_predict(df[SMALL], y), price)
    report("attributes only (no club/league)", y, oof_predict(full.drop(columns=IDS), y), price)
    oof = oof_predict(full, y)
    report("all features", y, oof, price)
    for lo, hi, label in [(0, 3_000, "< 3K"), (3_000, 20_000, "3K-20K"), (20_000, 1e9, "20K+")]:
        m = (price >= lo) & (price < hi)
        if m.sum() >= 10:
            report(f"  all features, {label} ({m.sum()} cards)", y[m], oof[m], price[m])

    imp = permutation_importance(model().fit(full, y), full, y, n_repeats=5, random_state=0)
    ranked = pd.Series(imp.importances_mean, index=full.columns).sort_values(ascending=False)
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
