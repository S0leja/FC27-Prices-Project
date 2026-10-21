"""Train and evaluate a price model on Kaggle player features.

Run:  .venv/bin/python src/train.py data/raw_futbin.jsonl

Attributes come from the Kaggle ratings (kaggle_features), prices from scraped Futbin rows.
Rows are linked with price_join, so only exact base ("Normal") cards that match their Kaggle
player are used. Reports out-of-fold error for a rating-only baseline vs. richer feature sets.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.inspection import permutation_importance

from kaggle_players import load_players
from kaggle_features import build_features, prep, CAT
from price_join import link

IDS = ["club", "nationality", "league"]  # who the player plays for; skipped in "attributes only"


def model():
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
        l2_regularization=1.0, categorical_features="from_dtype", random_state=0)


def report(name, y, pred, price):
    err = np.abs(np.exp(pred) - price) / price
    print(f"{name:28s} MAE(log)={np.mean(np.abs(pred - y)):.3f}  "
          f"median %err={np.median(err)*100:5.1f}  within 20%={np.mean(err < .2)*100:4.1f}%")


def load_labelled(path):
    """Kaggle features for every safely linked price row, with y = log(price)."""
    kg = load_players()
    fb = pd.read_json(path, lines=True, dtype={"fb_id": str})
    fb = fb.sort_values("scraped_at").drop_duplicates("fb_id", keep="last")
    j = link(fb, kg)
    print("join:", j["status"].value_counts().to_dict())
    j = j[j["status"] == "linked"].merge(fb[["fb_id", "pc_price"]], on="fb_id")
    j = j[j["pc_price"] >= 1000]
    X = build_features(kg).loc[j["player_id"]].copy()
    X["name"] = kg.set_index("player_id").loc[j["player_id"], "name"].values
    X["price"] = j["pc_price"].astype(float).values
    X["y"] = np.log(X["price"])
    return X


def main(path):
    df = load_labelled(path)
    y, price = df["y"].values, df["price"].values
    full = prep(df.drop(columns=["y", "price", "name"]))
    kf = KFold(5, shuffle=True, random_state=0)
    print(f"{len(df)} cards, price {price.min():,.0f}..{price.max():,.0f}")

    report("rating only (baseline)", y, cross_val_predict(model(), df[["rating"]], y, cv=kf), price)
    attrs = full.drop(columns=IDS)
    report("attributes only", y, cross_val_predict(model(), attrs, y, cv=kf), price)
    oof = cross_val_predict(model(), full, y, cv=kf)
    report("all features", y, oof, price)

    top = df["price"] >= 50_000  # trees flatten at the top, so look at expensive cards alone
    if top.sum() >= 20:
        report(f"all features, {top.sum()} cards 50k+", y[top], oof[top], price[top])

    m = model().fit(full, y)
    imp = permutation_importance(m, full, y, n_repeats=5, random_state=0)
    ranked = pd.Series(imp.importances_mean, index=full.columns).sort_values(ascending=False)
    print("\npermutation importance (drop in R^2), top 15:\n", ranked.head(15).round(3).to_string())

    df["pred"] = np.exp(oof).round(-2)
    df["resid"] = oof - y  # positive => model thinks the card is worth more than its price
    cols = ["name", "rating", "price", "pred"]
    print("\nmost UNDERvalued by the model (price well below prediction):")
    print(df.sort_values("resid", ascending=False)[cols].head(10).to_string(index=False))
    print("\nmost OVERvalued (price well above prediction):")
    print(df.sort_values("resid")[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw_futbin.jsonl")
