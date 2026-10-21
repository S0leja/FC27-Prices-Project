"""Train and evaluate a price model.

Run:  .venv/bin/python src/train.py data/raw_futbin.jsonl

Reports out-of-fold error for a baseline (rating only) vs. the full feature set, so you can
see how much the small attributes (skill moves, weak foot, body, height ...) actually add.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.inspection import permutation_importance

from features import load_raw, build

CAT = ["body_type", "accel_type", "pos", "pos_family", "version", "club", "nation", "league"]


def prep(X):
    X = X.copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    return X


def model():
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
        l2_regularization=1.0, categorical_features="from_dtype", random_state=0)


def report(name, y, pred, price):
    err = np.abs(np.exp(pred) - price) / price
    print(f"{name:28s} MAE(log)={np.mean(np.abs(pred - y)):.3f}  "
          f"median %err={np.median(err)*100:5.1f}  within 20%={np.mean(err < .2)*100:4.1f}%")


def main(path):
    df = build(load_raw(path))
    df = df[df["price"] >= 1000].reset_index(drop=True)
    y, price = df["y"].values, df["price"].values
    drop = ["y", "price", "name", "female"]
    full = prep(df.drop(columns=drop))
    kf = KFold(5, shuffle=True, random_state=0)
    print(f"{len(df)} cards, price {price.min():,.0f}..{price.max():,.0f}")

    report("rating only (baseline)", y,
           cross_val_predict(model(), df[["rating"]], y, cv=kf), price)
    report("rating + item_score", y,
           cross_val_predict(model(), df[["rating", "item_score"]], y, cv=kf), price)
    no_ids = full.drop(columns=["club", "nation", "league", "pop", "igs"])
    report("attributes only", y, cross_val_predict(model(), no_ids, y, cv=kf), price)
    oof = cross_val_predict(model(), full, y, cv=kf)
    report("all features", y, oof, price)

    m = model().fit(full, y)
    imp = permutation_importance(m, full, y, n_repeats=5, random_state=0)
    top = pd.Series(imp.importances_mean, index=full.columns).sort_values(ascending=False)
    print("\npermutation importance (drop in R^2):\n", top.round(3).to_string())

    df["pred"] = np.exp(oof).round(-2)
    df["resid"] = oof - y  # negative => model thinks the card is overpriced vs. its stats
    cols = ["name", "rating", "price", "pred"]
    print("\nmost UNDERvalued by the model (price well below prediction):")
    print(df.sort_values("resid", ascending=False)[cols].head(10).to_string(index=False))
    print("\nmost OVERvalued (price well above prediction):")
    print(df.sort_values("resid")[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw_futbin.jsonl")
