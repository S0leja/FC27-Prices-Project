"""Will a card's price be lower or higher `h` days after a given day?

Features are price-only signals known on that day (price_dataset.direction_samples), market-wide
signals from the other cards, and a few static Kaggle attributes. The label is down (1) or up (0);
moves inside the +-2% dead band are flat and not scored.

Evaluation is walk-forward: a model sees only outcomes already known before the test days, so it
is never trained on the future. Baselines are the majority class, "mean reversion" (down if the
price is above its 7-day median) and "momentum" (down if it fell yesterday).

Run:  PYTHONPATH=src .venv/bin/python src/direction.py [--h 1]
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from kaggle_features import build_features
from kaggle_players import load_players
from price_dataset import HORIZONS, daily_prices, direction_samples, load_points

PRICE = ["lp0", "ret1", "ret3", "ret7", "dev7", "dev14", "vol7", "pos14", "days_since_high"]
MARKET = ["mkt_ret1", "mkt_ret3", "mkt_ret7", "mkt_dev7", "dow"]
STATIC = ["rating", "skill_moves", "weak_foot", "female", "age", "pos_family"]
MIN_TRAIN = 600
MIN_TRAIN_DAYS = 10  # fewer distinct days than this is not enough to learn anything


def with_static(samples, kg_features):
    st = kg_features[[c for c in STATIC if c != "pos_family"]].copy()
    st["pos_family"] = kg_features["pos_family"].astype("category").cat.codes
    return samples.join(st, on="player_id")


def make_model():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                          min_samples_leaf=40, l2_regularization=2.0, random_state=0)


def train_before(samples, h, start):
    """Scored samples for horizon h whose outcome was known before `start`."""
    s = samples[(samples["horizon"] == h) & samples["down"].notna()]
    return s[s["end_date"] < start]


def fit_predict(samples, cols, h, as_of, test):
    """Train on outcomes known before `as_of`, return P(down) for `test` rows (None if too little data)."""
    tr = train_before(samples, h, as_of)
    if len(tr) < MIN_TRAIN or tr["date"].nunique() < MIN_TRAIN_DAYS:
        return None
    cols = [c for c in cols if tr[c].nunique() > 1]  # a constant column breaks sklearn's binning
    m = make_model().fit(tr[cols], tr["down"].astype(int))
    return m.predict_proba(test[cols])[:, 1]


def walk_forward(samples, h, n_folds=4, fold_days=4):
    """Test on the last n_folds * fold_days days, in blocks, each time retraining on known outcomes."""
    s = samples[(samples["horizon"] == h) & samples["down"].notna()]
    dates = np.sort(s["date"].unique())
    test_days = dates[-(n_folds * fold_days) - h:-h]  # last days that still have an outcome
    sets = {"all features": PRICE + MARKET + STATIC, "price only": PRICE, "market only": MARKET + ["lp0"]}
    out = []
    for i in range(0, len(test_days), fold_days):
        block = test_days[i:i + fold_days]
        test = s[s["date"].isin(block)]
        rec = {"start": pd.Timestamp(block[0]).date(), "n": len(test), "down_rate": test["down"].mean()}
        y = test["down"].astype(int).values
        for name, cols in sets.items():
            p = fit_predict(samples, cols, h, pd.Timestamp(block[0]), test)
            rec[name] = roc_auc_score(y, p) if p is not None and len(set(y)) > 1 else np.nan
            rec[name + " acc"] = ((p > 0.5) == y).mean() if p is not None else np.nan
        rec["majority acc"] = max(y.mean(), 1 - y.mean())
        rec["mean-reversion acc"] = ((test["dev7"].fillna(0) > 0).astype(int).values == y).mean()
        rec["momentum acc"] = ((test["ret1"].fillna(0) < 0).astype(int).values == y).mean()
        out.append(rec)
    return pd.DataFrame(out)


def main(h):
    pts = load_points()
    samples = direction_samples(daily_prices(pts))
    kg = build_features(load_players())
    samples = with_static(samples, kg)
    print(f"horizon {h} day(s); walk-forward, retrained before each block (AUC, accuracy at 0.5):\n")
    res = walk_forward(samples, h)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    w = res["n"]
    print("\npooled (weighted by test size):")
    for c in [c for c in res.columns if c not in ("start", "n", "down_rate")]:
        print(f"  {c:20s} {np.average(res[c].fillna(res[c].mean()), weights=w):.3f}")


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--h") + 1]) if "--h" in sys.argv else 1)
