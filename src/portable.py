"""Portable price model: predicts how much a card is worth relative to its rating, then maps that to a market.

Run:  PYTHONPATH=src .venv/bin/python src/portable.py train                 # fit on the locked TRAIN cards -> data/models/price_v1.joblib
      PYTHONPATH=src .venv/bin/python src/portable.py test                  # score the locked test cards (logged; do this rarely)
      PYTHONPATH=src .venv/bin/python src/portable.py transfer              # recalibrate to launch prices with 40 train cards, score test cards
      PYTHONPATH=src .venv/bin/python src/portable.py predict --players data/kaggle/players.csv [--calibrate prices.csv] [--out preds.csv]
      PYTHONPATH=src .venv/bin/python src/portable.py predict --pull data/pulls/20261110/ [--calibrate prices.csv]

Two parts, so the model can move to another market (console, another month, another year):
  ladder(rating)   the typical log price of a rating in one market: this is the part that does NOT transfer
  relative model   log price minus the ladder, predicted from stats (and Futbin role rating/rank when given)
For a new market, `--calibrate` takes a CSV with player_id,price for a sample of cards and refits the ladder
(shift only under 10 cards, shift and slope from 10). Without it, prices are in the training market's level.

Every prediction carries an 80% range from held-out errors on the training cards (by predicted price band) and
a confidence flag. Popularity is never an input: it is not known at the start of a game and is partly caused by price.
Trained only on base golds rated 82+; other cards are flagged as outside coverage.
"""
import argparse
import datetime as dt
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold

import final_dataset as fd
from holdout import CHOICE, LOG, SPLIT, TARGET
from kaggle_features import build_features
from kaggle_players import load_players
from train import IDS

MODEL = "data/models/price_v1.joblib"
EDGES = [np.log(3000), np.log(20000)]  # predicted-price bands for the ranges
BAND_NAMES = ["under 3K", "3K-20K", "20K+"]
CATS = ["pos", "pos_family", "best_role"]


def stats_frame(players):
    X = build_features(players).drop(columns=IDS)
    return X


def cast(X, cols, cats):
    """Same columns and category levels as in training; unseen levels become missing."""
    X = X.reindex(columns=cols).copy()
    for c, levels in cats.items():
        if c in X:
            X[c] = pd.Categorical(X[c].astype(object), categories=levels)
    return X


def fit_ladder(rating, y):
    """Typical log price per rating, forced not to fall as rating rises."""
    med = pd.Series(y).groupby(np.asarray(rating)).median()
    iso = IsotonicRegression(out_of_bounds="clip").fit(med.index.values, med.values, sample_weight=pd.Series(y).groupby(np.asarray(rating)).size().values)
    return iso


def gbr(cfg):
    return HistGradientBoostingRegressor(max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                         min_samples_leaf=cfg["min_leaf"], l2_regularization=1.0,
                                         categorical_features="from_dtype", random_state=0)


def train_frames():
    """Stats and stats+roles frames for the cards of the 2026-11-10 pull, indexed by fb_id."""
    cards = fd.load_cards()
    cards = cards[cards["player_id"].notna()].join(fd.targets(fd.daily_matrix()))
    S = stats_frame(load_players()).loc[cards["player_id"].astype(str)]
    S.index = cards.index
    R = S.join(fd.role_features(cards).astype({"best_role": object}))
    return cards, S, R


def fit_bundle(cards, S, R, ids, cfg):
    y = np.log(cards.loc[ids, TARGET].values)
    rating = cards.loc[ids, "rating"].values
    b = {"cfg": cfg, "target": TARGET, "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "n_train": len(ids), "rating_range": [int(rating.min()), int(rating.max())], "models": {}, "q80": {}}
    for name, X in (("stats", S), ("roles", R)):
        X = X.loc[ids]
        cats = {c: sorted(X[c].dropna().unique()) for c in CATS if c in X}
        Xc = cast(X, list(X.columns), cats)
        oof = np.zeros(len(y))  # held-out predictions on the training cards, ladder refitted inside each fold
        for tr, te in KFold(5, shuffle=True, random_state=0).split(Xc):
            lad = fit_ladder(rating[tr], y[tr])
            m = gbr(cfg).fit(Xc.iloc[tr], y[tr] - lad.predict(rating[tr]))
            oof[te] = lad.predict(rating[te]) + m.predict(Xc.iloc[te])
        band = np.digitize(oof, EDGES)
        b["q80"][name] = [float(np.quantile(np.abs(oof - y)[band == k], 0.8)) if (band == k).sum() >= 8 else float(np.quantile(np.abs(oof - y), 0.9)) for k in range(3)]
        lad = fit_ladder(rating, y)
        b["models"][name] = {"cols": list(X.columns), "cats": cats, "model": gbr(cfg).fit(Xc, y - lad.predict(rating))}
        b["cv_mae_log_" + name] = float(np.mean(np.abs(oof - y)))
    b["ladder"] = fit_ladder(rating, y)
    return b


def predict_log(b, X, rating, which, shift=0.0, slope=1.0):
    m = b["models"][which]
    return shift + slope * b["ladder"].predict(np.asarray(rating, float)) + m["model"].predict(cast(X, m["cols"], m["cats"]))


def calibrate(b, X, rating, price, which):
    """Refit the ladder for a new market from a sample of its prices."""
    rel = b["models"][which]["model"].predict(cast(X, b["models"][which]["cols"], b["models"][which]["cats"]))
    lad = b["ladder"].predict(np.asarray(rating, float))
    z = np.log(np.asarray(price, float)) - rel
    if len(z) < 10:
        return float(np.median(z - lad)), 1.0
    h = HuberRegressor().fit(lad.reshape(-1, 1), z)
    return float(h.intercept_), float(h.coef_[0])


def table(b, X, rating, which, shift=0.0, slope=1.0):
    p = predict_log(b, X, rating, which, shift, slope)
    band = np.digitize(p, EDGES)
    q = np.array(b["q80"][which])[band]
    lo, hi = b["rating_range"]
    out = pd.DataFrame({"pred": np.exp(p).round(-1), "low": np.exp(p - q).round(-1), "high": np.exp(p + q).round(-1)}, index=X.index)
    out["confidence"] = np.where(band == 2, "low", np.where(band == 1, "medium", "high"))
    out.loc[(np.asarray(rating) < lo) | (np.asarray(rating) > hi), "confidence"] = "outside coverage"
    out["model"] = which
    return out, p


def score(p, price):
    e = np.abs(np.exp(p) - price) / price
    return np.median(e) * 100, np.mean(e < .2) * 100, e


def cmd_train(_):
    cards, S, R = train_frames()
    ids = [i for i in json.load(open(SPLIT))["train"] if i in cards.index]
    cfg = json.load(open(CHOICE))["selected"]
    b = fit_bundle(cards, S, R, ids, cfg)
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    joblib.dump(b, MODEL)
    print(f"trained on {len(ids)} train cards with {cfg}")
    print(f"held-out error inside train, MAE(log): stats {b['cv_mae_log_stats']:.3f}, roles {b['cv_mae_log_roles']:.3f}")
    print("80% range half-widths (log) by band:", {k: [round(x, 2) for x in v] for k, v in b["q80"].items()})
    print("wrote", MODEL)


def cmd_test(_):
    cards, S, R = train_frames()
    b = joblib.load(MODEL)
    te = json.load(open(SPLIT))["test"]
    price, rating = cards.loc[te, TARGET].values, cards.loc[te, "rating"].values
    rng = np.random.RandomState(0); idx = [rng.randint(0, len(te), len(te)) for _ in range(2000)]
    res = {}
    for which, X in (("roles", R), ("stats", S)):
        t, p = table(b, X.loc[te], rating, which)
        med, w20, e = score(p, price)
        ci = np.percentile([np.median(e[i]) * 100 for i in idx], [2.5, 97.5])
        cover = np.mean((price >= t["low"].values) & (price <= t["high"].values)) * 100
        res[which] = {"median_err": round(med, 1), "ci95": [round(ci[0], 1), round(ci[1], 1)], "within20": round(w20, 1), "range_coverage": round(cover, 1),
                      "by_conf": {c: [int((t.confidence == c).sum()), round(float(np.median(e[(t.confidence == c).values])) * 100, 1)] for c in ("high", "medium", "low") if (t.confidence == c).any()}}
        print(f"portable {which:5s}: median err {med:.1f}% (95% CI {ci[0]:.1f}-{ci[1]:.1f}), within 20% {w20:.1f}%, 80% range covers {cover:.0f}% of test cards; by confidence (n, median err): {res[which]['by_conf']}")
    with open(LOG, "a") as f:
        f.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "what": "portable test", "results": res}) + "\n")
    print(f"test set looked at {sum(1 for _ in open(LOG))} time(s) so far")


def cmd_transfer(_):
    """Move the settled-price model to a market it was not trained on: launch prices (first 3 priced days)."""
    cards, S, R = train_frames()
    b = joblib.load(MODEL)
    sp = json.load(open(SPLIT))
    tr = [i for i in sp["train"] if pd.notna(cards.loc[i, "start"])]
    te = [i for i in sp["test"] if pd.notna(cards.loc[i, "start"])]
    price = cards.loc[te, "start"].values
    res = {}
    for n in (0, 10, 40, 150):
        samp = list(np.random.RandomState(1).choice(tr, n, replace=False)) if n else []
        a, s = calibrate(b, R.loc[samp], cards.loc[samp, "rating"].values, cards.loc[samp, "start"].values, "roles") if n else (0.0, 1.0)
        med, w20, _ = score(predict_log(b, R.loc[te], cards.loc[te, "rating"].values, "roles", a, s), price)
        res[n] = [round(med, 1), round(w20, 1)]
        print(f"calibration cards {n:3d}: median err {med:5.1f}%, within 20% {w20:4.1f}%  (shift {a:+.2f}, slope {s:.2f})")
    with open(LOG, "a") as f:
        f.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "what": "transfer to launch prices", "results": res}) + "\n")


def cmd_predict(a):
    b = joblib.load(MODEL)
    if a.pull:
        cards = fd.load_cards(a.pull)
        cards = cards[cards["player_id"].notna()]
        S = stats_frame(load_players()).loc[cards["player_id"].astype(str)]
        X = S.set_axis(cards.index).join(fd.role_features(cards).astype({"best_role": object}))
        X.index = cards["player_id"].astype(str).values
        which, names, rating = "roles", cards["name"].values, cards["rating"].values
    else:
        pl = load_players(a.players)
        pl = pl[pl["overall_rating"] >= a.min_rating]
        X = stats_frame(pl)
        which, names, rating = "stats", pl["name"].values if "name" in pl else pl["common_name"].values, pl["overall_rating"].values
    shift, slope = 0.0, 1.0
    if a.calibrate:
        c = pd.read_csv(a.calibrate, dtype={"player_id": str}).dropna(subset=["price"])
        c = c[c["player_id"].isin(X.index) & (c["price"] > 0)]
        pos = [list(X.index).index(i) for i in c["player_id"]]
        shift, slope = calibrate(b, X.iloc[pos], rating[pos], c["price"].values, which)
        print(f"calibrated on {len(c)} cards: shift {shift:+.2f}, slope {slope:.2f}")
    out, _ = table(b, X, rating, which, shift, slope)
    out.insert(0, "rating", rating); out.insert(0, "name", names)
    out.index.name = "player_id"
    path = a.out or "data/models/predictions.csv"
    out.to_csv(path)
    print(out.sort_values("pred", ascending=False).head(12).to_string())
    print(f"{len(out)} cards -> {path}; confidence: {out['confidence'].value_counts().to_dict()}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "test", "transfer", "predict"])
    p.add_argument("--players"); p.add_argument("--pull"); p.add_argument("--calibrate"); p.add_argument("--out")
    p.add_argument("--min-rating", type=int, default=82)
    a = p.parse_args()
    {"train": cmd_train, "test": cmd_test, "transfer": cmd_transfer, "predict": cmd_predict}[a.cmd](a)
