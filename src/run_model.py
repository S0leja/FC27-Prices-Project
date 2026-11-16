"""Run one price model with settings you can change, and log everything about the run.

Run:  PYTHONPATH=src .venv/bin/python src/run_model.py --name "more leaves" --leaves 16
      options: --target start|first7|last14  --features rating|attrs|roles|roles+pop
               --leaves --iters --lr --min-leaf --l2 --folds --seeds 0,1,2

Writes data/runs/<run_id>.json (gitignored): the config, the split (how many cards train and test in each
fold), metrics overall / by price band / per fold, out-of-fold permutation importance, a learning curve and
the out-of-fold prediction for every card. The dashboard reads these files, so a run can be looked up later.

Split: K-fold on cards (shuffled), repeated over several seeds; every card is predicted by models that never
saw it, and the predictions of the seeds are averaged. There is no separate held-out test set.
"""
import argparse
import datetime as dt
import json
import os
import subprocess

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_predict

import final_dataset as fd
from train_final import BUCKETS, load

OUT = "data/runs/"


def make_model(a):
    return HistGradientBoostingRegressor(
        max_iter=a.iters, learning_rate=a.lr, max_leaf_nodes=a.leaves, min_samples_leaf=a.min_leaf,
        l2_regularization=a.l2, categorical_features="from_dtype", random_state=0)


def feature_set(name, attrs, roles, pop):
    return {"rating": attrs[["rating"]], "attrs": attrs, "roles": attrs.join(roles),
            "roles+pop": attrs.join(roles).assign(pop=pop)}[name]


def err(pred_log, price):
    return np.abs(np.exp(pred_log) - price) / price


def summary(pred_log, price):
    e = err(pred_log, price)
    return {"n": int(len(e)), "median_err": round(float(np.median(e)) * 100, 2),
            "within20": round(float(np.mean(e < .2)) * 100, 2)}


def git_state():
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True).stdout.strip())
        return h + ("+uncommitted" if dirty else "")
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="run")
    p.add_argument("--target", default="last14", choices=["start", "first7", "last14"])
    p.add_argument("--features", default="roles", choices=["rating", "attrs", "roles", "roles+pop"])
    p.add_argument("--leaves", type=int, default=16)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--min-leaf", type=int, default=5)
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seeds", default="0,1,2")
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]

    cards, attrs = load()
    cards = cards[cards[a.target].notna()]
    attrs = attrs.loc[cards.index]
    X = feature_set(a.features, attrs, fd.role_features(cards), cards["pop"])
    price = cards[a.target].values
    y = np.log(price)

    oof = np.zeros((len(seeds), len(y)))
    folds, imp = [], []
    for si, seed in enumerate(seeds):
        for k, (tr, te) in enumerate(KFold(a.folds, shuffle=True, random_state=seed).split(X)):
            m = make_model(a).fit(X.iloc[tr], y[tr])
            oof[si, te] = m.predict(X.iloc[te])
            folds.append({"seed": seed, "fold": k, "n_train": int(len(tr)), "n_test": int(len(te)),
                          "median_err": summary(oof[si, te], price[te])["median_err"]})
            if si == 0:  # importance on the held-out fold: how much the error grows when a column is shuffled
                r = permutation_importance(m, X.iloc[te], y[te], n_repeats=3, random_state=0,
                                           scoring="neg_mean_absolute_error")
                imp.append(r.importances_mean)
    pred = oof.mean(axis=0)

    curve = []  # learning curve: train on a share of each training fold, always score on its test fold
    rng = np.random.RandomState(0)
    for frac in (0.25, 0.5, 0.75, 1.0):
        errs = []
        for tr, te in KFold(a.folds, shuffle=True, random_state=seeds[0]).split(X):
            sub = rng.choice(tr, max(20, int(len(tr) * frac)), replace=False)
            errs.append(err(make_model(a).fit(X.iloc[sub], y[sub]).predict(X.iloc[te]), price[te]))
        curve.append({"frac": frac, "n_train": int(len(tr) * frac), "median_err": round(float(np.median(np.concatenate(errs))) * 100, 2)})

    base = cross_val_predict(make_model(a), attrs[["rating"]], y, cv=KFold(a.folds, shuffle=True, random_state=seeds[0]))
    importance = pd.Series(np.mean(imp, axis=0), index=X.columns).sort_values(ascending=False)
    run_id = dt.datetime.now(dt.timezone.utc).strftime("r%Y%m%d-%H%M%S")
    rec = {
        "run_id": run_id, "name": a.name, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "config": {"target": a.target, "feature_set": a.features, "n_features": int(X.shape[1]), "features": list(X.columns),
                   "model": {"type": "HistGradientBoostingRegressor", "max_iter": a.iters, "learning_rate": a.lr,
                             "max_leaf_nodes": a.leaves, "min_samples_leaf": a.min_leaf, "l2_regularization": a.l2},
                   "split": {"type": "KFold, shuffled, on cards", "n_splits": a.folds, "seeds": seeds,
                             "n_cards": int(len(y)), "train_per_fold": int(len(y) * (a.folds - 1) / a.folds),
                             "test_per_fold": int(len(y) / a.folds), "held_out_test_set": False}},
        "metrics": {"overall": summary(pred, price), "rating_only_baseline": summary(base, price),
                    "constant_baseline": summary(np.full(len(y), np.median(y)), price),
                    "mae_log": round(float(np.mean(np.abs(pred - y))), 4),
                    "bands": [{"band": b, **summary(pred[(price >= lo) & (price < hi)], price[(price >= lo) & (price < hi)])}
                              for lo, hi, b in BUCKETS if ((price >= lo) & (price < hi)).sum() >= 10],
                    "folds": folds},
        "importance": [{"feature": f, "value": round(float(v), 5)} for f, v in importance.head(15).items()],
        "learning_curve": curve,
        "rows": [{"fb_id": str(i), "actual": float(pr), "pred": round(float(np.exp(pl)), 1)}
                 for i, pr, pl in zip(cards.index, price, pred)],
    }
    os.makedirs(OUT, exist_ok=True)
    json.dump(rec, open(OUT + run_id + ".json", "w"))
    o = rec["metrics"]["overall"]
    print(f"{run_id} '{a.name}': {a.target} / {a.features}, {len(y)} cards, {a.folds}-fold x {len(seeds)} seeds")
    print(f"  median error {o['median_err']}%, within 20% {o['within20']}%  (rating-only {rec['metrics']['rating_only_baseline']['median_err']}%)")
    print("  bands:", "; ".join(f"{b['band']} {b['median_err']}% (n={b['n']})" for b in rec["metrics"]["bands"]))
    print("  learning curve:", ", ".join(f"{c['n_train']} cards -> {c['median_err']}%" for c in curve))
    print("  top features:", ", ".join(f"{i['feature']} ({i['value']})" for i in rec["importance"][:6]))
    print(f"  wrote {OUT}{run_id}.json")


if __name__ == "__main__":
    main()
