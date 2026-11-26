"""Locked test set for the settled-price model, so tuning cannot leak into the reported error.

Run:  PYTHONPATH=src .venv/bin/python src/holdout.py split      # create data/splits/holdout_v1.json once, never recreate
      PYTHONPATH=src .venv/bin/python src/holdout.py select     # choose settings by cross-validation on the TRAIN cards only
      PYTHONPATH=src .venv/bin/python src/holdout.py test       # fit on train, score the test cards (do this rarely)

The split is 80/20, stratified by settled-price band so the few expensive cards are in both parts, with a fixed
seed. `select` never reads a test card. `test` appends every evaluation to data/splits/test_log.jsonl, so it is
visible how many times the test set has been looked at: each look makes its number a little less trustworthy.
"""
import datetime as dt
import itertools
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, train_test_split

import final_dataset as fd
from kaggle_features import build_features, prep
from kaggle_players import load_players
from train import IDS

DIR, SPLIT, CHOICE, LOG = "data/splits/", "data/splits/holdout_v1.json", "data/splits/selected_v1.json", "data/splits/test_log.jsonl"
TARGET, SEED = "last14", 20261116
BANDS = [0, 1000, 3000, 20000, 1e12]


def load():
    """Linked cards with their targets, and the Kaggle attributes for each (indexed by fb_id)."""
    cards = fd.load_cards().join(fd.targets(fd.daily_matrix()))
    cards = cards[cards["player_id"].notna()].copy()
    cards["player_id"] = cards["player_id"].astype(str)
    attrs = prep(build_features(load_players()).loc[cards["player_id"]].reset_index(drop=True)).drop(columns=IDS)
    attrs.index = cards.index
    return cards, attrs


def data():
    cards, attrs = load()
    cards = cards[cards[TARGET].notna()]
    return cards, attrs.loc[cards.index].join(fd.role_features(cards))


def fit(cfg, X, y):
    return HistGradientBoostingRegressor(
        max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"], min_samples_leaf=cfg["min_leaf"],
        l2_regularization=1.0, categorical_features="from_dtype", random_state=0).fit(X, y)


def split():
    if os.path.exists(SPLIT):
        sys.exit(f"{SPLIT} already exists; the test set is fixed and must not be redrawn")
    cards, _ = data()
    band = pd.cut(cards[TARGET], BANDS, labels=False)
    tr, te = train_test_split(cards.index, test_size=0.2, stratify=band, random_state=SEED)
    os.makedirs(DIR, exist_ok=True)
    json.dump({"created": dt.date.today().isoformat(), "seed": SEED, "target": TARGET, "train": sorted(tr), "test": sorted(te)}, open(SPLIT, "w"))
    print(f"train {len(tr)}, test {len(te)}; 20K+ cards: train {(cards.loc[tr, TARGET] >= 20000).sum()}, test {(cards.loc[te, TARGET] >= 20000).sum()}")


def select():
    cards, X = data()
    tr = json.load(open(SPLIT))["train"]
    X, y = X.loc[tr], np.log(cards.loc[tr, TARGET].values)
    grid = [dict(leaves=l, min_leaf=m, lr=lr, iters=it) for l, m, (lr, it) in
            itertools.product((4, 8, 16), (3, 5, 8, 15), ((0.05, 300), (0.03, 600), (0.1, 150)))]
    res = []
    for cfg in grid:
        p = np.zeros((3, len(y)))
        for s in range(3):
            for a, b in KFold(5, shuffle=True, random_state=s).split(X):
                p[s, b] = fit(cfg, X.iloc[a], y[a]).predict(X.iloc[b])
        res.append({**cfg, "cv_mae_log": round(float(np.mean(np.abs(p.mean(0) - y))), 4)})
        print(res[-1], flush=True)
    best = min(res, key=lambda r: r["cv_mae_log"])
    json.dump({"selected": best, "n_train": len(y), "grid": res}, open(CHOICE, "w"))
    print("selected on train only:", best)


def test():
    cards, X = data()
    sp = json.load(open(SPLIT)); tr, te = sp["train"], sp["test"]
    ytr, price = np.log(cards.loc[tr, TARGET].values), cards.loc[te, TARGET].values
    cfgs = {"selected on train": json.load(open(CHOICE))["selected"], "old default (8 leaves, 8 per leaf)": dict(leaves=8, min_leaf=8, lr=0.05, iters=300)}
    preds = {k: fit(c, X.loc[tr], ytr).predict(X.loc[te]) for k, c in cfgs.items()}
    preds["rating only"] = fit(cfgs["selected on train"], X.loc[tr, ["rating"]], ytr).predict(X.loc[te, ["rating"]])
    preds["constant (train median)"] = np.full(len(te), np.median(ytr))
    rng = np.random.RandomState(0); idx = [rng.randint(0, len(te), len(te)) for _ in range(2000)]
    out = {}
    for k, p in preds.items():
        e = np.abs(np.exp(p) - price) / price
        boot = [np.median(e[i]) * 100 for i in idx]
        out[k] = {"median_err": round(float(np.median(e)) * 100, 1), "ci95": [round(float(np.percentile(boot, 2.5)), 1), round(float(np.percentile(boot, 97.5)), 1)],
                  "within20": round(float(np.mean(e < .2)) * 100, 1), "top20k_median_err": round(float(np.median(e[price >= 20000])) * 100, 1),
                  "n": len(te), "n_top20k": int((price >= 20000).sum())}
        print(f"{k:36s} median err {out[k]['median_err']:5.1f}% (95% CI {out[k]['ci95'][0]}-{out[k]['ci95'][1]})  within 20% {out[k]['within20']}%  20K+ {out[k]['top20k_median_err']}% (n={out[k]['n_top20k']})")
    with open(LOG, "a") as f:
        f.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "results": out}) + "\n")
    print(f"test set looked at {sum(1 for _ in open(LOG))} time(s) so far")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    cmds = {"split": split, "select": select, "test": test}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit("usage: holdout.py split|select|test")
    cmds[sys.argv[1]]()
