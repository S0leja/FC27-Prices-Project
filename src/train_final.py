"""Price model on the 2026-11-10 pull: Kaggle attributes (+ Futbin role features) -> log price.

Run:  PYTHONPATH=src .venv/bin/python src/train_final.py

Targets (final_dataset.targets): `start` = median of the first 3 priced days (launch), `first7`, and
`last14` = settled price. Cards without any price or without a Kaggle link are dropped.
Out-of-fold predictions (5-fold, averaged over seeds); every card is scored by a model that never saw it.
Popularity was read on 2026-11-10, after all the target windows, and is partly caused by price, so it is
reported separately and never counts as the headline.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import final_dataset as fd
from kaggle_features import build_features, prep
from kaggle_players import load_players
from train import IDS, SMALL, model

SEEDS, FRESH = (0, 1, 2), (10, 11, 12, 13, 14)
BUCKETS = [(0, 3_000, "< 3K"), (3_000, 20_000, "3K-20K"), (20_000, 1e12, "20K+")]


def oof(X, y, seeds):
    out = []
    for s in seeds:
        p = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=s).split(X):
            p[te] = model().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        out.append(p)
    return np.mean(out, axis=0)


def stats(pred, price):
    err = np.abs(np.exp(pred) - price) / price
    return np.median(err) * 100, np.mean(err < .2) * 100


def report(name, pred, y, price, show_buckets=False):
    med, w20 = stats(pred, price)
    print(f"  {name:32s} median %err={med:5.1f}  within 20%={w20:4.1f}%  MAE(log)={np.mean(np.abs(pred - y)):.3f}")
    if show_buckets:
        for lo, hi, b in BUCKETS:
            m = (price >= lo) & (price < hi)
            if m.sum() >= 10:
                bm, bw = stats(pred[m], price[m])
                print(f"      {b:7s} ({m.sum():3d} cards) median %err={bm:5.1f}  within 20%={bw:4.1f}%")


def load():
    cards = fd.load_cards()
    t = fd.targets(fd.daily_matrix())
    cards = cards.join(t)
    cards = cards[cards["player_id"].notna()].copy()
    cards["player_id"] = cards["player_id"].astype(str)
    kg = build_features(load_players())
    attrs = prep(kg.loc[cards["player_id"]].reset_index(drop=True)).drop(columns=IDS)
    attrs.index = cards.index
    return cards, attrs


def main():
    cards, attrs = load()
    roles = fd.role_features(cards)
    sets = {
        "rating only (baseline)": attrs[["rating"]],
        "rating + skill/weak foot/age/sex": attrs[SMALL],
        "attributes only": attrs,
        "attributes + roles (headline)": attrs.join(roles),
        "attributes + roles + popularity": attrs.join(roles).assign(pop=cards["pop"]),
    }
    for target in ["start", "first7", "last14"]:
        d = cards[cards[target].notna()]
        y, price = np.log(d[target].values), d[target].values
        print(f"\n=== target {target}: {len(d)} cards, price {price.min():,.0f}..{price.max():,.0f}, "
              f"median {np.median(price):,.0f}")
        report("constant (median of cards)", np.full(len(y), np.median(y)), y, price)
        for name, X in sets.items():
            X = X.loc[d.index]
            report(name + f" [seeds {SEEDS}]", oof(X, y, SEEDS), y, price,
                   show_buckets=name in ("rating only (baseline)", "attributes + roles (headline)"))
            if "headline" in name or "baseline" in name or "popularity" in name:
                report(name + " [fresh]", oof(X, y, FRESH), y, price)


if __name__ == "__main__":
    main()
