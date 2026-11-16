"""Rise/drop model: how far a card's settled price (last 14 days) ends from its launch price (first 3 priced days).

Run:  PYTHONPATH=src .venv/bin/python src/rise_drop.py

Target: drop = log(last14 / start), negative = fell. Features are known at launch: Kaggle attributes, Futbin role
rank, and optionally the launch price itself (start). Out-of-fold, 5-fold averaged over seeds, against a constant
(median drop), a rating-only model and a start-price-only model. Also scores "fell more than 20%" / "rose more
than 20%" with AUC, because a direction call is the practical use. Most cards sit near the 650-700 price floor, so
the results are split by price band.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from train import SMALL
from train_final import FRESH, SEEDS, load, oof
import final_dataset as fd


def main():
    cards, attrs = load()
    d = cards[cards["start"].notna() & cards["last14"].notna()]
    attrs, roles = attrs.loc[d.index], fd.role_features(d)
    y = np.log(d["last14"].values / d["start"].values)
    start = pd.DataFrame({"log_start": np.log(d["start"].values)}, index=d.index)
    X = attrs.join(roles)
    sets = {
        "rating only": attrs[["rating"]],
        "start price only": start,
        "attributes + roles": X,
        "attributes + roles + start price": X.join(start),
        "attributes + roles + start price + pop": X.join(start).assign(pop=d["pop"]),
    }
    print(f"{len(d)} cards, median drop {np.median(y):+.2f} (log), {np.mean(y < -.2)*100:.0f}% fell >20%, "
          f"{np.mean(y > .2)*100:.0f}% rose >20%")
    print(f"constant: MAE(log)={np.mean(np.abs(y - np.median(y))):.3f}")
    band = pd.cut(d["last14"], [0, 1000, 3000, 20000, 1e12], labels=["<1K", "1-3K", "3-20K", "20K+"]).values
    for name, F in sets.items():
        for label, seeds in (("seeds 0-2", SEEDS), ("fresh", FRESH)):
            p = oof(F, y, seeds)
            auc_f = roc_auc_score(y < -.2, -p)
            auc_r = roc_auc_score(y > .2, p)
            print(f"{name:42s} {label:9s} MAE(log)={np.mean(np.abs(p - y)):.3f}  "
                  f"R2={1 - np.sum((y - p)**2) / np.sum((y - y.mean())**2):+.2f}  AUC fell>20%={auc_f:.2f}  rose>20%={auc_r:.2f}")
        if name in ("start price only", "attributes + roles + start price"):
            p = oof(F, y, SEEDS)
            for b in ["<1K", "1-3K", "3-20K", "20K+"]:
                m = band == b
                print(f"      settled {b:6s} ({m.sum():3d}): MAE {np.mean(np.abs(p[m] - y[m])):.3f} vs constant "
                      f"{np.mean(np.abs(y[m] - np.median(y))):.3f}")


if __name__ == "__main__":
    main()
