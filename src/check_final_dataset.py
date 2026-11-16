"""Self-check for final_dataset: targets and zero handling on synthetic data, then the real files if present.

Run:  PYTHONPATH=src .venv/bin/python src/check_final_dataset.py
"""
import os

import numpy as np
import pandas as pd

import final_dataset as fd


def synthetic():
    days = pd.date_range("2026-09-16", periods=55)
    m = pd.DataFrame(np.full((3, 55), 1000.0), index=["a", "b", "c"], columns=days)
    m.loc["a", days[0]] = 9000  # launch spike
    m.loc["b", days[:2]] = 0  # no price on the first two days
    m.loc["c"] = 0  # never listed
    return m.mask(m == 0)


def main():
    m = synthetic()
    t = fd.targets(m)
    assert t.loc["a", "start"] == 1000 and t.loc["a", "first7"] == 1000  # median, one spike day ignored
    assert t.loc["b", "start"] == 1000 and t.loc["b", "n_priced"] == 53  # zeros are missing, not prices
    assert np.isnan(t.loc["c", "start"]) and np.isnan(t.loc["c", "last14"])
    m2 = m.copy()
    m2.iloc[:, 30:] = 5  # changing later days must not move the launch target
    assert (fd.targets(m2).loc[["a", "b"], "start"] == t.loc[["a", "b"], "start"]).all()
    print("synthetic checks passed")

    if os.path.exists(fd.DIR + "final_cards.csv"):
        cards, real = fd.load_cards(), fd.daily_matrix()
        assert cards.index.is_unique and set(cards.index) == set(real.index)
        assert real.shape == (len(cards), 55) and (real.fillna(1) > 0).all().all()
        linked = cards["player_id"].notna()
        assert cards.loc[linked, "player_id"].is_unique
        print(f"real files: {len(cards)} cards, {linked.sum()} linked to Kaggle, "
              f"{real.isna().all(axis=1).sum()} never priced")
        print(cards["link_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
