"""Self-check for portable.py: range maths, floor, placeholder rule on synthetic data, then the real split and model.

Run:  PYTHONPATH=src .venv/bin/python src/check_portable.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

import portable as pt


class Const:
    def __init__(self, v):
        self.v = v

    def predict(self, X):
        return np.full(len(X), self.v)


def fake_model(rel, q=0.2):
    lad = pt.fit_ladder(np.array([82, 85, 88, 91]), np.log([700, 3000, 15000, 60000]))
    return {"cols": ["x"], "cats": {}, "ladder": lad, "q80": [q, q, q], "model": Const(rel)}


def main():
    e = np.arange(1, 101, dtype=float)
    assert pt.conformal(e, 0.8) >= 80 and np.mean(e <= pt.conformal(e, 0.8)) >= 0.8
    q = pt.band_q(e, np.array([0] * 90 + [2] * 10), 0.8)
    assert q[2] == pt.conformal(e, 0.9), "a band with under 20 errors must borrow the wider overall width"
    lad = pt.fit_ladder(np.array([82, 82, 83, 84, 84, 85]), np.array([7.0, 6.5, 6.9, 6.8, 7.2, 8.0]))
    assert np.all(np.diff(lad.predict(np.arange(82, 86))) >= 0), "the ladder must never fall as rating rises"

    # placeholder and floor: four cards, rating 82 (ladder ~700)
    b = {"price": {"start": {"roles": fake_model(0.0)}, "last14": {"roles": fake_model(-1.0)}}, "rating_range": [82, 91]}
    X = pd.DataFrame({"x": [0, 0, 0, 0]}, index=["near", "far", "none", "rich"])
    rating = np.array([82, 82, 82, 82])
    obs = pd.DataFrame({"launch_lo": [650, 5000, np.nan, 650], "launch_hi": [900, 9000, np.nan, 900], "launch_mid": [700, 7000, np.nan, 700],
                        "settled_lo": [650, 650, np.nan, 650], "settled_hi": [800, 800, np.nan, 800], "settled_mid": [700, 700, np.nan, 700]},
                       index=["near", "far", "none", "rich"])
    P = pt.predict_all(b, X, rating, "roles", obs=obs)
    assert (P["settled_pred"] >= pt.FLOOR).all() and (P["settled_low"] >= pt.FLOOR - 1e-6).all(), "nothing below the market floor"
    assert P.loc["near", "launch_source"] == "model", "overlapping observed range keeps the model"
    assert P.loc["far", "launch_source"] == "observed" and P.loc["far", "launch_shown"] == 7000, "a far-off prediction shows the observed range"
    assert P.loc["none", "launch_source"] == "model", "no observed prices: keep the model"
    assert (P["launch_pred"] > 0).all() and "launch_shown_low" in P
    b2 = {"price": {"start": {"roles": fake_model(4.0)}, "last14": {"roles": fake_model(4.0)}}, "rating_range": [82, 91]}
    P2 = pt.predict_all(b2, X, rating, "roles", obs=obs)
    assert P2.loc["rich", "settled_confidence"] == "low" and P2.loc["rich", "settled_source"] == "observed", "low confidence uses the observed range"
    print("synthetic checks passed")

    if os.path.exists(pt.SPLIT):
        sp = json.load(open(pt.SPLIT))
        tr, te = set(sp["train"]), set(sp["test"])
        assert not tr & te and len(tr) == 342 and len(te) == 86, "split must be 342 / 86 and disjoint"
        o = pt.observed()
        ok = o.dropna()
        assert ((ok.launch_lo <= ok.launch_mid) & (ok.launch_mid <= ok.launch_hi) & (ok.settled_lo <= ok.settled_hi)).all()
        assert ok.values.min() >= pt.FLOOR
        if os.path.exists(pt.MODEL):
            b = joblib.load(pt.MODEL)
            assert set(b["train_ids"]) == tr, "model must be trained on exactly the locked train cards"
            assert not set(b["train_ids"]) & te, "a test card was used in training"
            for t in pt.TARGETS:
                for w in ("roles", "stats"):
                    assert b["price"][t][w]["nested_cover"] >= 0.8 or b["price"][t][w]["level"] == pt.LEVELS[-1]
            cards, _S, R = pt.frames()
            i = sorted(tr & set(cards.index))[0]
            drv, P, _w, typical = pt.drivers(b, R, cards, i)
            assert [g for g, _ in sorted(drv)] == sorted(pt.GROUPS) and typical >= pt.FLOOR and len(P) >= 8 and not set(P.index) & te, "drivers compare with train peers only"
            v = pt.value_table()
            assert len(v) == len(cards) and set(v["verdict"]) <= {"fair", "undervalued", "overvalued"}
            assert not ((v["verdict"] == "undervalued") & (v["settled_actual"] <= pt.FLOOR * 1.1)).any(), "a card at the floor cannot be undervalued"
            print(f"real checks passed: split 342/86, model trained on train cards only, levels "
                  f"{ {t: b['price'][t]['roles']['level'] for t in pt.TARGETS} }")
        else:
            print("real checks passed (no model file yet)")


if __name__ == "__main__":
    main()
