"""Card-entry model: launch and settled price from what is printed on a card, for cards not in the dataset (e.g. promos).

Run:  PYTHONPATH=src .venv/bin/python src/card_entry.py train     # fit on the 342 TRAIN cards -> data/models/entry_v1.joblib + .json
      PYTHONPATH=src .venv/bin/python src/card_entry.py test      # score the 86 locked test cards (logged as a test look)
      PYTHONPATH=src .venv/bin/python src/card_entry.py predict --rating 88 --pos ST --pac 92 --sho 85 --pas 79 --dri 90 --def 60 --phy 73 \
                                                           --sm 4 --wf 5 [--female] [--acc 90 --agi 92] [--fbr 94]

Inputs are the card face only: rating, position, the six face stats (goalkeepers: DIV HAN KIC REF SPD POS), skill moves,
weak foot, men's or women's; optionally acceleration + agility, and Futbin's best-role rating. One model per set of inputs
given, so a missing optional input is never guessed. Same structure as portable.py v4 (rating ladder + trees on the rest,
settled fits absolute error, 80% ranges from held-out errors inside train). data/models/entry_v1.json holds the trees so
the dashboard can compute the same prices in the browser; check_card_entry.py proves they match.

What the model knows: base gold cards rated 82-91 priced in the launch market (first 3 days) and settled market (last 14
days to 9 Nov). A promo is priced as "a base gold with these stats would cost"; it does not know promo supply, release
timing or untradeable copies.
"""
import argparse
import datetime as dt
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd

import portable as pt

MODEL, JSON_OUT, TEST_OUT = "data/models/entry_v1.joblib", "data/models/entry_v1.json", "data/models/entry_test_v1.json"
FACE = ["rating", "pace", "shooting", "passing", "dribbling", "defending", "physicality", "skill_moves", "weak_foot", "female"]
POS = ["GK", "CB", "LB", "RB", "CDM", "CM", "CAM", "LM", "RM", "LW", "RW", "ST"]
FAMILY = {"GK": "GK", "CB": "DEF", "LB": "DEF", "RB": "DEF", "CDM": "MID", "CM": "MID", "CAM": "MID", "LM": "MID", "RM": "MID",
          "LW": "ATT", "RW": "ATT", "ST": "ATT"}
POSC = ["is_gk", "is_def", "is_mid", "is_att", "is_wide"]
VARIANTS = {"face": FACE + POSC, "face+burst": FACE + POSC + ["acceleration", "agility"],
            "face+role": FACE + POSC + ["fbr"], "face+burst+role": FACE + POSC + ["acceleration", "agility", "fbr"]}


def pos_cols(pos):
    pos = pd.Series(pos).astype(str).values
    fam = np.array([FAMILY.get(p, "MID") for p in pos])
    return {"is_gk": (fam == "GK").astype(float), "is_def": (fam == "DEF").astype(float), "is_mid": (fam == "MID").astype(float),
            "is_att": (fam == "ATT").astype(float), "is_wide": np.isin(pos, ["LB", "RB", "LM", "RM", "LW", "RW"]).astype(float)}


def features():
    """The card-face table for the cards of the pull (index fb_id), built from the Kaggle row and Futbin role rating."""
    cards, _S, R = pt.frames()
    X = R[FACE].astype(float).copy()
    for k, v in pos_cols(R["pos"]).items():
        X[k] = v
    X["acceleration"], X["agility"] = R["movement_acceleration"].astype(float), R["movement_agility"].astype(float)
    X["fbr"] = R["fbr"].astype(float)
    return cards, X


def variant_for(given):
    burst, role = "acceleration" in given and "agility" in given, "fbr" in given
    return "face" + ("+burst" if burst else "") + ("+role" if role else "")


def tree_json(model):
    """Every tree of a fitted HistGradientBoostingRegressor as plain lists (numeric splits only)."""
    trees = []
    for (pred,) in model._predictors:
        n = pred.nodes
        assert not n["is_categorical"].any(), "the card-entry model has no categorical splits"
        trees.append({"v": n["value"].round(10).tolist(), "f": n["feature_idx"].tolist(), "t": n["num_threshold"].tolist(),
                      "m": n["missing_go_to_left"].astype(int).tolist(), "l": n["left"].tolist(), "r": n["right"].tolist(),
                      "leaf": n["is_leaf"].astype(int).tolist()})
    return {"baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def walk(tj, x):
    """Pure-python prediction from tree_json output; the dashboard's JavaScript does exactly this."""
    s = tj["baseline"]
    for t in tj["trees"]:
        i = 0
        while not t["leaf"][i]:
            v = x[t["f"][i]]
            left = t["m"][i] if v is None or (isinstance(v, float) and np.isnan(v)) else v <= t["t"][i]
            i = t["l"][i] if left else t["r"][i]
        s += t["v"][i]
    return s


def ladder_json(lad):
    return {"x": lad.X_thresholds_.tolist(), "y": lad.y_thresholds_.tolist()}


def cmd_train(_):
    cards, X = features()
    tr, te = pt.split_ids(cards)
    assert not set(tr) & set(te)
    rating = cards.loc[tr, "rating"].values
    b = {"trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "train_ids": sorted(tr), "models": {}}
    js = {"version": "entry_v1", "trained_at": b["trained_at"], "n_train": len(tr), "floor": pt.FLOOR, "edges": list(map(float, pt.EDGES)),
          "rating_range": [int(rating.min()), int(rating.max())], "variants": VARIANTS,
          "input_range": {c: [float(X.loc[tr, c].min()), float(X.loc[tr, c].max())] for c in X.columns}, "models": {}}
    for v, cols in VARIANTS.items():
        for t, name in pt.TARGETS.items():
            m = pt.fit_price(X.loc[tr, cols], rating, np.log(cards.loc[tr, t].values), pt.cfg_for(t))
            b["models"][(v, t)] = m
            js["models"][f"{v}|{name}"] = {"cols": cols, "q80": m["q80"], "ladder": ladder_json(m["ladder"]), **tree_json(m["model"])}
            print(f"{v:16s} {name:8s} CV MAE(log) {m['cv_mae_log']:.3f}  ranges hold {m['nested_cover']:.0%} inside train  "
                  f"half-widths {[round(x, 2) for x in m['q80']]}", flush=True)
    joblib.dump(b, MODEL)
    json.dump(js, open(JSON_OUT, "w"), separators=(",", ":"))
    print(f"wrote {MODEL} and {JSON_OUT} ({os.path.getsize(JSON_OUT) // 1024} KB)")


def predict(b, X, v, t):
    """Price, 80% range and confidence band for rows of X with variant v and target t (numpy arrays)."""
    m = b["models"][(v, t)]
    p, lo, hi, band = pt.predict_price(m, X[m["cols"]], X["rating"].values)
    return np.maximum(np.exp(p), pt.FLOOR), np.exp(lo), np.exp(hi), band


def cmd_test(_):
    cards, X = features()
    b = joblib.load(MODEL)
    tr, te = pt.split_ids(cards)
    assert sorted(tr) == b["train_ids"], "model was not trained on exactly the locked train cards"
    res = {}
    for v in VARIANTS:
        for t, name in pt.TARGETS.items():
            a = cards.loc[te, t].values
            p, lo, hi, band = predict(b, X.loc[te], v, t)
            e = np.abs(p - a) / a
            rng = np.random.RandomState(0)
            boot = [np.median(e[rng.randint(0, len(e), len(e))]) * 100 for _ in range(2000)]
            res[f"{v}|{name}"] = r = {"n": len(te), "median_err": round(float(np.median(e)) * 100, 1),
                                      "ci": [round(float(np.percentile(boot, 2.5)), 1), round(float(np.percentile(boot, 97.5)), 1)],
                                      "within20": round(float(np.mean(e < .2)) * 100, 1),
                                      "range_coverage": round(float(np.mean((a >= lo) & (a <= hi))) * 100, 1),
                                      "by_band": {k: round(float(np.median(e[band == i])) * 100, 1) for i, k in enumerate(("under 3K", "3K-20K", "20K+")) if (band == i).any()}}
            print(f"{v:16s} {name:8s} median err {r['median_err']:5.1f}% (95% CI {r['ci'][0]}-{r['ci'][1]})  within 20% {r['within20']:5.1f}%  "
                  f"range covers {r['range_coverage']}%  by predicted band {r['by_band']}")
    with open(pt.LOG, "a") as f:
        f.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "what": "card-entry model v1 test", "results": res}) + "\n")
    looks = sum(1 for _ in open(pt.LOG))
    json.dump({"results": res, "test_looks": looks}, open(TEST_OUT, "w"))
    print(f"test set looked at {looks} time(s) so far; wrote {TEST_OUT}")


def cmd_predict(a):
    b = joblib.load(MODEL)
    row = {"rating": a.rating, "pace": a.pac, "shooting": a.sho, "passing": a.pas, "dribbling": a.dri, "defending": a.defending,
           "physicality": a.phy, "skill_moves": a.sm, "weak_foot": a.wf, "female": float(a.female),
           "acceleration": a.acc, "agility": a.agi, "fbr": a.fbr}
    row.update({k: v[0] for k, v in pos_cols([a.pos]).items()})
    given = {k for k, v in row.items() if v is not None}
    v = variant_for(given)
    X = pd.DataFrame([{k: (np.nan if x is None else x) for k, x in row.items()}], dtype=float)
    print(f"inputs used: {v}")
    if not 82 <= a.rating <= 91:
        print(f"WARNING: rating {a.rating} is outside the 82-91 the model was trained on; treat the result as a rough guess")
    for t, name in pt.TARGETS.items():
        p, lo, hi, band = predict(b, X, v, t)
        print(f"  {name:8s} {p[0]:>11,.0f}  (80% range {max(lo[0], pt.FLOOR):,.0f} to {hi[0]:,.0f}, {('high', 'medium', 'low')[band[0]]} confidence)")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "test", "predict"])
    p.add_argument("--rating", type=int); p.add_argument("--pos", default="ST")
    for k in ("pac", "sho", "pas", "dri", "phy", "sm", "wf"):
        p.add_argument(f"--{k}", type=float)
    p.add_argument("--def", dest="defending", type=float)
    p.add_argument("--female", action="store_true")
    p.add_argument("--acc", type=float); p.add_argument("--agi", type=float); p.add_argument("--fbr", type=float)
    a = p.parse_args()
    {"train": cmd_train, "test": cmd_test, "predict": cmd_predict}[a.cmd](a)
