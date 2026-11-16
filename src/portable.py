"""The working model, on the one dataset we have (2026-11-10 pull), with a locked train/test split.

Run:  PYTHONPATH=src .venv/bin/python src/portable.py train      # fit on the 342 TRAIN cards -> data/models/price_v2.joblib
      PYTHONPATH=src .venv/bin/python src/portable.py test       # score the 86 locked TEST cards (logged; do this rarely)
      PYTHONPATH=src .venv/bin/python src/portable.py card "Name"   # one player: predictions, ranges, actuals, train or test
      PYTHONPATH=src .venv/bin/python src/portable.py export     # every card -> data/models/cards_v2.csv (for the dashboard)
      PYTHONPATH=src .venv/bin/python src/portable.py predict --players data/kaggle/players.csv [--out preds.csv]

Three things are predicted for each card, from stats and Futbin role rating/rank (never popularity):
  launch price   median of the first 3 priced days
  settled price  median of the last 14 days
  rise/drop      settled against launch, given the real launch price

Prices are modelled relative to a rating ladder (typical log price per rating). Every number carries an 80% range
taken from held-out errors inside the train cards, and a confidence flag. Settings come from holdout.py `select`
(cross-validation on train cards only). Nothing here reads a test card except `test`, `card` and `export`,
which only score or display them.
"""
import argparse
import datetime as dt
import json
import math
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

import final_dataset as fd
from holdout import CHOICE, LOG, SPLIT
from kaggle_features import build_features
from kaggle_players import load_players
from train import IDS

MODEL, CARDS_OUT = "data/models/price_v2.joblib", "data/models/cards_v2.csv"
TARGETS = {"start": "launch", "last14": "settled"}
EDGES = [np.log(3000), np.log(20000)]  # predicted-price bands for ranges and confidence
CATS = ["pos", "pos_family", "best_role"]
SEEDS = (0, 1, 2)


def cast(X, cols, cats):
    """Same columns and category levels as in training; unseen levels become missing."""
    X = X.reindex(columns=cols).copy()
    for c, levels in cats.items():
        X[c] = pd.Categorical(X[c].astype(object), categories=levels)
    return X


def fit_ladder(rating, y):
    """Typical log price per rating, never falling as rating rises."""
    g = pd.Series(y).groupby(np.asarray(rating))
    return IsotonicRegression(out_of_bounds="clip").fit(g.median().index.values, g.median().values, sample_weight=g.size().values)


def gbr(cfg):
    return HistGradientBoostingRegressor(max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                         min_samples_leaf=cfg["min_leaf"], l2_regularization=1.0,
                                         categorical_features="from_dtype", random_state=0)


def conformal(abs_err, level=0.8):
    """Range half-width that held-out errors stayed inside `level` of the time (finite-sample corrected)."""
    n = len(abs_err)
    return float(np.quantile(abs_err, min(1.0, math.ceil((n + 1) * level) / n)))


def frames():
    """Cards of the pull with targets, and their stats / stats+roles frames (index fb_id)."""
    cards = fd.load_cards()
    cards = cards[cards["player_id"].notna()].join(fd.targets(fd.daily_matrix()))
    cards = cards[cards["start"].notna() & cards["last14"].notna()]
    S = build_features(load_players()).drop(columns=IDS).loc[cards["player_id"].astype(str)]
    S.index = cards.index
    return cards, S, S.join(fd.role_features(cards).astype({"best_role": object}))


def split_ids(cards):
    sp = json.load(open(SPLIT))
    return [i for i in sp["train"] if i in cards.index], [i for i in sp["test"] if i in cards.index]


def fit_price(X, rating, y, cfg):
    """One relative-price model plus its ladder and range widths, all from the cards given."""
    cats = {c: sorted(X[c].dropna().unique()) for c in CATS if c in X}
    Xc = cast(X, list(X.columns), cats)
    oof = np.zeros((len(SEEDS), len(y)))
    for si, s in enumerate(SEEDS):  # held-out predictions inside train, ladder refitted in each fold
        for tr, te in KFold(5, shuffle=True, random_state=s).split(Xc):
            lad = fit_ladder(rating[tr], y[tr])
            oof[si, te] = lad.predict(rating[te]) + gbr(cfg).fit(Xc.iloc[tr], y[tr] - lad.predict(rating[tr])).predict(Xc.iloc[te])
    err, band = np.abs(oof - y).ravel(), np.digitize(oof, EDGES).ravel()
    q = [conformal(err[band == k]) if (band == k).sum() >= 20 else conformal(err, 0.9) for k in range(3)]
    lad = fit_ladder(rating, y)
    return {"cols": list(X.columns), "cats": cats, "ladder": lad, "q80": q, "cv_mae_log": float(np.mean(np.abs(oof.mean(0) - y))),
            "model": gbr(cfg).fit(Xc, y - lad.predict(rating))}


def fit_drop(X, log_start, y, cfg):
    X = X.assign(log_start=log_start)
    cats = {c: sorted(X[c].dropna().unique()) for c in CATS if c in X}
    Xc = cast(X, list(X.columns), cats)
    oof = np.zeros((len(SEEDS), len(y)))
    for si, s in enumerate(SEEDS):
        for tr, te in KFold(5, shuffle=True, random_state=s).split(Xc):
            oof[si, te] = gbr(cfg).fit(Xc.iloc[tr], y[tr]).predict(Xc.iloc[te])
    return {"cols": list(X.columns), "cats": cats, "q80": conformal(np.abs(oof - y).ravel()), "cv_mae_log": float(np.mean(np.abs(oof.mean(0) - y))),
            "model": gbr(cfg).fit(Xc, y)}


def predict_price(m, X, rating):
    p = m["ladder"].predict(np.asarray(rating, float)) + m["model"].predict(cast(X, m["cols"], m["cats"]))
    band = np.digitize(p, EDGES)
    return p, np.array(m["q80"])[band], band


def predict_all(b, X, rating, which, log_start=None):
    """Table of predictions. `log_start` (real launch prices) switches on the rise/drop model."""
    out = pd.DataFrame(index=X.index)
    for t, name in TARGETS.items():
        p, q, band = predict_price(b["price"][t][which], X, rating)
        out[f"{name}_pred"], out[f"{name}_low"], out[f"{name}_high"] = np.exp(p), np.exp(p - q), np.exp(p + q)
        out[f"{name}_confidence"] = np.where(band == 2, "low", np.where(band == 1, "medium", "high"))
    lo, hi = b["rating_range"]
    out["in_coverage"] = (np.asarray(rating) >= lo) & (np.asarray(rating) <= hi)
    if log_start is not None and which == "roles":
        d = b["drop"]
        dp = d["model"].predict(cast(X.assign(log_start=log_start), d["cols"], d["cats"]))
        out["drop_pred_pct"], out["drop_low_pct"], out["drop_high_pct"] = (np.exp(dp) - 1) * 100, (np.exp(dp - d["q80"]) - 1) * 100, (np.exp(dp + d["q80"]) - 1) * 100
    else:
        out["drop_pred_pct"] = (out["settled_pred"] / out["launch_pred"] - 1) * 100
    return out


def cmd_train(_):
    cards, S, R = frames()
    tr, _te = split_ids(cards)
    cfg = json.load(open(CHOICE))["selected"]
    rating = cards.loc[tr, "rating"].values
    b = {"cfg": cfg, "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "n_train": len(tr),
         "rating_range": [int(rating.min()), int(rating.max())], "price": {}}
    for t in TARGETS:
        y = np.log(cards.loc[tr, t].values)
        b["price"][t] = {"stats": fit_price(S.loc[tr], rating, y, cfg), "roles": fit_price(R.loc[tr], rating, y, cfg)}
        print(f"{TARGETS[t]:8s} held-out MAE(log) inside train: stats {b['price'][t]['stats']['cv_mae_log']:.3f}, roles {b['price'][t]['roles']['cv_mae_log']:.3f}; "
              f"range half-widths (log) by band: {[round(x, 2) for x in b['price'][t]['roles']['q80']]}")
    b["drop"] = fit_drop(R.loc[tr], np.log(cards.loc[tr, "start"].values), np.log(cards.loc[tr, "last14"].values / cards.loc[tr, "start"].values), cfg)
    print(f"rise/drop held-out MAE(log) inside train: {b['drop']['cv_mae_log']:.3f}, range half-width {b['drop']['q80']:.2f}")
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    joblib.dump(b, MODEL)
    print(f"trained on {len(tr)} train cards with {cfg}; wrote {MODEL}")


def evaluate(cards, P, ids):
    """Metrics for the cards in `ids` from a prediction table."""
    res = {}
    for t, name in TARGETS.items():
        a, p = cards.loc[ids, t].values, P.loc[ids, f"{name}_pred"].values
        e = np.abs(p - a) / a
        conf = P.loc[ids, f"{name}_confidence"].values
        rng = np.random.RandomState(0)
        boot = [np.median(e[rng.randint(0, len(e), len(e))]) * 100 for _ in range(2000)]
        res[name] = {"n": len(ids), "median_err": round(float(np.median(e)) * 100, 1), "ci_low": round(float(np.percentile(boot, 2.5)), 1),
                     "ci_high": round(float(np.percentile(boot, 97.5)), 1), "within20": round(float(np.mean(e < .2)) * 100, 1),
                     "range_coverage": round(float(np.mean((a >= P.loc[ids, f"{name}_low"].values) & (a <= P.loc[ids, f"{name}_high"].values))) * 100, 1),
                     "by_confidence": {c: {"n": int((conf == c).sum()), "median_err": round(float(np.median(e[conf == c])) * 100, 1)} for c in ("high", "medium", "low") if (conf == c).any()}}
    d = np.log(cards.loc[ids, "last14"].values / cards.loc[ids, "start"].values)
    dp = np.log(1 + P.loc[ids, "drop_pred_pct"].values / 100)
    res["drop"] = {"n": len(ids), "mae_log": round(float(np.mean(np.abs(dp - d))), 3), "mae_log_constant": round(float(np.mean(np.abs(d - np.median(d)))), 3),
                   "auc_fell20": round(float(roc_auc_score(d < -.2, -dp)), 2), "auc_rose20": round(float(roc_auc_score(d > .2, dp)), 2),
                   "n_fell20": int((d < -.2).sum()), "n_rose20": int((d > .2).sum()),
                   "direction_acc": round(float(np.mean(np.sign(dp[np.abs(d) > .2]) == np.sign(d[np.abs(d) > .2]))) * 100, 1),
                   "range_coverage": round(float(np.mean((d >= np.log(1 + P.loc[ids, "drop_low_pct"].values / 100)) & (d <= np.log(1 + P.loc[ids, "drop_high_pct"].values / 100)))) * 100, 1)}
    return res


def cmd_test(_):
    cards, S, R = frames()
    b = joblib.load(MODEL)
    _tr, te = split_ids(cards)
    res = {}
    for which, X in (("roles", R), ("stats", S)):
        P = predict_all(b, X.loc[te], cards.loc[te, "rating"].values, which, np.log(cards.loc[te, "start"].values))
        if which == "stats":
            P["drop_low_pct"], P["drop_high_pct"] = np.nan, np.nan
        res[which] = evaluate(cards, P, te)
        for name in ("launch", "settled"):
            r = res[which][name]
            print(f"{which:5s} {name:8s}: median err {r['median_err']}% (95% CI {r['ci_low']}-{r['ci_high']}), within 20% {r['within20']}%, range covers {r['range_coverage']}%, by confidence {r['by_confidence']}")
        if which == "roles":
            r = res[which]["drop"]
            print(f"roles rise/drop: MAE(log) {r['mae_log']} vs constant {r['mae_log_constant']}; AUC fell>20% {r['auc_fell20']} (n={r['n_fell20']}), rose>20% {r['auc_rose20']} (n={r['n_rose20']}); direction right {r['direction_acc']}% of moves over 20%; range covers {r['range_coverage']}%")
    with open(LOG, "a") as f:
        f.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "what": "portable v2 test", "results": res}) + "\n")
    json.dump({"tested_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "cfg": b["cfg"], "n_train": b["n_train"], "results": res,
               "test_looks": sum(1 for _ in open(LOG))}, open("data/models/test_v2.json", "w"))
    print(f"test set looked at {sum(1 for _ in open(LOG))} time(s) so far")


def all_cards():
    cards, S, R = frames()
    b = joblib.load(MODEL)
    tr, te = split_ids(cards)
    P = predict_all(b, R, cards["rating"].values, "roles", np.log(cards["start"].values))
    P.insert(0, "split", ["test" if i in set(te) else "train" for i in P.index])
    keep = ["name", "rating", "pos", "pac", "sho", "pas", "dri", "def", "phy", "sm", "wf", "best_role", "role1_rank", "start", "last14"]
    out = cards[keep].rename(columns={"start": "launch_actual", "last14": "settled_actual", "role1_rank": "role_rank"}).join(P)
    out["drop_actual_pct"] = (out["settled_actual"] / out["launch_actual"] - 1) * 100
    return out


def cmd_export(_):
    out = all_cards()
    out.round(1).to_csv(CARDS_OUT)
    print(f"{len(out)} cards ({(out.split == 'test').sum()} test) -> {CARDS_OUT}")


def cmd_card(a):
    out = all_cards()
    hit = out[out["name"].str.contains(a.name, case=False, na=False)]
    if hit.empty:
        print("no card matches", a.name); return
    for _, r in hit.iterrows():
        note = "TEST card: the model never trained on it" if r["split"] == "test" else "train card: the model has seen its prices, so these errors are flattering"
        print(f"\n{r['name']} ({r['rating']} {r['pos']})  [{note}]")
        for name in ("launch", "settled"):
            print(f"  {name:8s} predicted {r[name + '_pred']:>12,.0f}  range {r[name + '_low']:,.0f} to {r[name + '_high']:,.0f}  ({r[name + '_confidence']} confidence)   actual {r[name + '_actual']:,.0f}")
        print(f"  rise/drop from launch: predicted {r['drop_pred_pct']:+.0f}% (range {r['drop_low_pct']:+.0f}% to {r['drop_high_pct']:+.0f}%)   actual {r['drop_actual_pct']:+.0f}%")


def cmd_predict(a):
    b = joblib.load(MODEL)
    pl = load_players(a.players)
    pl = pl[pl["overall_rating"] >= a.min_rating]
    X = build_features(pl).drop(columns=IDS)
    out = predict_all(b, X, pl["overall_rating"].values, "stats")
    out.insert(0, "rating", pl["overall_rating"].values)
    out.insert(0, "name", (pl["name"] if "name" in pl else pl["common_name"]).values)
    out.index.name = "player_id"
    path = a.out or "data/models/predictions.csv"
    out.round(1).to_csv(path)
    print(out.sort_values("settled_pred", ascending=False).head(10)[["name", "rating", "launch_pred", "settled_pred", "settled_low", "settled_high", "settled_confidence", "in_coverage"]].round(0).to_string())
    print(f"{len(out)} cards -> {path} (stats-only model; {int((~out.in_coverage).sum())} outside the ratings it was trained on)")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "test", "card", "export", "predict"])
    p.add_argument("name", nargs="?")
    p.add_argument("--players", default="data/kaggle/players.csv"); p.add_argument("--out")
    p.add_argument("--min-rating", type=int, default=82)
    a = p.parse_args()
    {"train": cmd_train, "test": cmd_test, "card": cmd_card, "export": cmd_export, "predict": cmd_predict}[a.cmd](a)
