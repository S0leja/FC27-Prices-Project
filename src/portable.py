"""The working model, on the one dataset we have (2026-11-10 pull), with a locked train/test split.

Run:  PYTHONPATH=src .venv/bin/python src/portable.py select-launch  # settings for the launch model, train cards only
      PYTHONPATH=src .venv/bin/python src/portable.py train          # fit on the 342 TRAIN cards -> data/models/price_v4.joblib
      PYTHONPATH=src .venv/bin/python src/portable.py test           # score the 86 locked TEST cards (logged; do this rarely)
      PYTHONPATH=src .venv/bin/python src/portable.py card "Name"    # one player: predictions, ranges, actuals, train or test
      PYTHONPATH=src .venv/bin/python src/portable.py export         # every card -> data/models/cards_v4.csv (for the dashboard)
      PYTHONPATH=src .venv/bin/python src/portable.py report "Name"  # one card: prices, rise/drop, value verdict, what moves its price
      PYTHONPATH=src .venv/bin/python src/portable.py value [--top 15]  # under/overvalued list, every card scored by a model that never saw it
      PYTHONPATH=src .venv/bin/python src/portable.py predict [--players data/kaggle/players.csv] [--out preds.csv]

Three things are predicted for each card, from stats and Futbin role rating/rank (never popularity):
  launch price   median of the first 3 priced days
  settled price  median of the last 14 days
  rise/drop      settled against launch, given the real launch price

Prices are modelled relative to a rating ladder (typical log price per rating). Each prediction has an 80% range
whose width is checked by nested cross-validation inside the train cards, and nothing is predicted below the
market floor (650 coins, the lowest price any card traded at). When the model goes too far (low confidence, or its
range does not touch the card's real Futbin price range for that window), the card shows the observed Futbin range
instead, marked "observed". The model's own prediction is always kept and is what the test scores measure.

Settings: settled from holdout.py `select`, launch from `select-launch`; both use train cards only.
"""
import argparse
import datetime as dt
import itertools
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

MODEL, CARDS_OUT, TEST_OUT = "data/models/price_v4.joblib", "data/models/cards_v4.csv", "data/models/test_v4.json"
VALUE_OUT = "data/models/value_v4.csv"
# v4: the settled model fits absolute error (aims at the median price, the reported metric). Chosen by train-only CV:
# fresh fold seeds 10-14 gave median error -1.8 points (95% CI -2.8 to -1.1), within 20% +4.0 (+1.2 to +7.0).
# Launch showed no gain and keeps squared error; the rise/drop model is unchanged.
LOSS = {"last14": "absolute_error"}
SELECT_START = "data/splits/selected_start_v1.json"
TARGETS = {"start": "launch", "last14": "settled"}
EDGES = [np.log(3000), np.log(20000)]  # predicted-price bands for ranges and confidence
CATS = ["pos", "pos_family", "best_role"]
SEEDS = (0, 1, 2)
FLOOR = 650.0
LEVELS = [round(x, 2) for x in np.arange(0.80, 0.97, 0.01)]
GRID = [dict(leaves=l, min_leaf=m, lr=lr, iters=it) for l, m, (lr, it) in
        itertools.product((4, 8, 16), (3, 5, 8, 15), ((0.05, 300), (0.03, 600), (0.1, 150)))]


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
                                         categorical_features="from_dtype", random_state=0, loss=cfg.get("loss", "squared_error"))


def conformal(abs_err, level):
    """Range half-width that held-out errors stayed inside `level` of the time (finite-sample corrected)."""
    n = len(abs_err)
    return float(np.quantile(abs_err, min(1.0, math.ceil((n + 1) * level) / n)))


def band_q(err, band, level):
    """Half-width per predicted-price band; a band with too few errors borrows a wider overall width."""
    return [conformal(err[band == k], level) if (band == k).sum() >= 20 else conformal(err, min(0.99, level + 0.1)) for k in range(3)]


def frames():
    """Cards of the pull with targets, and their stats / stats+roles frames (index fb_id)."""
    cards = fd.load_cards()
    cards = cards[cards["player_id"].notna()].join(fd.targets(fd.daily_matrix()))
    cards = cards[cards["start"].notna() & cards["last14"].notna()]
    S = build_features(load_players()).drop(columns=IDS).loc[cards["player_id"].astype(str)]
    S.index = cards.index
    return cards, S, S.join(fd.role_features(cards).astype({"best_role": object}))


def observed(m=None):
    """The card's real Futbin price range in each target window (min, max, median), index fb_id."""
    m = fd.daily_matrix() if m is None else m
    first = [r[~np.isnan(r)][:fd.LAUNCH_DAYS] for r in m.to_numpy(dtype=float)]
    out = pd.DataFrame(index=m.index)
    out["launch_lo"] = [s.min() if len(s) else np.nan for s in first]
    out["launch_hi"] = [s.max() if len(s) else np.nan for s in first]
    out["launch_mid"] = [np.median(s) if len(s) else np.nan for s in first]
    last = m.iloc[:, -14:]
    out["settled_lo"], out["settled_hi"], out["settled_mid"] = last.min(axis=1), last.max(axis=1), last.median(axis=1)
    return out


def split_ids(cards):
    sp = json.load(open(SPLIT))
    return [i for i in sp["train"] if i in cards.index], [i for i in sp["test"] if i in cards.index]


def cfg_for(target):
    path = SELECT_START if target == "start" and os.path.exists(SELECT_START) else CHOICE
    cfg = {k: v for k, v in json.load(open(path))["selected"].items() if k in ("leaves", "min_leaf", "lr", "iters")}
    if target in LOSS:
        cfg["loss"] = LOSS[target]
    return cfg


def oof_price(Xc, rating, y, cfg, seeds=SEEDS):
    """Held-out log-price predictions, ladder refitted inside each fold; shape (seeds, cards)."""
    oof = np.zeros((len(seeds), len(y)))
    for si, s in enumerate(seeds):
        for tr, te in KFold(5, shuffle=True, random_state=s).split(Xc):
            lad = fit_ladder(rating[tr], y[tr])
            oof[si, te] = lad.predict(rating[te]) + gbr(cfg).fit(Xc.iloc[tr], y[tr] - lad.predict(rating[tr])).predict(Xc.iloc[te])
    return oof


def nested_level(Xc, rating, y, cfg):
    """Smallest nominal level whose ranges held 80% of truly unseen cards in nested CV inside the train cards."""
    inner, outer = [], []
    for o_tr, o_te in KFold(5, shuffle=True, random_state=100).split(Xc):
        oof = oof_price(Xc.iloc[o_tr], rating[o_tr], y[o_tr], cfg)
        inner.append((np.abs(oof - y[o_tr]).ravel(), np.digitize(oof, EDGES).ravel()))
        lad = fit_ladder(rating[o_tr], y[o_tr])
        p = lad.predict(rating[o_te]) + gbr(cfg).fit(Xc.iloc[o_tr], y[o_tr] - lad.predict(rating[o_tr])).predict(Xc.iloc[o_te])
        outer.append((np.abs(p - y[o_te]), np.digitize(p, EDGES)))
    cover = {}
    for L in LEVELS:
        hit = [e <= np.array(band_q(ie, ib, L))[b] for (ie, ib), (e, b) in zip(inner, outer)]
        cover[L] = float(np.mean(np.concatenate(hit)))
    level = next((L for L in LEVELS if cover[L] >= 0.80), LEVELS[-1])
    return level, cover


def fit_price(X, rating, y, cfg):
    """One relative-price model, its ladder and range widths, all from the cards given."""
    cats = {c: sorted(X[c].dropna().unique()) for c in CATS if c in X}
    Xc = cast(X, list(X.columns), cats)
    level, cover = nested_level(Xc, rating, y, cfg)
    oof = oof_price(Xc, rating, y, cfg)
    q = band_q(np.abs(oof - y).ravel(), np.digitize(oof, EDGES).ravel(), level)
    lad = fit_ladder(rating, y)
    return {"cols": list(X.columns), "cats": cats, "ladder": lad, "q80": q, "level": level, "nested_cover_at_80": round(cover[0.8], 3),
            "nested_cover": round(cover[level], 3), "cv_mae_log": float(np.mean(np.abs(oof.mean(0) - y))), "model": gbr(cfg).fit(Xc, y - lad.predict(rating))}


def fit_drop(X, log_start, y, cfg):
    X = X.assign(log_start=log_start)
    cats = {c: sorted(X[c].dropna().unique()) for c in CATS if c in X}
    Xc = cast(X, list(X.columns), cats)
    oof = np.zeros((len(SEEDS), len(y)))
    for si, s in enumerate(SEEDS):
        for tr, te in KFold(5, shuffle=True, random_state=s).split(Xc):
            oof[si, te] = gbr(cfg).fit(Xc.iloc[tr], y[tr]).predict(Xc.iloc[te])
    return {"cols": list(X.columns), "cats": cats, "q80": conformal(np.abs(oof - y).ravel(), 0.8), "cv_mae_log": float(np.mean(np.abs(oof.mean(0) - y))),
            "model": gbr(cfg).fit(Xc, y)}


def predict_price(m, X, rating):
    p = m["ladder"].predict(np.asarray(rating, float)) + m["model"].predict(cast(X, m["cols"], m["cats"]))
    band = np.digitize(p, EDGES)
    q = np.array(m["q80"])[band]
    p = np.maximum(p, np.log(FLOOR))
    return p, np.maximum(p - q, np.log(FLOOR)), p + q, band


def predict_all(b, X, rating, which, log_start=None, obs=None):
    """Prediction table. `log_start` (real launch prices) switches on the rise/drop model; `obs` (observed Futbin
    ranges, same index) switches on the placeholder for predictions that go too far."""
    out = pd.DataFrame(index=X.index)
    for t, name in TARGETS.items():
        p, lo, hi, band = predict_price(b["price"][t][which], X, rating)
        out[f"{name}_pred"], out[f"{name}_low"], out[f"{name}_high"] = np.maximum(np.exp(p), FLOOR), np.maximum(np.exp(lo), FLOOR), np.exp(hi)
        conf = np.where(band == 2, "low", np.where(band == 1, "medium", "high"))
        out[f"{name}_confidence"] = conf
        shown = out[[f"{name}_pred", f"{name}_low", f"{name}_high"]].to_numpy().copy()
        source = np.array(["model"] * len(out), dtype=object)
        if obs is not None:
            o = obs.reindex(X.index)
            have = o[f"{name}_mid"].notna().values
            too_far = (conf == "low") | (o[f"{name}_hi"].values < np.exp(lo)) | (o[f"{name}_lo"].values > np.exp(hi))
            use = have & too_far
            shown[use] = o.loc[use, [f"{name}_mid", f"{name}_lo", f"{name}_hi"]].to_numpy()
            source[use] = "observed"
        out[f"{name}_shown"], out[f"{name}_shown_low"], out[f"{name}_shown_high"] = shown[:, 0], shown[:, 1], shown[:, 2]
        out[f"{name}_source"] = source
    lo, hi = b["rating_range"]
    out["in_coverage"] = (np.asarray(rating) >= lo) & (np.asarray(rating) <= hi)
    if log_start is not None and which == "roles":
        d = b["drop"]
        dp = d["model"].predict(cast(X.assign(log_start=log_start), d["cols"], d["cats"]))
        out["drop_pred_pct"], out["drop_low_pct"], out["drop_high_pct"] = (np.exp(dp) - 1) * 100, (np.exp(dp - d["q80"]) - 1) * 100, (np.exp(dp + d["q80"]) - 1) * 100
    else:
        out["drop_pred_pct"] = (out["settled_pred"] / out["launch_pred"] - 1) * 100
        out["drop_low_pct"], out["drop_high_pct"] = np.nan, np.nan
    return out


def cmd_select_launch(_):
    cards, _S, R = frames()
    tr, _te = split_ids(cards)
    X, rating, y = R.loc[tr], cards.loc[tr, "rating"].values, np.log(cards.loc[tr, "start"].values)
    Xc = cast(X, list(X.columns), {c: sorted(X[c].dropna().unique()) for c in CATS if c in X})
    res = []
    for cfg in GRID:
        res.append({**cfg, "cv_mae_log": round(float(np.mean(np.abs(oof_price(Xc, rating, y, cfg).mean(0) - y))), 4)})
        print(res[-1], flush=True)
    best = min(res, key=lambda r: r["cv_mae_log"])
    cur = next(r for r in res if all(r[k] == v for k, v in cfg_for("last14").items()))
    json.dump({"selected": best, "settled_setting_on_launch": cur, "n_train": len(y), "grid": res}, open(SELECT_START, "w"))
    print(f"launch, train cards only: selected {best}; the settled-price setting scores {cur['cv_mae_log']}")


def cmd_train(_):
    cards, S, R = frames()
    tr, te = split_ids(cards)
    assert not set(tr) & set(te), "train and test overlap"
    rating = cards.loc[tr, "rating"].values
    b = {"cfg": {t: cfg_for(t) for t in TARGETS}, "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "n_train": len(tr), "train_ids": sorted(tr), "rating_range": [int(rating.min()), int(rating.max())], "floor": FLOOR, "price": {}}
    for t in TARGETS:
        y = np.log(cards.loc[tr, t].values)
        b["price"][t] = {w: fit_price(X.loc[tr], rating, y, b["cfg"][t]) for w, X in (("stats", S), ("roles", R))}
        for w in ("roles", "stats"):
            m = b["price"][t][w]
            print(f"{TARGETS[t]:8s} {w:5s} cfg {b['cfg'][t]}: CV MAE(log) {m['cv_mae_log']:.3f}; nested coverage at 80% {m['nested_cover_at_80']:.0%} -> "
                  f"level {m['level']} gives {m['nested_cover']:.0%}; half-widths {[round(x, 2) for x in m['q80']]}")
    b["drop"] = fit_drop(R.loc[tr], np.log(cards.loc[tr, "start"].values), np.log(cards.loc[tr, "last14"].values / cards.loc[tr, "start"].values), {k: v for k, v in b["cfg"]["last14"].items() if k != "loss"})
    print(f"rise/drop CV MAE(log) {b['drop']['cv_mae_log']:.3f}, range half-width {b['drop']['q80']:.2f}")
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    joblib.dump(b, MODEL)
    print(f"trained on {len(tr)} train cards; wrote {MODEL}")


def evaluate(cards, P, ids):
    """Metrics for the cards in `ids`, on the model's own predictions (never the observed placeholder)."""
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
                     "placeholders": int((P.loc[ids, f"{name}_source"] == "observed").sum()),
                     "model_err_kept": round(float(np.median(e[(P.loc[ids, f"{name}_source"] == "model").values])) * 100, 1),
                     "by_confidence": {c: {"n": int((conf == c).sum()), "median_err": round(float(np.median(e[conf == c])) * 100, 1)} for c in ("high", "medium", "low") if (conf == c).any()}}
    d = np.log(cards.loc[ids, "last14"].values / cards.loc[ids, "start"].values)
    dp = np.log(1 + P.loc[ids, "drop_pred_pct"].values / 100)
    big = np.abs(d) > .2
    res["drop"] = {"n": len(ids), "mae_log": round(float(np.mean(np.abs(dp - d))), 3), "mae_log_constant": round(float(np.mean(np.abs(d - np.median(d)))), 3),
                   "auc_fell20": round(float(roc_auc_score(d < -.2, -dp)), 2), "auc_rose20": round(float(roc_auc_score(d > .2, dp)), 2),
                   "n_fell20": int((d < -.2).sum()), "n_rose20": int((d > .2).sum()),
                   "direction_acc": round(float(np.mean(np.sign(dp[big]) == np.sign(d[big]))) * 100, 1)}
    if P["drop_low_pct"].notna().all():
        res["drop"]["range_coverage"] = round(float(np.mean((d >= np.log(1 + P.loc[ids, "drop_low_pct"].values / 100)) & (d <= np.log(1 + P.loc[ids, "drop_high_pct"].values / 100)))) * 100, 1)
    return res


def cmd_test(_):
    cards, S, R = frames()
    b = joblib.load(MODEL)
    tr, te = split_ids(cards)
    assert sorted(tr) == b["train_ids"] and not set(te) & set(b["train_ids"]), "model was not trained on exactly the locked train cards"
    obs = observed()
    res = {}
    for which, X in (("roles", R), ("stats", S)):
        P = predict_all(b, X.loc[te], cards.loc[te, "rating"].values, which, np.log(cards.loc[te, "start"].values), obs)
        res[which] = evaluate(cards, P, te)
        for name in ("launch", "settled"):
            r = res[which][name]
            print(f"{which:5s} {name:8s}: median err {r['median_err']}% (95% CI {r['ci_low']}-{r['ci_high']}), within 20% {r['within20']}%, "
                  f"range covers {r['range_coverage']}%, observed placeholder on {r['placeholders']} cards, by confidence {r['by_confidence']}")
        r = res[which]["drop"]
        print(f"{which:5s} rise/drop: MAE(log) {r['mae_log']} vs constant {r['mae_log_constant']}; AUC fell>20% {r['auc_fell20']}, rose>20% {r['auc_rose20']}; "
              f"direction right {r['direction_acc']}%" + (f"; range covers {r['range_coverage']}%" if "range_coverage" in r else ""))
    with open(LOG, "a") as f:
        f.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "what": "portable v4 test (settled model fits absolute error)", "results": res}) + "\n")
    looks = sum(1 for _ in open(LOG))
    json.dump({"tested_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "cfg": b["cfg"], "n_train": b["n_train"],
               "levels": {t: {w: b["price"][t][w]["level"] for w in ("roles", "stats")} for t in TARGETS}, "results": res, "test_looks": looks}, open(TEST_OUT, "w"))
    print(f"test set looked at {looks} time(s) so far; wrote {TEST_OUT}")


def all_cards():
    cards, S, R = frames()
    b = joblib.load(MODEL)
    _tr, te = split_ids(cards)
    P = predict_all(b, R, cards["rating"].values, "roles", np.log(cards["start"].values), observed())
    P.insert(0, "split", ["test" if i in set(te) else "train" for i in P.index])
    keep = ["name", "rating", "pos", "pac", "sho", "pas", "dri", "def", "phy", "sm", "wf", "best_role", "role1_rank", "start", "last14"]
    out = cards[keep].rename(columns={"start": "launch_actual", "last14": "settled_actual", "role1_rank": "role_rank"}).join(P)
    out["drop_actual_pct"] = (out["settled_actual"] / out["launch_actual"] - 1) * 100
    return out


def cmd_export(_):
    out = all_cards()
    out.round(1).to_csv(CARDS_OUT)
    print(f"{len(out)} cards ({(out.split == 'test').sum()} test) -> {CARDS_OUT}; observed placeholders: "
          f"launch {(out.launch_source == 'observed').sum()}, settled {(out.settled_source == 'observed').sum()}")


def cmd_card(a):
    out = all_cards()
    hit = out[out["name"].str.contains(a.name or "", case=False, na=False)]
    if hit.empty:
        print("no card matches", a.name); return
    for _, r in hit.iterrows():
        note = "TEST card: the model never trained on it" if r["split"] == "test" else "train card: the model has seen its prices, so these errors are flattering"
        print(f"\n{r['name']} ({r['rating']} {r['pos']})  [{note}]")
        for name in ("launch", "settled"):
            line = f"  {name:8s} model {r[name + '_pred']:>11,.0f}  range {r[name + '_low']:,.0f} to {r[name + '_high']:,.0f} ({r[name + '_confidence']} confidence)"
            if r[name + "_source"] == "observed":
                line += f"  -> too far: showing observed Futbin range {r[name + '_shown_low']:,.0f} to {r[name + '_shown_high']:,.0f}"
            print(line + f"   actual {r[name + '_actual']:,.0f}")
        print(f"  rise/drop from launch: predicted {r['drop_pred_pct']:+.0f}% (range {r['drop_low_pct']:+.0f}% to {r['drop_high_pct']:+.0f}%)   actual {r['drop_actual_pct']:+.0f}%")


def value_table():
    """Under/overvalued table on the settled price. Every card is scored by a model that never saw it: train cards by
    5-fold CV inside the train cards (frozen settings, seeds averaged), test cards by the frozen model. A gap counts
    only when the real price is outside the card's 80% range."""
    cards, _S, R = frames()
    b = joblib.load(MODEL)
    tr, te = split_ids(cards)
    m = b["price"]["last14"]["roles"]
    Xc = cast(R.loc[tr], m["cols"], m["cats"])
    pred = pd.Series(np.nan, index=cards.index)
    pred[tr] = oof_price(Xc, cards.loc[tr, "rating"].values, np.log(cards.loc[tr, "last14"].values), b["cfg"]["last14"]).mean(0)
    pred[te] = predict_price(m, R.loc[te], cards.loc[te, "rating"].values)[0]
    pred = np.maximum(pred, np.log(FLOOR))
    band = np.digitize(pred.values, EDGES)
    q = np.array(m["q80"])[band]
    out = cards[["name", "rating", "pos", "pac", "wf", "best_role", "role1_rank"]].rename(columns={"role1_rank": "role_rank"})
    out["split"] = ["test" if i in set(te) else "train" for i in out.index]
    out["settled_actual"], out["stats_price"] = cards["last14"], np.exp(pred)
    out["range_low"], out["range_high"] = np.maximum(np.exp(pred - q), FLOOR), np.exp(pred + q)
    out["gap_pct"] = (out["settled_actual"] / out["stats_price"] - 1) * 100
    out["confidence"] = np.where(band == 2, "low", np.where(band == 1, "medium", "high"))
    at_floor = out["settled_actual"] <= FLOOR * 1.1
    out["verdict"] = np.select([out["settled_actual"] < out["range_low"], out["settled_actual"] > out["range_high"]], ["undervalued", "overvalued"], "fair")
    out.loc[at_floor & (out["verdict"] == "undervalued"), "verdict"] = "fair"  # cannot trade below the floor
    return out.sort_values("gap_pct")


def cached_value():
    """value_table(), reused from VALUE_OUT while it is newer than the model file."""
    if os.path.exists(VALUE_OUT) and os.path.getmtime(VALUE_OUT) > os.path.getmtime(MODEL):
        return pd.read_csv(VALUE_OUT, index_col=0, dtype={"fb_id": str}).rename(index=str)
    out = value_table()
    out.round(1).to_csv(VALUE_OUT)
    return out


def cmd_value(a):
    out = value_table()
    path = a.out or VALUE_OUT
    out.round(1).to_csv(path)
    cols = ["name", "rating", "pos", "pac", "wf", "role_rank", "settled_actual", "stats_price", "gap_pct", "confidence", "split"]
    for v, asc in (("undervalued", True), ("overvalued", False)):
        sel = out[out["verdict"] == v].sort_values("gap_pct", ascending=asc)
        print(f"\n{v}: {len(sel)} cards ({(sel.confidence == 'low').sum()} low confidence); top {a.top}:")
        print(sel.head(a.top)[cols].round(0).to_string())
    print(f"\n{len(out)} cards; verdicts {out['verdict'].value_counts().to_dict()}; median out-of-fold error {np.median(np.abs(out.settled_actual / out.stats_price - 1)) * 100:.1f}% -> {path}")


PS_COLS = ["n_playstyles", "n_plus"] + [f"ps_{p}" for p in (
    "acrobatic", "aerial_fortress", "anticipate", "block", "bruiser", "chip_shot", "cross_claimer", "dead_ball", "deflector",
    "enforcer", "far_reach", "far_throw", "finesse_shot", "first_touch", "footwork", "gamechanger", "incisive_pass", "intercept",
    "inventive", "jockey", "long_ball_pass", "long_throw", "low_driven_shot", "pinged_pass", "power_shot", "precision_header",
    "press_proven", "quick_step", "rapid", "relentless", "rush_out", "slide_tackle", "technical", "tiki_taka", "trickster", "whipped_pass")]
GROUPS = {
    "pace and burst": ["pace", "movement_acceleration", "movement_sprint_speed", "movement_agility", "movement_balance"],
    "weak foot and skill moves": ["weak_foot", "skill_moves", "sm_wf_55", "sm_wf_44"],
    "best-role rating and rank": ["fbr", "fbr_gap", "lrank_best", "lrank_min", "top10_roles", "top50_roles", "role_plus"],
    "shooting": ["shooting", "attacking_finishing", "attacking_volleys", "power_shot_power", "power_long_shots", "mentality_positioning",
                 "mentality_penalties"],
    "dribbling and passing": ["dribbling", "passing", "skill_dribbling", "skill_ball_control", "skill_curve", "skill_fk_accuracy", "skill_long_passing",
                              "attacking_short_passing", "attacking_crossing", "mentality_vision", "mentality_composure", "movement_reactions"],
    "defending and physical": ["defending", "physicality", "defending_awareness", "defending_standing_tackle", "defending_sliding_tackle",
                               "mentality_interceptions", "mentality_aggression", "power_strength", "power_jumping", "power_stamina",
                               "attacking_heading_accuracy"],
    "playstyles": [c for c in PS_COLS],
}
KEY_STATS = [("pace", "pace"), ("acceleration", "movement_acceleration"), ("agility", "movement_agility"), ("weak foot", "weak_foot"),
             ("skill moves", "skill_moves"), ("best-role rating", "fbr"), ("best rank at any role", "lrank_best")]


def peers(R, cards, fb_id, train_ids):
    """Train cards like this one for comparison: same rating, both goalkeepers or both outfield (widened to +-1 rating if under 8)."""
    tr = R.loc[train_ids]
    gk = tr["pos_family"].astype(str) == "GK"
    same = gk == (str(R.loc[fb_id, "pos_family"]) == "GK")
    r = cards.loc[fb_id, "rating"]
    for w in (0, 1, 2):
        p = tr[same & (cards.loc[train_ids, "rating"].sub(r).abs() <= w).values]
        if len(p) >= 8:
            return p, w
    return p, w


def drivers(b, R, cards, fb_id):
    """Change in this card's predicted settled price when one stat group is set to the median of its peers (frozen model)."""
    m = b["price"]["last14"]["roles"]
    P, w = peers(R, cards, fb_id, b["train_ids"])
    x = R.loc[[fb_id]]
    rating = [cards.loc[fb_id, "rating"]]
    base = predict_price(m, x, rating)[0][0]
    res = []
    for g, cols in GROUPS.items():
        x2 = x.copy()
        for c in cols:
            if c in x2:
                x2[c] = P[c].median()
        res.append((g, (np.exp(base - predict_price(m, x2, rating)[0][0]) - 1) * 100))
    x2 = x.copy()
    for c in sum(GROUPS.values(), []):
        if c in x2:
            x2[c] = P[c].median()
    typical = float(np.exp(predict_price(m, x2, rating)[0][0]))
    return sorted(res, key=lambda t: -abs(t[1])), P, w, typical


def cmd_report(a):
    """One card: launch, settled and rise/drop predictions, value verdict, and what moves its price."""
    out = all_cards()
    hit = out[out["name"].str.contains(a.name or "", case=False, na=False)]
    if hit.empty:
        print("no card matches", a.name); return
    if len(hit) > 5:
        print(f"{len(hit)} cards match; be more specific:", ", ".join(hit["name"].head(10))); return
    cards, _S, R = frames()
    b = joblib.load(MODEL)
    val = cached_value()
    pl = load_players().assign(player_id=lambda d: d.player_id.astype(str)).drop_duplicates("player_id").set_index("player_id")["playstyles"]
    for i, r in hit.iterrows():
        v = val.loc[str(i)]
        split = "TEST card (model never trained on it)" if r["split"] == "test" else "train card (model has seen its prices)"
        print(f"\n=== {r['name']}  {r['rating']} {r['pos']}  [{split}] ===")
        print(f"Pace {r['pac']}, shooting {r['sho']}, passing {r['pas']}, dribbling {r['dri']}, defending {r['def']}, physical {r['phy']}; "
              f"skill moves {r['sm']}, weak foot {r['wf']}; best role {r['best_role']} (rank {'-' if pd.isna(r['role_rank']) else int(r['role_rank'])})")
        ps = str(pl.get(str(cards.loc[i, "player_id"]), "") or "").strip()
        print(f"PlayStyles: {ps or 'none'}")
        print("\nPrices (PC coins)")
        for name, label in (("launch", "Launch (first 3 days)"), ("settled", "Settled (last 14 days)")):
            shown = f"{r[name + '_shown']:,.0f} ({r[name + '_shown_low']:,.0f} to {r[name + '_shown_high']:,.0f})"
            src = "observed Futbin range, model too far off" if r[name + "_source"] == "observed" else f"model, {r[name + '_confidence']} confidence"
            print(f"  {label:24s} {shown:38s} [{src}]   actual {r[name + '_actual']:,.0f}")
            if r[name + "_source"] == "observed":
                print(f"  {'':24s} model said {r[name + '_pred']:,.0f} ({r[name + '_low']:,.0f} to {r[name + '_high']:,.0f})")
        print(f"  {'Rise/drop from launch':24s} predicted {r['drop_pred_pct']:+.0f}% ({r['drop_low_pct']:+.0f}% to {r['drop_high_pct']:+.0f}%)   actual {r['drop_actual_pct']:+.0f}%")
        print("\nValue (settled price vs a model that never saw this card)")
        print(f"  stats price {v['stats_price']:,.0f} (80% range {v['range_low']:,.0f} to {v['range_high']:,.0f}), real {v['settled_actual']:,.0f}, "
              f"gap {v['gap_pct']:+.0f}% -> {str(v['verdict']).upper()}" + (" (low confidence)" if v["confidence"] == "low" else ""))
        drv, P, w, typical = drivers(b, R, cards, i)
        peer = f"{len(P)} train cards rated {r['rating']}" + (f" +-{w}" if w else "") + (" (goalkeepers)" if str(R.loc[i, 'pos_family']) == "GK" else " (outfield)")
        print(f"\nWhat moves its price (vs {peer}; typical such card about {typical:,.0f})")
        for g, d in drv:
            if abs(d) >= 1:
                print(f"  {g:28s} {d:+6.0f}%  " + ("above" if d > 0 else "below") + " what a typical peer's would give")
        print("  " + ", ".join(f"{lab} {R.loc[i, c]:.0f} (peers {P[c].median():.0f})" for lab, c in KEY_STATS if pd.notna(R.loc[i, c])))


def cmd_predict(a):
    b = joblib.load(MODEL)
    pl = load_players(a.players)
    pl = pl[pl["overall_rating"] >= a.min_rating].set_index("player_id", drop=False)
    X = build_features(pl).drop(columns=IDS)
    X.index = pl.index
    cards = fd.load_cards()
    obs = observed().join(cards["player_id"]).dropna(subset=["player_id"]).set_index("player_id")
    out = predict_all(b, X, pl["overall_rating"].values, "stats", obs=obs[~obs.index.duplicated()])
    out.insert(0, "rating", pl["overall_rating"].values)
    out.insert(0, "name", (pl["name"] if "name" in pl else pl["common_name"]).values)
    out.index.name = "player_id"
    path = a.out or "data/models/predictions.csv"
    out.round(1).to_csv(path)
    print(out.sort_values("settled_shown", ascending=False).head(10)[["name", "rating", "settled_pred", "settled_shown", "settled_shown_low", "settled_shown_high", "settled_source", "settled_confidence"]].round(0).to_string())
    print(f"{len(out)} cards -> {path} (stats-only model); observed placeholders: launch {(out.launch_source == 'observed').sum()}, "
          f"settled {(out.settled_source == 'observed').sum()}; outside trained ratings: {int((~out.in_coverage).sum())}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["select-launch", "train", "test", "card", "export", "predict", "value", "report"])
    p.add_argument("name", nargs="?")
    p.add_argument("--players", default="data/kaggle/players.csv"); p.add_argument("--out")
    p.add_argument("--min-rating", type=int, default=82); p.add_argument("--top", type=int, default=15)
    a = p.parse_args()
    {"select-launch": cmd_select_launch, "train": cmd_train, "test": cmd_test, "card": cmd_card, "export": cmd_export, "predict": cmd_predict, "value": cmd_value, "report": cmd_report}[a.cmd](a)
