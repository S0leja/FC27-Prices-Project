"""Futbin role features for the median-price model.

Two gitignored files feed this, both joined to Kaggle players through the fb_id stored with each price
history row:
- data/raw_futbin.jsonl     list snapshot: `fbr` ("96.3 ST - AF": Futbin's best-role rating and the role code)
                            and `pos_raw` (role level on the main position)
- data/futbin_details.jsonl one player page per card: role ratings with their rank among all players
                            at that role ("CB Stopper++, rank #25")

None of these comes from price, so they are safe to use as attributes. Price premiums appear only for
cards ranked in the top ~25 at their best role (about 5x the median price for their rating in the top 10,
about 2x for 11-25, none below that), which a log-rank feature lets the trees find.
"""
import json
import os
import re

import numpy as np
import pandas as pd

HISTORY, RAW, DETAILS = "data/price_history.jsonl", "data/raw_futbin.jsonl", "data/futbin_details.jsonl"
CAT = ["best_role"]


def _fb_ids(player_ids, history=HISTORY):
    fb = {str(json.loads(l)["player_id"]): str(json.loads(l)["fb_id"]) for l in open(history)}
    return [fb.get(str(p)) for p in player_ids]


def parse_fbr(s):
    """'96.3 ST - AF' -> (96.3, 'AF'); (nan, None) if absent."""
    m = re.match(r"\s*([\d.]+)\s+\w+\s*-\s*(\w+)", s if isinstance(s, str) else "")
    return (float(m.group(1)), m.group(2)) if m else (np.nan, None)


def parse_rank_row(row):
    """Rank features from one futbin_details row (ratings sorted best first). Goalkeepers have no roles."""
    rt = row.get("ratings") or []
    if not rt:
        return {"r_best": np.nan, "lrank_best": np.nan, "lrank_min": np.nan, "top10_roles": np.nan, "top50_roles": np.nan}
    ranks = [x["rank"] for x in rt]
    return {"r_best": rt[0]["r"], "lrank_best": np.log(rt[0]["rank"]), "lrank_min": np.log(min(ranks)),
            "top10_roles": sum(r <= 10 for r in ranks), "top50_roles": sum(r <= 50 for r in ranks)}


def role_features(player_ids, rating=None, raw=RAW, details=DETAILS, history=HISTORY):
    """Role rating / rank features per player_id. `rating` (Series by player_id) adds fbr_gap = fbr - rating."""
    fb = _fb_ids(player_ids, history)
    snap = pd.read_json(raw, lines=True, dtype={"fb_id": str}).sort_values("scraped_at")
    snap = snap.drop_duplicates("fb_id", keep="last").set_index("fb_id")
    det = {}
    for line in open(details):
        r = json.loads(line)
        det[str(r["fb_id"])] = r
    rows = []
    for f in fb:
        s = snap.loc[f] if f in snap.index else None
        fbr, role = parse_fbr(s["fbr"]) if s is not None else (np.nan, None)
        pos = s["pos_raw"] if s is not None and isinstance(s["pos_raw"], str) else ""
        o = {"fbr": fbr, "best_role": role, "role_plus": pos.split()[0].count("+") if pos else 0}
        o.update(parse_rank_row(det.get(f, {})))
        rows.append(o)
    out = pd.DataFrame(rows, index=player_ids)
    out["best_role"] = out["best_role"].astype("category")
    if rating is not None:
        out["fbr_gap"] = out["fbr"] - rating.loc[out.index].values
    return out
