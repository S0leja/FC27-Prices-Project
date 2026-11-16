"""Self-check for futbin_features on synthetic files. No network, no real data.

Run:  PYTHONPATH=src .venv/bin/python src/check_futbin_features.py
"""
import json
import math
import os
import shutil

import numpy as np
import pandas as pd

import futbin_features as ff

assert ff.parse_fbr("96.3 ST - AF") == (96.3, "AF")
assert ff.parse_fbr("88.4 RB - AWB") == (88.4, "AWB")
assert math.isnan(ff.parse_fbr(None)[0]) and ff.parse_fbr("")[1] is None

row = {"ratings": [{"r": 86.3, "role": "CB Stopper++", "rank": 25}, {"r": 85.9, "role": "CB Defender+", "rank": 100}]}
f = ff.parse_rank_row(row)
assert f["lrank_best"] == math.log(25) and f["lrank_min"] == math.log(25)
assert f["top10_roles"] == 0 and f["top50_roles"] == 1 and f["r_best"] == 86.3
assert math.isnan(ff.parse_rank_row({"ratings": []})["lrank_best"]), "goalkeepers have no role ranks"

D = "data/_check_tmp"
shutil.rmtree(D, ignore_errors=True)
os.makedirs(D)
w = lambda p, rows: open(f"{D}/{p}", "w").writelines(json.dumps(r) + "\n" for r in rows)
w("h.jsonl", [{"player_id": "p1", "fb_id": "10"}, {"player_id": "p2", "fb_id": "11"}, {"player_id": "p3", "fb_id": "12"}])
w("raw.jsonl", [{"fb_id": "10", "fbr": "96.3 ST - AF", "pos_raw": "ST++ LW", "scraped_at": "2026-10-20"},
                {"fb_id": "11", "fbr": "80.1 CM - PL", "pos_raw": "CM CDM", "scraped_at": "2026-10-20"},
                {"fb_id": "12", "fbr": None, "pos_raw": None, "scraped_at": "2026-10-20"}])
w("d.jsonl", [{"fb_id": "10", **row}, {"fb_id": "11", "ratings": []}])  # card 12 has no details row
out = ff.role_features(["p1", "p2", "p3"], rating=pd.Series({"p1": 91, "p2": 82, "p3": 80}),
                       raw=f"{D}/raw.jsonl", details=f"{D}/d.jsonl", history=f"{D}/h.jsonl")
assert list(out.index) == ["p1", "p2", "p3"]
assert out.loc["p1", "fbr"] == 96.3 and out.loc["p1", "best_role"] == "AF" and out.loc["p1", "role_plus"] == 2
assert out.loc["p1", "fbr_gap"] == 96.3 - 91 and out.loc["p2", "role_plus"] == 0
assert np.isnan(out.loc["p2", "lrank_best"]) and np.isnan(out.loc["p3", "fbr"]) and np.isnan(out.loc["p3", "lrank_best"])
assert str(out["best_role"].dtype) == "category"
shutil.rmtree(D)
print("futbin features check: ok")
