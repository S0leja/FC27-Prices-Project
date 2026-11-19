"""Self-check for the card-entry model: the exported JSON (used by the dashboard) gives the same prices as the Python model.

Run:  PYTHONPATH=src .venv/bin/python src/check_card_entry.py

1. Pure-python walk of the JSON trees + ladder == sklearn's prediction, every variant and target, all cards.
2. The JavaScript predictor (src/card_entry.js, run with node if installed) == python, all cards.
3. Model trained on exactly the locked train cards.
"""
import json
import os
import shutil
import subprocess
import tempfile
import warnings

import joblib
import numpy as np

import card_entry as ce
import portable as pt


def main():
    warnings.filterwarnings("ignore")
    cards, X = ce.features()
    b, M = joblib.load(ce.MODEL), json.load(open(ce.JSON_OUT))
    tr, te = pt.split_ids(cards)
    assert sorted(tr) == b["train_ids"] and not set(te) & set(b["train_ids"]), "model must be trained on exactly the locked train cards"
    py = {}
    for v, cols in ce.VARIANTS.items():
        for t, name in pt.TARGETS.items():
            m, mj = b["models"][(v, t)], M["models"][f"{v}|{name}"]
            sk = pt.predict_price(m, X[cols], X["rating"].values)[0]
            rows = X[cols].to_numpy()
            js = np.array([np.interp(r, mj["ladder"]["x"], mj["ladder"]["y"]) + ce.walk(mj, list(x))
                           for r, x in zip(X["rating"].values, rows)])
            js = np.maximum(js, np.log(pt.FLOOR))
            assert np.allclose(sk, js, atol=1e-6), f"{v} {name}: JSON trees differ from the model (max {np.abs(sk - js).max()})"
            py[f"{v}|{name}"] = np.maximum(np.exp(sk), pt.FLOOR)
    print(f"python walk of the JSON matches sklearn: {len(py)} models x {len(X)} cards")

    node = shutil.which("node")
    if not node:
        print("node not installed: JavaScript check skipped"); return
    recs = []
    for i, r in X.iterrows():
        rec = {k: (None if np.isnan(r[k]) else float(r[k])) for k in ce.FACE + ["acceleration", "agility", "fbr"]}
        rec["pos"] = str(cards.loc[i, "pos"]).split()[0].rstrip("+")
        recs.append(rec)
    with tempfile.TemporaryDirectory(dir="data/_run") as d:
        cf = os.path.join(d, "cards.json"); json.dump(recs, open(cf, "w"))
        script = (f"const {{predictCard}}=require({json.dumps(os.path.abspath('src/card_entry.js'))});"
                  f"const M=require({json.dumps(os.path.abspath(ce.JSON_OUT))});const C=require({json.dumps(os.path.abspath(cf))});"
                  "const V=Object.keys(M.variants);const out={};"
                  "for(const v of V){const opt={face:[],'face+burst':['fbr'],'face+role':['acceleration','agility'],'face+burst+role':[]}[v];"
                  "for(const n of ['launch','settled'])out[v+'|'+n]=C.map(c=>{const x=Object.assign({},c);"
                  "for(const k of (v==='face'?['acceleration','agility','fbr']:opt))x[k]=null;return predictCard(M,x)[n].price;});}"
                  "console.log(JSON.stringify(out));")
        out = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    pos_ok = all(ce.FAMILY.get(r["pos"]) for r in recs)
    assert pos_ok, "every card position must be one the form offers"
    for k, v in py.items():
        js = np.array(out[k], dtype=float)
        # GK rows have no fbr, so the JS picks the variant without role; compare only rows where both used the same inputs
        same = ~((k.split("|")[0].endswith("role")) & np.isnan(X["fbr"].values))
        assert np.allclose(js[same], v[same], rtol=1e-6), f"{k}: JavaScript differs from python (max rel {np.max(np.abs(js[same] / v[same] - 1))})"
    print(f"JavaScript predictor matches python: {len(py)} models x {len(X)} cards")


if __name__ == "__main__":
    main()
