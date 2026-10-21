"""Turn raw Futbin rows into a model-ready frame.

Target is log(PC price). Everything else is card attributes known before the price is.
"""
import re
import numpy as np
import pandas as pd

ROLE_FAMILIES = {  # coarse position groups so rare positions don't fragment
    "GK": "GK", "CB": "DEF", "LB": "DEF", "RB": "DEF", "LWB": "DEF", "RWB": "DEF",
    "CDM": "MID", "CM": "MID", "CAM": "MID", "LM": "MID", "RM": "MID",
    "LW": "ATT", "RW": "ATT", "ST": "ATT", "CF": "ATT", "LF": "ATT", "RF": "ATT",
}


def load_raw(path):
    df = pd.read_json(path, lines=True)
    # same card can appear on two pages if prices shift mid-crawl
    return df.sort_values("scraped_at").drop_duplicates("fb_id", keep="last").reset_index(drop=True)


def _parse_hbw(s):
    """'181cm | 5'11" Avg & Lean(0kg) Controlled' -> (181, 'Avg & Lean', 'Controlled')"""
    s = s or ""
    h = re.search(r"(\d+)cm", s)
    body = re.search(r'"\s*(.+?)\(\d+kg\)\s*(\w+)?', s)
    return (int(h.group(1)) if h else np.nan,
            body.group(1).strip() if body else "Unknown",
            (body.group(2) if body and body.group(2) else "Unknown"))


def _parse_pos(s):
    """'CM++ LB, CDM, LM, +1' -> ('CM', 'CM++' role flag, ['LB','CDM','LM'], 1 extra hidden)"""
    s = s or ""
    m = re.match(r"([A-Z]+)(\+\+|\+)?\s*(.*)", s)
    main, plus, rest = (m.group(1), m.group(2) or "", m.group(3)) if m else ("UNK", "", "")
    alts = [a for a in re.findall(r"[A-Z]{2,3}", rest)]
    hidden = re.search(r"\+(\d+)", rest)
    return main, len(plus), alts, int(hidden.group(1)) if hidden else 0


def build(df):
    out = pd.DataFrame(index=df.index)
    out["rating"] = df["rating"]
    out["item_score"] = df["item_score"]  # SBC cost floor lives here; strong price anchor
    for c in ["sm", "wf", "pac", "sho", "pas", "dri", "def", "phy", "pop", "igs"]:
        out[c] = df[c]
    out["left_foot"] = (df["foot"].fillna("").str.lower().str.contains("l")).astype(int)

    hbw = df["hbw"].apply(_parse_hbw)
    out["height"] = [h[0] for h in hbw]
    out["body_type"] = [h[1] for h in hbw]
    out["accel_type"] = [h[2] for h in hbw]

    pos = df["pos_raw"].apply(_parse_pos)
    out["pos"] = [p[0] for p in pos]
    out["pos_family"] = out["pos"].map(ROLE_FAMILIES).fillna("OTHER")
    out["role_plus"] = [p[1] for p in pos]  # 0 none, 1 '+', 2 '++'
    out["n_alt_pos"] = [len(p[2]) + p[3] for p in pos]

    # 'Normal' = base item. Everything else is a promo / special version.
    out["is_base"] = df["name_raw"].str.endswith("Normal").astype(int)
    out["version"] = df["name_raw"].str.split().str[-1]

    for c in ["club", "nation", "league"]:
        out[c] = df[c].astype("string").fillna("NA")
    out["female"] = np.nan  # placeholder: fut.gg item-definitions has `gender`, joined in later step

    out["y"] = np.log(df["pc_price"].astype(float))
    out["price"] = df["pc_price"]
    out["name"] = df["name_raw"]
    return out
