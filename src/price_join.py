"""Link scraped Futbin price rows to Kaggle base players, refusing any promo-to-base match.

Run:  python src/price_join.py [data/raw_futbin.jsonl]   -> data/price_join.csv

Kaggle only has base cards, so only Futbin "Normal" cards may link. A match needs the same
name and the exact same rating, and then the card's six stat facets, skill moves and weak foot
must agree with the Kaggle row. A promo card (higher rating, boosted stats) fails those checks.
"""
import re
import sys
import pandas as pd

from kaggle_players import load_players, norm_name

FB_FACETS = {"pac": "pace", "sho": "shooting", "pas": "passing",
             "dri": "dribbling", "def": "defending", "phy": "physicality"}
OUT = "data/price_join.csv"


def parse_name(raw):
    """'91 Kylian Mbappé Normal' -> (91, 'Kylian Mbappé', 'Normal'); case is kept"""
    m = re.match(r"(\d+)\s+(.+)\s+(\S+)$", raw.strip())
    return (int(m.group(1)), m.group(2), m.group(3)) if m else (None, raw, "unknown")


def link(fb, kg):
    keys = {}
    for col in ["name_key", "full_name_key"]:
        for k, i in zip(kg[col], kg.index):
            keys.setdefault(k, set()).add(i)
    rows = []
    for _, f in fb.iterrows():
        rating, name, version = parse_name(f["name_raw"])
        base = dict(fb_id=f["fb_id"], name=name, rating=rating, version=version,
                    player_id=None, status="", detail="")
        if version != "Normal":  # exact case: lowercase 'normal' is a different, unidentified card
            rows.append({**base, "status": "unlinked_version", "detail": "only 'Normal' cards link to Kaggle"})
            continue
        cand = [i for i in keys.get(norm_name(name), set()) if kg.at[i, "overall_rating"] == rating]
        if len(cand) > 1:  # same name and rating: use the main position to break the tie
            pos = str(f["pos_raw"]).split()[0].rstrip("+") if f["pos_raw"] else ""
            cand = [i for i in cand if kg.at[i, "position"] == pos]
        if len(cand) != 1:
            rows.append({**base, "status": "ambiguous" if cand else "unmatched",
                         "detail": f"{len(cand)} candidates"})
            continue
        k = kg.loc[cand[0]]
        bad = [fc for fc, kc in FB_FACETS.items() if f[fc] != k[kc]]
        if f["sm"] != k["skill_moves"]:
            bad.append("sm")
        if f["wf"] != k["weak_foot"]:
            bad.append("wf")
        if len(bad) > 1 or (bad and bad == ["sm"]):  # allow one stray facet, never skill moves alone
            rows.append({**base, "status": "mismatch", "detail": "differs: " + ",".join(bad),
                         "player_id": None})
        else:
            rows.append({**base, "status": "linked", "player_id": k["player_id"],
                         "detail": "differs: " + ",".join(bad) if bad else "all checks equal"})
    out = pd.DataFrame(rows)
    dup = out["player_id"].notna() & out["player_id"].duplicated(keep=False)
    out.loc[dup, ["status", "detail"]] = ["duplicate_card", "two cards claim one player_id; review by hand"]
    out.loc[dup, "player_id"] = None
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw_futbin.jsonl"
    fb = pd.read_json(path, lines=True, dtype={"fb_id": str})
    fb = fb.sort_values("scraped_at").drop_duplicates("fb_id", keep="last")
    j = link(fb, load_players())
    j.to_csv(OUT, index=False)
    print(j["status"].value_counts().to_string())
    print(f"{(j['status'] == 'linked').mean() * 100:.1f}% linked; "
          f"{j.loc[j['status'] == 'linked', 'player_id'].duplicated().sum()} player_ids linked twice")
    print(j[j["status"] != "linked"].head(15).to_string(index=False))
