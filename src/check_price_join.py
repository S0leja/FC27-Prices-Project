"""Self-check for price_join: promo-like rows must never link to a base player.

Run:  python src/check_price_join.py     (uses data/raw_futbin.jsonl, no network)
"""
import pandas as pd
from price_join import link
from kaggle_players import load_players

kg = load_players()
fb = pd.read_json("data/raw_futbin.jsonl", lines=True, dtype={"fb_id": str}).drop_duplicates("fb_id")
base = fb[fb["name_raw"].str.endswith("Normal")].head(50)
assert (link(base, kg)["status"] == "linked").all(), "real base cards should link"


def never_links(label, rows):
    got = link(rows, kg)["status"]
    assert (got != "linked").all(), f"{label}: {got.value_counts().to_dict()}"
    print("ok", label)


up = base.copy()
up["name_raw"] = up["name_raw"].map(lambda s: f"{int(s.split()[0]) + 3} {s.split(' ', 1)[1]}")
never_links("higher-rated version", up)
boost = base.copy()
for c in ["pac", "sho", "pas", "dri", "def", "phy"]:
    boost[c] += 2
never_links("boosted facets", boost)
never_links("promo version name", base.assign(name_raw=base["name_raw"].str.replace("Normal", "Team of the Year")))
never_links("lowercase variant", base.assign(name_raw=base["name_raw"].str.replace("Normal", "normal")))
never_links("wrong skill moves", base.assign(sm=base["sm"] % 5 + 1))
twin = pd.concat([base.head(1), base.head(1).assign(fb_id="x-dup")])
assert set(link(twin, kg)["status"]) == {"duplicate_card"}
print("ok duplicate card")
