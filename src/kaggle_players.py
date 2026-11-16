"""Load and clean the Kaggle FC27 player ratings (one row per base player, no prices).

Source: data/kaggle/players.csv (mikedpad/ea-sports-fc27-player-ratings).
"""
import re
import unicodedata
import numpy as np
import pandas as pd

PATH = "data/kaggle/players.csv"

FACETS = ["pace", "shooting", "passing", "dribbling", "defending", "physicality"]
DETAIL = [  # the 34 outfield detail attributes; goalkeeping_* is GK only
    "attacking_crossing", "attacking_finishing", "attacking_heading_accuracy",
    "attacking_short_passing", "attacking_volleys", "skill_dribbling", "skill_curve",
    "skill_fk_accuracy", "skill_long_passing", "skill_ball_control", "movement_acceleration",
    "movement_sprint_speed", "movement_agility", "movement_reactions", "movement_balance",
    "power_shot_power", "power_jumping", "power_stamina", "power_strength", "power_long_shots",
    "mentality_aggression", "mentality_interceptions", "mentality_positioning",
    "mentality_vision", "mentality_penalties", "mentality_composure", "defending_awareness",
    "defending_standing_tackle", "defending_sliding_tackle",
]
GK = ["goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
      "goalkeeping_positioning", "goalkeeping_reflexes"]

POS_FAMILY = {
    "GK": "GK", "CB": "DEF", "LB": "DEF", "RB": "DEF", "LWB": "DEF", "RWB": "DEF",
    "CDM": "MID", "CM": "MID", "CAM": "MID", "LM": "MID", "RM": "MID",
    "LW": "ATT", "RW": "ATT", "ST": "ATT", "CF": "ATT", "LF": "ATT", "RF": "ATT",
}


def norm_name(s):
    """'Kylian Mbappé' -> 'kylian mbappe' (accent-folded, lowercase, single spaces)."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def load_players(path=PATH):
    df = pd.read_csv(path, dtype={"player_id": str})
    assert df["player_id"].is_unique, "player_id must be unique"
    assert df["snapshot_date"].nunique() == 1, "mixed snapshot dates in one file"
    df = df.drop(columns=[c for c in ["height_cm", "weight_kg"] if df[c].isna().all()])

    for c in ["common_name", "alternate_positions", "playstyles"]:
        df[c] = df[c].fillna("")
    full = (df["first_name"].fillna("") + " " + df["last_name"].fillna("")).str.strip()
    df["name"] = np.where(df["common_name"] != "", df["common_name"], full)
    df["full_name"] = full
    df["name_key"] = df["name"].map(norm_name)
    df["full_name_key"] = df["full_name"].map(norm_name)

    df["alt_pos"] = df["alternate_positions"].str.split()
    df["ps_list"] = df["playstyles"].map(lambda s: [p.strip() for p in s.split(",") if p.strip()])
    return df
