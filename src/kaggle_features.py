"""Model-ready features from the cleaned Kaggle players (see kaggle_players.load_players).

No price is used anywhere here, so nothing in this file can leak the target.
"""
import numpy as np
import pandas as pd

from kaggle_players import FACETS, DETAIL, GK, POS_FAMILY

# ASSUMPTION: hand-picked weights for "how good is this player in their position". Not fitted to
# prices; check them against real prices once we have a price source.
FIT = {
    "ATT": {"attacking_finishing": 3, "movement_sprint_speed": 2, "movement_acceleration": 2,
            "mentality_positioning": 2, "mentality_composure": 1, "skill_dribbling": 1,
            "skill_ball_control": 1},
    "MID": {"attacking_short_passing": 3, "mentality_vision": 2, "skill_ball_control": 2,
            "skill_long_passing": 1, "skill_dribbling": 1, "power_stamina": 1,
            "defending_awareness": 1},
    "DEF": {"defending_standing_tackle": 3, "defending_awareness": 3, "mentality_interceptions": 2,
            "power_strength": 1, "movement_sprint_speed": 1, "attacking_heading_accuracy": 1},
    "GK": {"goalkeeping_diving": 2, "goalkeeping_handling": 2, "goalkeeping_reflexes": 3,
           "goalkeeping_positioning": 2, "goalkeeping_kicking": 1},
}
CAT = ["pos", "pos_family", "league", "club", "nationality"]


def _fit(df, family):
    w = pd.Series(FIT[family])
    return (df[w.index] * w).sum(axis=1) / w.sum()


def build_features(df):
    out = pd.DataFrame(index=df["player_id"].values)
    out["rating"] = df["overall_rating"].values
    snap = pd.to_datetime(df["snapshot_date"])
    out["age"] = ((snap - pd.to_datetime(df["birthdate"])).dt.days / 365.25).round(1).values
    out["skill_moves"] = df["skill_moves"].values
    out["weak_foot"] = df["weak_foot"].values
    out["left_foot"] = (df["preferred_foot"] == "Left").astype(int).values
    out["female"] = (df["gender"] == "Women's Football").astype(int).values
    # 5/5 and 4+/4+ cards carry a known premium in the market
    out["sm_wf_55"] = ((out["skill_moves"] == 5) & (out["weak_foot"] == 5)).astype(int)
    out["sm_wf_44"] = ((out["skill_moves"] >= 4) & (out["weak_foot"] >= 4)).astype(int)

    for c in FACETS + DETAIL + GK:
        out[c] = df[c].values
    out["rating_gap"] = out["rating"] - out[FACETS].mean(axis=1)  # >0: rated above their stat line

    out["pos"] = df["position"].values
    out["pos_family"] = df["position"].map(POS_FAMILY).fillna("OTHER").values
    out["n_alt_pos"] = df["alt_pos"].str.len().values
    out["n_playstyles"] = df["ps_list"].str.len().values
    out["n_plus"] = df["ps_list"].map(lambda l: sum(p.endswith("+") for p in l)).values
    for ps in sorted({p.rstrip("+") for l in df["ps_list"] for p in l}):
        out["ps_" + ps.lower().replace(" ", "_")] = df["ps_list"].map(
            lambda l, ps=ps: int(any(p.rstrip("+") == ps for p in l))).values

    fam = out["pos_family"]
    for f in FIT:
        out["fit_" + f.lower()] = _fit(df.set_index(out.index), f)
    out["fit_main"] = np.select([fam == f for f in FIT], [out["fit_" + f.lower()] for f in FIT],
                                default=np.nan)
    out["pos_rank"] = out.groupby("pos")["rating"].rank(pct=True)

    # squad depth: describes the club/league, not price
    for key, name in [("club", "club"), ("league", "league")]:
        g = df.groupby(key)["overall_rating"]
        out[f"{name}_n"] = df[key].map(g.size()).values
        out[f"{name}_top"] = df[key].map(g.max()).values
        out[f"{name}_top11"] = df[key].map(g.apply(lambda s: s.nlargest(11).mean())).values
    for c in ["league", "club", "nationality"]:
        out[c] = df[c].values
    return out


def prep(X):
    """Cast the string columns to category for HistGradientBoosting."""
    X = X.copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    return X
