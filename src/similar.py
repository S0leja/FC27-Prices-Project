"""Nearest-neighbour lookup over player attributes: "which cards play like this one?"

Goalkeepers and outfielders are indexed separately so they never match each other.
Use:  python src/similar.py "Kylian Mbappe" [k]
"""
import sys
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from kaggle_players import load_players, norm_name, FACETS, DETAIL, GK


class SimilarIndex:
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.parts = {}
        for is_gk, cols in [(False, FACETS + DETAIL), (True, FACETS[:0] + GK)]:
            mask = (self.df["position"] == "GK") == is_gk
            idx = self.df.index[mask]
            X = StandardScaler().fit_transform(self.df.loc[idx, cols])
            self.parts[is_gk] = (idx, NearestNeighbors().fit(X), X)

    def query(self, row, k=10):
        is_gk = self.df.loc[row, "position"] == "GK"
        idx, nn, X = self.parts[is_gk]
        i = list(idx).index(row)
        dist, nbr = nn.kneighbors(X[[i]], n_neighbors=k + 1)
        out = self.df.loc[idx[nbr[0][1:]], ["player_id", "name", "overall_rating", "position", "club"]]
        return out.assign(distance=dist[0][1:].round(2))


if __name__ == "__main__":
    df = load_players()
    hit = df.index[df["name_key"] == norm_name(sys.argv[1])]
    if len(hit) == 0:
        sys.exit(f"no player named {sys.argv[1]!r}")
    print(SimilarIndex(df).query(hit[0], int(sys.argv[2]) if len(sys.argv) > 2 else 10).to_string(index=False))
