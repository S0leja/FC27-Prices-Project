"""Compare two Kaggle snapshots (matched on player_id): rating moves, new and removed players.

Use:  python src/snapshot_diff.py old/players.csv new/players.csv
Rating changes between versions are a main price driver, so keep each download in its own folder.
"""
import sys
from kaggle_players import load_players


def diff(old, new):
    o, n = old.set_index("player_id"), new.set_index("player_id")
    both = o.index.intersection(n.index)
    ch = (n.loc[both, "overall_rating"] - o.loc[both, "overall_rating"]).rename("rating_change")
    moved = n.loc[ch[ch != 0].index, ["name", "club", "overall_rating"]].join(ch)
    return moved.sort_values("rating_change", ascending=False), n.index.difference(o.index), o.index.difference(n.index)


if __name__ == "__main__":
    moved, added, removed = diff(load_players(sys.argv[1]), load_players(sys.argv[2]))
    print(f"{len(moved)} rating changes, {len(added)} new players, {len(removed)} removed")
    print(moved.head(25).to_string())
