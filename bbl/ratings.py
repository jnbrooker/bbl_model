"""Rating state as of a date: Elo ratings + player profiles (batting position, bowling usage).

    python -m bbl.ratings            # build current ratings -> data/processed/ratings.csv
"""
import os
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bbl import elo
from bbl.baseline import Baseline  # noqa: F401  (needed for unpickling)
from bbl.features import load_balls

PROC = "data/processed"
_CACHE = {}


def _load_inputs():
    """Elo inputs (legal balls + baseline probabilities) and full deliveries, cached on disk."""
    if "inputs" in _CACHE:
        return _CACHE["inputs"]
    path = f"{PROC}/elo_input.pkl"
    balls = load_balls()
    if os.path.exists(path):
        inp = pickle.load(open(path, "rb"))
    else:
        bl = pickle.load(open(f"{PROC}/baseline.pkl", "rb"))
        leg, players, venues, bat, bowl, ven, P = elo.prepare(balls, bl)
        inp = (leg[["match_id", "date", "event", "innings", "batter", "bowler", "outcome", "venue_n"]],
               players, venues, bat, bowl, ven, P)
        pickle.dump(inp, open(path, "wb"))
    _CACHE["inputs"] = (inp, balls)
    return _CACHE["inputs"]


@dataclass
class RatingState:
    cutoff: pd.Timestamp
    players: np.ndarray            # player ids
    pidx: dict
    R: np.ndarray                  # (n_players, 4) Elo offsets: bat_run, bat_wkt, bowl_run, bowl_wkt
    nb: np.ndarray                 # balls faced
    nw: np.ndarray                 # balls bowled
    venues: np.ndarray
    vidx: dict
    V: np.ndarray                  # (n_venues, 2) venue offsets: runs, wkt
    params: dict
    names: dict = field(default_factory=dict)
    bat_pos: dict = field(default_factory=dict)       # player -> mean recent batting position
    bowl_usage: dict = field(default_factory=dict)    # player -> (20,) expected overs at each over idx per match
    last_xi: dict = field(default_factory=dict)       # BBL team -> (date, [ids in batting order])

    def player_ratings(self, pid):
        """(bat_run, bat_wkt, bowl_run, bowl_wkt) offsets; unseen players get the new-player prior."""
        i = self.pidx.get(pid)
        p = self.params
        r = np.array([p["init_bat_run"], p["init_bat_wkt"], p["init_bowl_run"], p["init_bowl_wkt"]])
        if i is not None:
            if self.nb[i] > 0:
                r[:2] = self.R[i, :2]
            if self.nw[i] > 0:
                r[2:] = self.R[i, 2:]
        return r

    def venue_rating(self, venue):
        i = self.vidx.get(elo.norm_venue(venue))
        return np.zeros(2) if i is None else self.V[i]

    def table(self, min_balls=120):
        rows = []
        for i, p in enumerate(self.players):
            rows.append(dict(player_id=p, name=self.names.get(p, p),
                             bat_run=1500 + self.R[i, 0], bat_wkt=1500 + self.R[i, 1],
                             bowl_run=1500 + self.R[i, 2], bowl_wkt=1500 + self.R[i, 3],
                             balls_faced=int(self.nb[i]), balls_bowled=int(self.nw[i])))
        df = pd.DataFrame(rows)
        # composite indices (expected impact vs an average opponent in an average situation)
        df["bat_elo"] = 1500 + 0.5 * (df.bat_run - 1500) + 0.5 * (df.bat_wkt - 1500)
        df["bowl_elo"] = 1500 + 0.5 * (df.bowl_run - 1500) + 0.5 * (df.bowl_wkt - 1500)
        df.loc[df.balls_faced < min_balls, ["bat_run", "bat_wkt", "bat_elo"]] = np.nan
        df.loc[df.balls_bowled < min_balls, ["bowl_run", "bowl_wkt", "bowl_elo"]] = np.nan
        return df


def build_state(cutoff=None, params=None, profile_matches=30, weighting="linear"):
    """Ratings using only deliveries strictly before `cutoff` (default: all data)."""
    (leg, players, venues, bat, bowl, ven, P), balls = _load_inputs()
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else leg.date.max() + pd.Timedelta(days=1)
    n = int(np.searchsorted(leg.date.values, np.datetime64(cutoff)))
    p = {**elo.DEFAULT_PARAMS, **(params or {})}
    R, V, nb, nw, _ = elo.run_elo(
        bat[:n], bowl[:n], ven[:n], leg.outcome.values[:n].astype(np.int64), P[:n],
        len(players), len(venues), p["k_wkt"], p["k_run"], p["n0"], p["k_floor"],
        p["init_bat_run"], p["init_bat_wkt"], p["init_bowl_run"], p["init_bowl_wkt"],
        p["k_venue_run"], p["k_venue_wkt"], n, elo.run_value_vec(weighting))
    st = RatingState(cutoff, players, {x: i for i, x in enumerate(players)}, R, nb, nw,
                     venues, {x: i for i, x in enumerate(venues)}, V, p)
    st.names = dict(pd.read_parquet(f"{PROC}/players.parquet").values)
    _add_profiles(st, balls[balls.date < cutoff], profile_matches)
    return st


def _add_profiles(st, balls, k):
    # batting position: mean over each player's last k innings
    bo = pd.read_parquet(f"{PROC}/batting_order.parquet")
    m = pd.read_parquet(f"{PROC}/matches.parquet")
    m = m[m.date < st.cutoff]
    bo = bo[bo.match_id.isin(m.match_id)].merge(m[["match_id", "date"]], on="match_id")
    bo = bo.sort_values("date").groupby("player_id").tail(k)
    st.bat_pos = bo.groupby("player_id").bat_pos.mean().to_dict()

    # bowling usage: overs bowled at each over index per match played, over last k matches played
    xi = m[["match_id", "date", "xi1", "xi2"]].copy()
    xi["xi"] = [list(a) + list(b) for a, b in zip(xi.xi1, xi.xi2)]
    apps = xi[["match_id", "date", "xi"]].explode("xi").dropna().rename(columns={"xi": "player_id"})
    apps = apps.sort_values("date").groupby("player_id").tail(k)
    ov = balls[["match_id", "bowler", "over"]].drop_duplicates()
    ov = ov.merge(apps, left_on=["match_id", "bowler"], right_on=["match_id", "player_id"])
    n_apps = apps.groupby("player_id").size()
    cnt = ov.groupby(["bowler", "over"]).size().unstack(fill_value=0).reindex(columns=range(20), fill_value=0)
    for pid, row in cnt.iterrows():
        c = row.values.astype(float)
        nm = n_apps.get(pid, 1)
        # smooth each over toward the player's phase average
        ph = np.repeat([c[:6].mean(), c[6:15].mean(), c[15:].mean()], [6, 9, 5])
        st.bowl_usage[pid] = (c + 2 * ph) / (nm + 2)

    # most recent BBL XI per team, in batting order
    bbl = m[m.event == "Big Bash League"].sort_values("date")
    for _, r in bbl.iterrows():
        for team, xi_ in ((r.team1, r.xi1), (r.team2, r.xi2)):
            order = sorted(list(xi_), key=lambda p: st.bat_pos.get(p, 12))
            st.last_xi[team] = (r.date, order)


def find_player(st, query):
    """Fuzzy name lookup -> list of (player_id, name, balls_faced, balls_bowled)."""
    q = query.lower().replace(".", "")
    out = []
    for pid, nm in st.names.items():
        if q in nm.lower().replace(".", ""):
            i = st.pidx.get(pid)
            out.append((pid, nm, int(st.nb[i]) if i is not None else 0, int(st.nw[i]) if i is not None else 0))
    return sorted(out, key=lambda x: -(x[2] + x[3]))


if __name__ == "__main__":
    import bbl.ratings as _mod  # build via the importable module so the pickle is loadable
    st = _mod.build_state()
    df = st.table()
    df.to_csv(f"{PROC}/ratings.csv", index=False)
    pickle.dump(st, open(f"{PROC}/state.pkl", "wb"))
    print("ratings as of", st.cutoff.date())
    print("\nTop batters (>=1000 balls):")
    print(df[df.balls_faced >= 1000].nlargest(15, "bat_elo")[
        ["name", "bat_elo", "bat_run", "bat_wkt", "balls_faced"]].round(0).to_string(index=False))
    print("\nTop bowlers (>=1000 balls):")
    print(df[df.balls_bowled >= 1000].nlargest(15, "bowl_elo")[
        ["name", "bowl_elo", "bowl_run", "bowl_wkt", "balls_bowled"]].round(0).to_string(index=False))
