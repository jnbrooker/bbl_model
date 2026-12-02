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


BASELINE = "baseline_settled"   # which fitted baseline the Elo runs against (baseline / baseline_settled)


def _load_inputs(baseline=None):
    """Elo inputs (legal balls + baseline probabilities) and full deliveries, cached on disk."""
    baseline = baseline or BASELINE
    if baseline in _CACHE:
        return _CACHE[baseline]
    path = f"{PROC}/elo_input{baseline[len('baseline'):]}.pkl"
    balls = _CACHE.get("balls")
    if balls is None:
        balls = _CACHE["balls"] = load_balls()
    if os.path.exists(path):
        inp = pickle.load(open(path, "rb"))
    else:
        bl = pickle.load(open(f"{PROC}/{baseline}.pkl", "rb"))
        leg, players, venues, bat, bowl, ven, P = elo.prepare(balls, bl)
        inp = (leg[["match_id", "date", "event", "innings", "batter", "bowler", "outcome", "venue_n", "phase"]],
               players, venues, bat, bowl, ven, P)
        pickle.dump(inp, open(path, "wb"))
    _CACHE[baseline] = (inp, balls)
    return _CACHE[baseline]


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
    PH: np.ndarray = None          # (n_players, 3, 4) phase adjustments: powerplay / middle / death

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

    def phase_ratings(self, pid):
        """(3 phases, 4) effective ratings = main rating + phase adjustment."""
        r = np.tile(self.player_ratings(pid), (3, 1))
        i = self.pidx.get(pid)
        if self.PH is not None and i is not None:
            r = r + self.PH[i]
        return r

    def venue_rating(self, venue):
        i = self.vidx.get(elo.norm_venue(venue))
        return np.zeros(2) if i is None else self.V[i]

    def table(self, min_balls=120):
        """Effective ratings (main + over-weighted phase adjustments) plus per-phase composites."""
        w = np.array([6, 9, 5]) / 20
        PH = self.PH if self.PH is not None else np.zeros((len(self.players), 3, 4))
        E = self.R + np.einsum("p,ipk->ik", w, PH)
        df = pd.DataFrame(dict(player_id=self.players, name=[self.names.get(p, p) for p in self.players],
                               bat_run=1500 + E[:, 0], bat_wkt=1500 + E[:, 1],
                               bowl_run=1500 + E[:, 2], bowl_wkt=1500 + E[:, 3],
                               balls_faced=self.nb.astype(int), balls_bowled=self.nw.astype(int)))
        # composite indices (expected impact vs an average opponent in an average situation)
        df["bat_elo"] = (df.bat_run + df.bat_wkt) / 2
        df["bowl_elo"] = (df.bowl_run + df.bowl_wkt) / 2
        for k, ph in enumerate(("pp", "mid", "death")):
            F = self.R + PH[:, k]
            df[f"bat_elo_{ph}"] = 1500 + F[:, :2].mean(1)
            df[f"bowl_elo_{ph}"] = 1500 + F[:, 2:].mean(1)
        bat_cols = ["bat_run", "bat_wkt", "bat_elo", "bat_elo_pp", "bat_elo_mid", "bat_elo_death"]
        df.loc[df.balls_faced < min_balls, bat_cols] = np.nan
        df.loc[df.balls_bowled < min_balls, [c.replace("bat", "bowl") for c in bat_cols]] = np.nan
        return df


def load_baseline():
    return pickle.load(open(f"{PROC}/{BASELINE}.pkl", "rb"))


def build_state(cutoff=None, params=None, profile_matches=30, weighting="linear"):
    """Ratings using only deliveries strictly before `cutoff` (default: all data)."""
    (leg, players, venues, bat, bowl, ven, P), balls = _load_inputs()
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else leg.date.max() + pd.Timedelta(days=1)
    n = int(np.searchsorted(leg.date.values, np.datetime64(cutoff)))
    p = {**elo.DEFAULT_PARAMS, **(params or {})}
    S, _ = elo.fit((leg, players, venues, bat, bowl, ven, P), p, weighting=weighting, end=n)
    st = RatingState(cutoff, players, {x: i for i, x in enumerate(players)}, S["R"], S["nb"], S["nw"],
                     venues, {x: i for i, x in enumerate(venues)}, S["V"], p, PH=S["PH"])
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
