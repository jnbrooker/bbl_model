"""Simulate a BBL fixture from lineup files.

Lineups live in lineups/<Team Name>.txt: one player per line, in batting order (11 lines).
Names are Cricsheet names (e.g. "MR Marsh"); partial names work if unambiguous ("Marsh, Mitchell"
won't, "MR Marsh" or "Mitchell Marsh" style abbreviations should be checked with --find).

    python -m bbl.predict --init-lineups                       # write last BBL XI for every team
    python -m bbl.predict --find Konstas                        # look up a player's id/name
    python -m bbl.predict "Perth Scorchers" "Sydney Sixers" --venue "Perth Stadium" --n 20000
    python -m bbl.predict "Perth Scorchers" "Sydney Sixers" --venue "Perth Stadium" --bat-first "Sydney Sixers"
"""
import argparse
import os
import pickle

import pandas as pd

from bbl import sim
from bbl.baseline import Baseline  # noqa: F401
from bbl.ratings import load_baseline
from bbl.ratings import RatingState, find_player  # noqa: F401

PROC = "data/processed"
LINEUPS = "lineups"


def load_state():
    return pickle.load(open(f"{PROC}/state.pkl", "rb"))


def resolve(st, name):
    by_name = {}
    for pid, nm in st.names.items():
        by_name.setdefault(nm, []).append(pid)
    if name in by_name:
        # if several share the exact name, take the one with the most recent activity / balls
        return max(by_name[name], key=lambda p: (st.nb[st.pidx[p]] + st.nw[st.pidx[p]]) if p in st.pidx else -1)
    hits = find_player(st, name)
    if len(hits) == 0:
        raise SystemExit(f"Unknown player '{name}'. Try --find.")
    if len(hits) > 1 and hits[0][2] + hits[0][3] < 10 * (hits[1][2] + hits[1][3]):
        opts = ", ".join(f"{h[1]} ({h[2]}b/{h[3]}bw)" for h in hits[:6])
        raise SystemExit(f"Ambiguous player '{name}': {opts}")
    return hits[0][0]


def read_lineup(st, team):
    path = os.path.join(LINEUPS, f"{team}.txt")
    names = [l.split("#")[0].strip() for l in open(path)]
    names = [n for n in names if n]
    return sim.Team(team, [resolve(st, n) for n in names])


def init_lineups(st):
    os.makedirs(LINEUPS, exist_ok=True)
    for team, (date, xi) in sorted(st.last_xi.items()):
        with open(os.path.join(LINEUPS, f"{team}.txt"), "w") as f:
            f.write(f"# {team} - last BBL XI ({date.date()}). Edit freely: one player per line, batting order.\n")
            for p in xi:
                f.write(st.names.get(p, p) + "\n")
        print("wrote", team)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("team_a", nargs="?")
    ap.add_argument("team_b", nargs="?")
    ap.add_argument("--venue", default=None)
    ap.add_argument("--bat-first", default=None)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--year", type=int, default=2026, help="scoring-era baseline year")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--init-lineups", action="store_true")
    ap.add_argument("--find", default=None)
    a = ap.parse_args()
    st = load_state()
    if a.init_lineups:
        return init_lineups(st)
    if a.find:
        for pid, nm, nb, nw in find_player(st, a.find)[:15]:
            i = st.pidx.get(pid)
            r = st.player_ratings(pid) + 1500
            print(f"{nm:<28} faced {nb:>5}  bowled {nw:>5}   bat_run {r[0]:.0f} bat_wkt {r[1]:.0f}  "
                  f"bowl_run {r[2]:.0f} bowl_wkt {r[3]:.0f}")
        return
    bl = load_baseline()
    A, B = read_lineup(st, a.team_a), read_lineup(st, a.team_b)
    out = sim.simulate_match(st, bl.table(a.year), A, B, a.venue, n=a.n, bat_first=a.bat_first,
                             seed=a.seed, extras=sim.extras_from(bl))
    s = sim.score_summary(out)
    pa = out["p_a"]
    print(f"\n{A.name} {pa:.1%}  v  {B.name} {1 - pa:.1%}   (fair odds {1 / pa:.2f} / {1 / (1 - pa):.2f}, n={a.n})")
    print(f"venue: {a.venue}   avg first-innings {s['first_innings_mean']:.0f} "
          f"(10-90%: {s['first_innings_p10_p90'][0]:.0f}-{s['first_innings_p10_p90'][1]:.0f})")
    print(f"mean score  {A.name} {s['a_score_mean']:.0f}   {B.name} {s['b_score_mean']:.0f}\n")
    ps = sim.player_summary(st, out)
    pd.set_option("display.width", 140)
    print(ps.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
