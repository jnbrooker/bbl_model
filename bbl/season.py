"""BBL season projection: pick XIs from squads by Elo, simulate every fixture, then the ladder and finals.

    python -m bbl.season --n 10000          -> data/processed/season.pkl (used by bbl.report)

XIs are written to lineups/<Team>.txt (with a header noting they are auto-picked). To force a
lineup, edit the file and rerun with --use-lineups.
"""
import argparse
import itertools
import os
import pickle

import numpy as np
import pandas as pd

from bbl import sim
from bbl.baseline import Baseline  # noqa: F401
from bbl.ratings import load_baseline
from bbl.ratings import RatingState  # noqa: F401
from bbl.squads import resolve_squads

PROC = "data/processed"
HOME = {"Adelaide Strikers": "Adelaide Oval", "Brisbane Heat": "The Gabba",
        "Hobart Hurricanes": "Bellerive Oval", "Melbourne Renegades": "Docklands Stadium",
        "Melbourne Stars": "Melbourne Cricket Ground", "Perth Scorchers": "Perth Stadium",
        "Sydney Sixers": "Sydney Cricket Ground", "Sydney Thunder": "Sydney Showground"}
# runs per ball per Elo point (derived from the model's scales: tilt 0.0006 x runs variance ~2.6;
# wicket log-odds ln10/400 x p(1-p) ~0.052 x ~6 runs per wicket)
RUN_PT, WKT_PT = 0.00156, 0.0018
SLOT_BALLS = np.array([20, 18, 17, 15, 13, 11, 8, 6, 4, 2, 1], dtype=float)
MAX_OVERSEAS = 3
MIN_BATTERS = 6          # players whose usual position is top 6-7
NO_DATA_PENALTY = 4.0    # runs; uncapped squad players are weaker than the pool-wide debut prior


# ---------------------------------------------------------------- XI selection
PHASE_W = np.array([6, 9, 5]) / 20   # overs per phase: powerplay / middle / death


def player_profile(st, pid):
    R3 = st.phase_ratings(pid)                       # (3, 4) effective ratings per phase
    r = PHASE_W @ R3                                 # over-weighted average across phases
    usage = st.bowl_usage.get(pid)
    exp_overs = float(usage.sum()) if usage is not None else 0.0
    return dict(bat_val=RUN_PT * r[0] + WKT_PT * r[1],          # runs/ball vs average bowler
                bowl_val=RUN_PT * r[2] + WKT_PT * r[3],         # runs saved/ball vs average batter
                bat_pos=st.bat_pos.get(pid, 9.0),
                overs_cap=min(4.0, 1.25 * exp_overs), exp_overs=exp_overs,
                bat_run=1500 + r[0], bat_wkt=1500 + r[1], bowl_run=1500 + r[2], bowl_wkt=1500 + r[3],
                **{f"bat_elo_{ph}": 1500 + R3[k, :2].mean() for k, ph in enumerate(("pp", "mid", "death"))},
                **{f"bowl_elo_{ph}": 1500 + R3[k, 2:].mean() for k, ph in enumerate(("pp", "mid", "death"))})


def pick_xi(sq_team, st):
    """Brute-force the XI maximising batting value (by slot) + bowling value (20 overs allotted to
    the best bowlers), subject to <=3 overseas, >=1 keeper and enough bowling to cover 20 overs."""
    P = pd.DataFrame([player_profile(st, p) for p in sq_team.player_id]).assign(
        player_id=sq_team.player_id.values, overseas=sq_team.overseas.values, wk=sq_team.wk.values)
    k = len(P)
    C = np.array(list(itertools.combinations(range(k), min(11, k))))
    has_data = np.array([not str(p).startswith("new:") and st.pidx.get(p) is not None
                         and (st.nb[st.pidx[p]] + st.nw[st.pidx[p]]) > 0 for p in P.player_id])
    batter = (P.bat_pos.values <= 6.5) & has_data
    ok = ((P.overseas.values[C].sum(1) <= MAX_OVERSEAS) & (P.wk.values[C].sum(1) >= 1)
          & (batter[C].sum(1) >= min(MIN_BATTERS, batter.sum())))
    C = C[ok]
    # batting: order each XI by usual position, weight by balls a slot typically faces
    pos = P.bat_pos.values[C]
    order = np.argsort(pos, 1, kind="stable")
    bat = np.take_along_axis(P.bat_val.values[C], order, 1) @ SLOT_BALLS[:C.shape[1]]
    # bowling: best bowlers take overs first, up to their usual workload
    bv = P.bowl_val.values[C]
    cap = P.overs_cap.values[C]
    o2 = np.argsort(-bv, 1)
    bv, cap = np.take_along_axis(bv, o2, 1), np.take_along_axis(cap, o2, 1)
    before = np.cumsum(cap, 1) - cap
    alloc = np.clip(20 - before, 0, cap)
    bowl = (alloc * bv).sum(1) * 6
    short = np.clip(20 - cap.sum(1), 0, None)
    total = bat + bowl - 5.0 * short - NO_DATA_PENALTY * (~has_data[C]).sum(1)  # missing over ~5 runs
    best = C[np.argmax(total)]
    xi = P.iloc[best].sort_values("bat_pos", kind="stable")
    return list(xi.player_id), P


def write_lineup(team, xi, st, path="lineups"):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, f"{team}.txt"), "w") as f:
        f.write(f"# {team} - auto-picked from squad by Elo (bbl.season). Edit and rerun with --use-lineups.\n")
        for p in xi:
            f.write((st.names.get(p) or p.replace("new:", "")) + "\n")


# ---------------------------------------------------------------- per-match aggregation
def team_card(out, team_is_a, names_map, xi):
    """Average scorecard for one team across all sims of a match."""
    k = len(xi)
    acc = {key: np.zeros(k) for key in ["runs", "balls", "4s", "6s", "out", "batted", "fifty",
                                         "ovs", "conc", "wkts", "three"]}
    N = 0
    for a_first, i1, i2 in zip(out["a_first"], out["inn1"], out["inn2"]):
        bat_i, bowl_i = (i1, i2) if a_first[0] == team_is_a else (i2, i1)
        acc["runs"] += bat_i["bat_runs"].sum(0)
        acc["balls"] += bat_i["bat_balls"].sum(0)
        acc["4s"] += bat_i["bat_4s"].sum(0)
        acc["6s"] += bat_i["bat_6s"].sum(0)
        acc["out"] += bat_i["bat_out"].sum(0)
        acc["batted"] += bat_i["batted"].sum(0)
        acc["fifty"] += (bat_i["bat_runs"] >= 50).sum(0)
        acc["ovs"] += bowl_i["bowl_balls"].sum(0) / 6
        acc["conc"] += bowl_i["bowl_runs"].sum(0)
        acc["wkts"] += bowl_i["bowl_wk"].sum(0)
        acc["three"] += (bowl_i["bowl_wk"] >= 3).sum(0)
        N += len(a_first)
    rows = []
    for j, p in enumerate(xi):
        a = {key: v[j] / N for key, v in acc.items()}
        rows.append(dict(pos=j + 1, player=names_map(p), player_id=p,
                         exp_runs=a["runs"], exp_balls=a["balls"],
                         sr=100 * a["runs"] / a["balls"] if a["balls"] > 0 else np.nan,
                         exp_4s=a["4s"], exp_6s=a["6s"], p_bat=a["batted"], p_out=a["out"],
                         p_50plus=a["fifty"], exp_overs=a["ovs"], exp_conceded=a["conc"],
                         econ=a["conc"] / a["ovs"] if a["ovs"] > 0.05 else np.nan,
                         exp_wkts=a["wkts"], p_3wkts=a["three"]))
    return pd.DataFrame(rows)


def match_arrays(out):
    """Per-sim: score/balls for A and B, and A win flag (for ladder + NRR)."""
    sa, sb, ba, bb = [], [], [], []
    for f, i1, i2 in zip(out["a_first"], out["inn1"], out["inn2"]):
        # NRR convention: a side bowled out is deemed to have faced the full 20 overs
        b1 = np.where(i1["wkts"] >= 10, 120, i1["balls"])
        b2 = np.where(i2["wkts"] >= 10, 120, i2["balls"])
        sa.append(np.where(f, i1["score"], i2["score"])); sb.append(np.where(f, i2["score"], i1["score"]))
        ba.append(np.where(f, b1, b2)); bb.append(np.where(f, b2, b1))
    c = np.concatenate
    return dict(sa=c(sa), sb=c(sb), ba=c(ba), bb=c(bb), a_win=out["a_win"])


# ---------------------------------------------------------------- season
def simulate_ladder(fixtures, arrays, teams, n_seasons, rng):
    ti = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    pts = np.zeros((n_seasons, T)); rf = np.zeros((n_seasons, T)); bf = np.zeros((n_seasons, T))
    ra = np.zeros((n_seasons, T)); ba = np.zeros((n_seasons, T))
    for (_, fx), arr in zip(fixtures.iterrows(), arrays):
        idx = rng.integers(0, len(arr["a_win"]), n_seasons)
        h, a = ti[fx.home], ti[fx.away]
        w = arr["a_win"][idx]
        pts[:, h] += 2 * w; pts[:, a] += 2 * ~w
        sa, sb, b_a, b_b = arr["sa"][idx], arr["sb"][idx], arr["ba"][idx], arr["bb"][idx]
        rf[:, h] += sa; bf[:, h] += b_a; ra[:, h] += sb; ba[:, h] += b_b
        rf[:, a] += sb; bf[:, a] += b_b; ra[:, a] += sa; ba[:, a] += b_a
    nrr = 6 * rf / bf - 6 * ra / ba
    key = pts + 1e-3 * np.clip(nrr, -9, 9)
    rank = np.argsort(np.argsort(-key, 1), 1)  # 0 = top
    return pts, nrr, rank


def simulate_finals(rank, P_home, teams, rng):
    """Top-4 finals: Qualifier 1v2, Knockout 3v4, Challenger (QF loser v KO winner), Final.
    Higher-placed side hosts. P_home[i, j] = P(i beats j at i's home)."""
    n = rank.shape[0]
    order = np.argsort(rank, 1)            # team index by ladder position
    s1, s2, s3, s4 = order[:, 0], order[:, 1], order[:, 2], order[:, 3]
    u = rng.random((n, 4))
    q_w = np.where(u[:, 0] < P_home[s1, s2], s1, s2); q_l = np.where(q_w == s1, s2, s1)
    k_w = np.where(u[:, 1] < P_home[s3, s4], s3, s4)
    c_w = np.where(u[:, 2] < P_home[q_l, k_w], q_l, k_w)
    champ = np.where(u[:, 3] < P_home[q_w, c_w], q_w, c_w)
    finalist = np.stack([q_w, c_w], 1)
    T = len(teams)
    return (np.bincount(champ, minlength=T) / n,
            np.array([(finalist == t).any(1).mean() for t in range(T)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seasons", type=int, default=50000)
    ap.add_argument("--use-lineups", action="store_true")
    ap.add_argument("--fixtures", default="inputs/fixtures_bbl16.csv")
    ap.add_argument("--seed", type=int, default=16)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    st = pickle.load(open(f"{PROC}/state.pkl", "rb"))
    bl = load_baseline()
    T, ex = bl.table(2026), sim.extras_from(bl)
    fixtures = pd.read_csv(a.fixtures)
    sq = resolve_squads(st)
    nm = lambda p: st.names.get(p) or p.replace("new:", "")

    teams = sorted(sq.team.unique())
    xis, profiles = {}, []
    for t in teams:
        sqt = sq[sq.team == t].reset_index(drop=True)
        if a.use_lineups:
            from bbl.predict import read_lineup
            xis[t] = read_lineup(st, t).xi
        else:
            xis[t], P = pick_xi(sqt, st)
            write_lineup(t, xis[t], st)
        P = pd.DataFrame([player_profile(st, p) for p in sqt.player_id])
        profiles.append(pd.concat([sqt, P], axis=1).assign(in_xi=sqt.player_id.isin(xis[t])))
        print(t, "XI:", ", ".join(nm(p) for p in xis[t]), flush=True)
    squad_df = pd.concat(profiles, ignore_index=True)

    match_rows, cards, arrays = [], [], []
    for _, fx in fixtures.iterrows():
        A, B = sim.Team(fx.home, xis[fx.home]), sim.Team(fx.away, xis[fx.away])
        out = sim.simulate_match(st, T, A, B, fx.venue, n=a.n, seed=a.seed * 1000 + int(fx.match_no), extras=ex)
        arr = match_arrays(out)
        arrays.append(arr)
        ca, cb = team_card(out, True, nm, A.xi), team_card(out, False, nm, B.xi)
        for team, opp, c in ((fx.home, fx.away, ca), (fx.away, fx.home, cb)):
            cards.append(c.assign(match_no=fx.match_no, date=fx.date, team=team, opponent=opp, venue=fx.venue))
        top = lambda c, col: c.loc[c[col].idxmax(), "player"]
        match_rows.append(dict(
            match_no=fx.match_no, date=fx.date, home=fx.home, away=fx.away, venue=fx.venue, city=fx.city,
            p_home=arr["a_win"].mean(), p_away=1 - arr["a_win"].mean(),
            home_score=arr["sa"].mean(), away_score=arr["sb"].mean(),
            home_score_p10=np.percentile(arr["sa"], 10), home_score_p90=np.percentile(arr["sa"], 90),
            away_score_p10=np.percentile(arr["sb"], 10), away_score_p90=np.percentile(arr["sb"], 90),
            first_inns=np.concatenate([i["score"] for i in out["inn1"]]).mean(),
            home_top_bat=top(ca, "exp_runs"), away_top_bat=top(cb, "exp_runs"),
            home_top_bowl=top(ca, "exp_wkts"), away_top_bowl=top(cb, "exp_wkts")))
        print(f"{fx.match_no:>2} {fx.home} v {fx.away}: {arr['a_win'].mean():.2f}", flush=True)
    matches = pd.DataFrame(match_rows)
    cards = pd.concat(cards, ignore_index=True)

    # ladder + finals
    pts, nrr, rank = simulate_ladder(fixtures, arrays, teams, a.seasons, rng)
    P_home = np.full((len(teams), len(teams)), 0.5)
    for i, j in itertools.permutations(range(len(teams)), 2):
        ti, tj = teams[i], teams[j]
        o = sim.simulate_match(st, T, sim.Team(ti, xis[ti]), sim.Team(tj, xis[tj]), HOME[ti],
                               n=4000, seed=i * 10 + j, extras=ex)
        P_home[i, j] = o["p_a"]
    champ, final = simulate_finals(rank, P_home, teams, rng)
    ladder = pd.DataFrame(dict(team=teams, exp_wins=pts.mean(0) / 2, exp_points=pts.mean(0),
                               exp_nrr=nrr.mean(0), avg_position=rank.mean(0) + 1,
                               p_minor_premiership=(rank == 0).mean(0), p_top4=(rank < 4).mean(0),
                               p_wooden_spoon=(rank == len(teams) - 1).mean(0),
                               p_make_final=final, p_champion=champ))
    for pos in range(len(teams)):
        ladder[f"p_pos{pos + 1}"] = (rank == pos).mean(0)
    ladder = ladder.sort_values("exp_points", ascending=False).reset_index(drop=True)
    # season player totals
    season_players = (cards.groupby(["team", "player_id", "player"])
                      .agg(matches=("match_no", "nunique"), runs=("exp_runs", "sum"), balls=("exp_balls", "sum"),
                           fours=("exp_4s", "sum"), sixes=("exp_6s", "sum"), fifties=("p_50plus", "sum"),
                           dismissals=("p_out", "sum"), overs=("exp_overs", "sum"),
                           conceded=("exp_conceded", "sum"), wickets=("exp_wkts", "sum"),
                           three_fors=("p_3wkts", "sum")).reset_index())
    season_players["avg"] = season_players.runs / season_players.dismissals.where(season_players.dismissals > 0.05)
    season_players["sr"] = 100 * season_players.runs / season_players.balls.where(season_players.balls > 0)
    season_players["econ"] = season_players.conceded / season_players.overs.where(season_players.overs > 0.1)
    season_players["bowl_avg"] = season_players.conceded / season_players.wickets.where(season_players.wickets > 0.05)
    pickle.dump(dict(matches=matches, cards=cards, ladder=ladder, season_players=season_players,
                     squads=squad_df, xis={t: [nm(p) for p in x] for t, x in xis.items()},
                     P_home=pd.DataFrame(P_home, index=teams, columns=teams), n=a.n, seasons=a.seasons,
                     ratings_cutoff=st.cutoff),
                open(f"{PROC}/season.pkl", "wb"))
    print(ladder[["team", "exp_wins", "p_top4", "p_champion"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
