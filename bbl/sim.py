"""Vectorised ball-by-ball Monte Carlo T20 match simulator driven by the Elo ratings.

Each legal delivery draws one of: bowler wicket / run out / 0,1,2,3,4,6 off the bat, from
  baseline(innings, over, wickets down, required-rate bucket, year)
  + wicket log-odds shift  A_W * (bowler bowl_wkt - batter bat_wkt + venue_wkt)
  + runs exponential tilt  A_R * (batter bat_run - bowler bowl_run + venue_run)
which is exactly the model the ratings were fitted under. Wides/no-balls/byes are added at
average rates. Bowlers are picked each over from the XI using their historical usage
pattern by over number (max 4 overs, no consecutive overs).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bbl import elo
from bbl.features import RRR_EDGES, settle_bucket

RUNS = elo.RUNS


@dataclass
class Team:
    name: str
    xi: list          # 11 player ids in batting order


def _team_arrays(st, team):
    R = np.array([st.phase_ratings(p) for p in team.xi])             # (k, 3 phases, 4)
    usage = np.array([st.bowl_usage.get(p, np.full(20, 0.01)) for p in team.xi])  # (k, 20)
    usage = np.maximum(usage, 1e-3)
    return R, usage


def _sim_innings(rng, n, T, inn, bat_R, bowl_R, usage, venue_R, extras, target=None):
    score = np.zeros(n)
    wk = np.zeros(n, dtype=np.int64)
    striker = np.zeros(n, dtype=np.int64)
    non = np.ones(n, dtype=np.int64)
    nxt = np.full(n, 2, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    legal = np.zeros(n, dtype=np.int64)
    nbat, nbowl = len(bat_R), len(bowl_R)
    overs_by = np.zeros((n, nbowl), dtype=np.int64)
    prev = np.full(n, -1)
    bat_runs = np.zeros((n, nbat))
    bat_balls = np.zeros((n, nbat))
    bat_4s = np.zeros((n, nbat))
    bat_6s = np.zeros((n, nbat))
    bat_out = np.zeros((n, nbat))
    bowl_balls = np.zeros((n, nbowl))
    bowl_wk = np.zeros((n, nbowl))
    bowl_conc = np.zeros((n, nbowl))
    ar = np.arange(n)
    extra_rate, extra_runs, bye_p, bye_runs = extras
    for over in range(20):
        # --- choose bowler
        w = usage[:, over][None, :] * (overs_by < 4) * (np.arange(nbowl)[None, :] != prev[:, None])
        bad = w.sum(1) <= 0
        if bad.any():  # fallback: anyone under 4 overs
            w[bad] = (overs_by[bad] < 4) + 1e-9
        cw = np.cumsum(w, 1)
        bw = (rng.random(n)[:, None] * cw[:, -1:] > cw).sum(1)
        bw = np.minimum(bw, nbowl - 1)
        overs_by[ar, bw] += np.where(done, 0, 1)
        prev = bw
        for _ in range(6):
            act = ~done
            if not act.any():
                break
            # extras (wides / no-balls) bowled before the legal ball
            ex = rng.poisson(extra_rate, n) * extra_runs
            ex += (rng.random(n) < bye_p) * bye_runs
            ex = np.where(act, ex, 0)
            score += ex
            bowl_conc[ar, bw] += ex
            if target is not None:
                done |= score >= target
                act = ~done
            # baseline probabilities for this state
            if inn == 1:
                ch = np.zeros(n, dtype=np.int64)
            else:
                rrr = (target - score) / np.maximum(120 - legal, 1)
                ch = np.clip(np.searchsorted(RRR_EDGES, rrr, side="right") - 1, 0, 6) + 1
            sb = settle_bucket(bat_balls[ar, striker])                # how long the striker has been in
            p = T[inn - 1, over, np.minimum(wk, 9), ch, sb]           # (n, 8)
            ph = 0 if over < 6 else (1 if over < 15 else 2)
            b_R = bat_R[striker, ph]
            w_R = bowl_R[bw, ph]
            lg = np.log(p[:, 0] / (1 - p[:, 0])) + elo.A_W * (w_R[:, 3] - b_R[:, 1] + venue_R[1])
            pw = 1 / (1 + np.exp(-lg))
            pro = p[:, 1]
            q = p[:, 2:] / (1 - p[:, 0] - p[:, 1])[:, None]
            theta = elo.A_R * (b_R[:, 0] - w_R[:, 2] + venue_R[0])
            q = q * np.exp(theta[:, None] * RUNS[None, :])
            q /= q.sum(1, keepdims=True)
            u = rng.random(n)
            is_w = u < pw
            is_ro = (~is_w) & (u < pw + pro)
            cq = np.cumsum(q, 1)
            u2 = rng.random(n)
            k = np.minimum((u2[:, None] > cq).sum(1), 5)
            r = np.where(is_w | is_ro, 0.0, RUNS[k])
            r = np.where(act, r, 0)
            out = (is_w | is_ro) & act
            # bookkeeping
            score += r
            legal += act
            bat_runs[ar, striker] += r
            bat_balls[ar, striker] += act
            bat_4s[ar, striker] += act & ~out & (k == 4)
            bat_6s[ar, striker] += act & ~out & (k == 5)
            bowl_balls[ar, bw] += act
            bowl_conc[ar, bw] += r
            bowl_wk[ar, bw] += is_w & act
            # run outs: 50/50 which batter goes
            ro_non = is_ro & act & (rng.random(n) < 0.5)
            bat_out[ar, np.where(ro_non, non, striker)] += out
            wk += out
            new = np.minimum(nxt, nbat - 1)
            nxt += out
            striker = np.where(out & ~ro_non, new, striker)
            non = np.where(ro_non, new, non)
            swap = (r % 2 == 1) & act
            striker, non = np.where(swap, non, striker), np.where(swap, striker, non)
            done |= wk >= min(10, nbat - 1)
            if target is not None:
                done |= score >= target
        striker, non = non, striker
    # who batted: openers always; others once they came in (index < next batter)
    batted = np.arange(nbat)[None, :] < np.minimum(nxt, nbat)[:, None]
    return dict(score=score, wkts=wk, balls=legal, bat_runs=bat_runs, bat_balls=bat_balls,
                bat_4s=bat_4s, bat_6s=bat_6s, bat_out=bat_out, batted=batted,
                bowl_wk=bowl_wk, bowl_runs=bowl_conc, bowl_balls=bowl_balls, overs=overs_by)


def simulate_match(st, T, team_a, team_b, venue, n=10000, bat_first=None, seed=None, extras=None):
    """Simulate n matches. bat_first: team name, or None for a 50/50 split.
    Returns a dict of summary stats and raw per-sim arrays."""
    rng = np.random.default_rng(seed)
    if extras is None:
        extras = EXTRAS
    Ra, Ua = _team_arrays(st, team_a)
    Rb, Ub = _team_arrays(st, team_b)
    vR = st.venue_rating(venue)
    res = []
    if bat_first is None:
        splits = [(team_a, n // 2), (team_b, n - n // 2)]
    else:
        splits = [(team_a if bat_first == team_a.name else team_b, n)]
    a_win = []
    out = {"a_first": [], "inn1": [], "inn2": []}
    for first, m in splits:
        a_bats = first is team_a
        (R1, U1), (R2, U2) = ((Ra, Ua), (Rb, Ub)) if a_bats else ((Rb, Ub), (Ra, Ua))
        i1 = _sim_innings(rng, m, T, 1, R1, R2, U2, vR, extras)
        i2 = _sim_innings(rng, m, T, 2, R2, R1, U1, vR, extras, target=i1["score"] + 1)
        s1, s2 = i1["score"], i2["score"]
        tie = s1 == s2
        first_wins = (s1 > s2) | (tie & (rng.random(m) < 0.5))   # tie -> super over coin flip
        a_win.append(first_wins if a_bats else ~first_wins)
        out["a_first"].append(np.full(m, a_bats))
        out["inn1"].append(i1)
        out["inn2"].append(i2)
    a_win = np.concatenate(a_win)
    out["a_win"] = a_win
    out["p_a"] = a_win.mean()
    out["team_a"], out["team_b"] = team_a, team_b
    return out


def player_summary(st, sim):
    """Mean runs / wickets per player across sims."""
    rows = []
    for team_is_a, team in ((True, sim["team_a"]), (False, sim["team_b"])):
        k = len(team.xi)
        runs = np.zeros(k); balls = np.zeros(k); wk = np.zeros(k); conc = np.zeros(k); ov = np.zeros(k)
        N = 0
        for a_first, i1, i2 in zip(sim["a_first"], sim["inn1"], sim["inn2"]):
            bat_inn, bowl_inn = (i1, i2) if a_first[0] == team_is_a else (i2, i1)
            runs += bat_inn["bat_runs"].sum(0); balls += bat_inn["bat_balls"].sum(0)
            wk += bowl_inn["bowl_wk"].sum(0); conc += bowl_inn["bowl_runs"].sum(0)
            ov += bowl_inn["overs"].sum(0)
            N += len(a_first)
        for j, p in enumerate(team.xi):
            rows.append(dict(team=team.name, pos=j + 1, player=st.names.get(p, p),
                             runs=runs[j] / N, balls=balls[j] / N,
                             sr=100 * runs[j] / max(balls[j], 1), overs=ov[j] / N,
                             wkts=wk[j] / N, econ=conc[j] / max(ov[j], 1e-9)))
    return pd.DataFrame(rows)


def score_summary(sim):
    s_a = np.concatenate([np.where(f, i1["score"], i2["score"]) for f, i1, i2 in
                          zip(sim["a_first"], sim["inn1"], sim["inn2"])])
    s_b = np.concatenate([np.where(f, i2["score"], i1["score"]) for f, i1, i2 in
                          zip(sim["a_first"], sim["inn1"], sim["inn2"])])
    first = np.concatenate([i1["score"] for i1 in sim["inn1"]])
    return dict(first_innings_mean=first.mean(),
                first_innings_p10_p90=np.percentile(first, [10, 90]),
                a_score_mean=s_a.mean(), b_score_mean=s_b.mean())


EXTRAS = (0.075, 1.15, 0.025, 1.6)  # overwritten by baseline rates via extras_from()


def extras_from(baseline):
    """(wides+noballs per legal ball, runs per such delivery, P(bye/legbye) per legal ball, runs)."""
    return (baseline.wide_rate + baseline.nb_rate,
            (baseline.wide_rate * baseline.wide_runs + baseline.nb_rate * baseline.nb_runs)
            / (baseline.wide_rate + baseline.nb_rate),
            baseline.bye_runs / 1.6, 1.6)
