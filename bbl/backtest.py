"""Walk-forward match-level backtest, comparing Elo variants.

For every test match: ratings use only deliveries before that date (updated incrementally),
batting-order / bowling-usage profiles use matches before the start of that month, the XI is
the actual XI ordered by prior average batting position, and the batting-first team is the
actual one (known after the toss). Rain-affected / no-result matches are dropped.

    python -m bbl.backtest                                   # all major leagues + full-member T20Is, 2024+
    python -m bbl.backtest --bbl-only --variants linear
    python -m bbl.backtest --variants no_elo venue_only linear cap4 --n 2000
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from bbl import elo, sim
from bbl.baseline import Baseline  # noqa: F401
from bbl.features import rated_matches
from bbl.ratings import RatingState, _add_profiles, _load_inputs

PROC = "data/processed"


def test_matches(start, bbl_only):
    m = rated_matches(pd.read_parquet(f"{PROC}/matches.parquet"))
    balls = pd.read_parquet(f"{PROC}/balls.parquet", columns=["match_id", "innings", "runs_total", "target_overs"])
    balls["match_id"] = balls["match_id"].astype(str)
    inn1 = balls[balls.innings == 1].groupby("match_id").runs_total.sum()
    reduced = set(balls[balls.target_overs.fillna(20) < 20].match_id.unique())
    m = m[(m.date >= start) & m.winner.notna() & m.method.isna() & ~m.match_id.isin(reduced)]
    m = m[(m.xi1.map(len) >= 11) & (m.xi2.map(len) >= 11) & m.bat_first.notna()]
    if bbl_only:
        m = m[m.event == "Big Bash League"]
    m = m.copy()
    m["actual_inn1"] = m.match_id.map(inn1)
    return m.sort_values(["date", "match_id"]).reset_index(drop=True)


def monthly_profiles(months, balls, names):
    out = {}
    for mo in months:
        st = RatingState(mo, np.array([]), {}, None, None, None, np.array([]), {}, None, {})
        _add_profiles(st, balls[balls.date < mo], 30)
        out[mo] = (st.bat_pos, st.bowl_usage)
        print("profiles", mo.date(), flush=True)
    return out


def run_variant(name, wt, params, tm, inputs, profiles, bl, ex, n, names):
    leg, players, venues, bat, bowl, ven, P = inputs
    outcome = leg.outcome.values.astype(np.int64)
    rv = elo.run_value_vec(wt)
    p = {**elo.DEFAULT_PARAMS, **params}
    R, V, nb, nw, sb, sw = elo.new_state(len(players), len(venues))
    ll = np.zeros(len(leg))
    dates = leg.date.values
    done = 0
    tables = {}
    rows = []
    for date, day in tm.groupby("date", sort=True):
        upto = int(np.searchsorted(dates, np.datetime64(date)))
        elo.elo_step(R, V, nb, nw, sb, sw, done, upto, bat, bowl, ven, outcome, P,
                     p["k_wkt"], p["k_run"], p["n0"], p["k_floor"], p["init_bat_run"], p["init_bat_wkt"],
                     p["init_bowl_run"], p["init_bowl_wkt"], p["k_venue_run"], p["k_venue_wkt"],
                     len(leg), rv, ll)
        done = upto
        bat_pos, usage = profiles[date.to_period("M").to_timestamp()]
        st = RatingState(date, players, {x: i for i, x in enumerate(players)}, R, nb, nw,
                         venues, {x: i for i, x in enumerate(venues)}, V, p, names, bat_pos, usage)
        yr = min(date.year, 2026)
        T = tables.setdefault(yr, bl.table(yr))
        for _, r in day.iterrows():
            order = lambda xi: sorted(list(xi), key=lambda q: bat_pos.get(q, 12))
            A, B = sim.Team(r.team1, order(r.xi1)[:11]), sim.Team(r.team2, order(r.xi2)[:11])
            out = sim.simulate_match(st, T, A, B, r.venue, n=n, bat_first=r.bat_first,
                                     seed=int(r.match_id) % 2**31, extras=ex)
            first = np.concatenate([i["score"] for i in out["inn1"]])
            a1 = r.actual_inn1
            rows.append(dict(variant=name, match_id=r.match_id, date=date.date(), event=r.event,
                             season=r.season, team1=r.team1, team2=r.team2, p_team1=out["p_a"],
                             team1_won=int(r.winner == r.team1), pred_inn1=first.mean(), actual_inn1=a1,
                             pit_inn1=(first < a1).mean() + 0.5 * (first == a1).mean()))
    print(f"done {name}", flush=True)
    return rows


def metrics(g):
    p = g.p_team1.clip(0.01, 0.99)
    y = g.team1_won
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    pit = g.pit_inn1
    return pd.Series(dict(n=len(g), logloss=ll.mean(), brier=((p - y) ** 2).mean(),
                          acc=((p > 0.5) == y).mean(),
                          inn1_bias=(g.pred_inn1 - g.actual_inn1).mean(),
                          inn1_mae=(g.pred_inn1 - g.actual_inn1).abs().mean(),
                          inn1_cover80=((pit > .1) & (pit < .9)).mean()))


def report(df, ref="no_elo"):
    pd.set_option("display.width", 160)
    print("\n=== all test matches ===")
    print(df.groupby("variant").apply(metrics).round(4).to_string())
    bbl = df[df.event == "Big Bash League"]
    if len(bbl):
        print("\n=== BBL only ===")
        print(bbl.groupby("variant").apply(metrics).round(4).to_string())
    if ref in set(df.variant):
        # paired comparison of match log loss vs the reference
        p = df.p_team1.clip(0.01, 0.99)
        df = df.assign(ll=-(df.team1_won * np.log(p) + (1 - df.team1_won) * np.log(1 - p)))
        piv = df.pivot(index="match_id", columns="variant", values="ll")
        print(f"\n=== log-loss improvement vs {ref} (positive = better), mean ± 2 s.e. ===")
        for v in piv.columns:
            if v == ref:
                continue
            d = piv[ref] - piv[v]
            print(f"  {v:<13} {d.mean():+.4f} ± {2 * d.std() / np.sqrt(len(d)):.4f}")


def summarize(df, ref="no_elo"):
    """Table per variant: overall + BBL metrics, and paired log-loss gain vs `ref`."""
    tab = df.groupby("variant").apply(metrics)
    bbl = df[df.event == "Big Bash League"].groupby("variant").apply(metrics)
    tab["bbl_n"], tab["bbl_logloss"], tab["bbl_brier"], tab["bbl_acc"] = bbl.n, bbl.logloss, bbl.brier, bbl.acc
    p = df.p_team1.clip(0.01, 0.99)
    df = df.assign(ll=-(df.team1_won * np.log(p) + (1 - df.team1_won) * np.log(1 - p)))
    piv = df.pivot(index="match_id", columns="variant", values="ll")
    if ref in piv:
        d = piv[ref].values[:, None] - piv.values
        tab["ll_gain_vs_no_elo"] = pd.Series(d.mean(0), index=piv.columns)
        tab["ll_gain_2se"] = pd.Series(2 * d.std(0) / np.sqrt(len(d)), index=piv.columns)
    return tab.reset_index().sort_values("logloss")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="2024-01-01")
    ap.add_argument("--bbl-only", action="store_true")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default=f"{PROC}/backtest.csv")
    ap.add_argument("--merge", nargs="+", help="only merge these result CSVs and report")
    a = ap.parse_args()
    if a.merge:
        df = pd.concat([pd.read_csv(f, dtype={"match_id": str}) for f in a.merge], ignore_index=True)
        report(df)
        summarize(df).to_csv(f"{PROC}/backtest_summary.csv", index=False)
        return

    tuned = json.load(open(f"{PROC}/tuned_variants.json"))
    variants = a.variants or list(tuned)
    inputs, balls = _load_inputs()
    names = dict(pd.read_parquet(f"{PROC}/players.parquet").values)
    bl = pickle.load(open(f"{PROC}/baseline.pkl", "rb"))
    ex = sim.extras_from(bl)
    tm = test_matches(pd.Timestamp(a.start), a.bbl_only)
    print(f"{len(tm)} test matches", flush=True)
    months = sorted(tm.date.dt.to_period("M").dt.to_timestamp().unique())
    profiles = monthly_profiles(months, balls, names)
    rows = []
    for v in variants:
        rows += run_variant(v, tuned[v]["weighting"], tuned[v]["params"], tm, inputs, profiles, bl, ex, a.n, names)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    report(df)


if __name__ == "__main__":
    main()
