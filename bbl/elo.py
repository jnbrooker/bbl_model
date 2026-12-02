"""Ball-by-ball Elo for batters and bowlers.

Every player carries four ratings (all start near 1500):
  bat_run  - how much a batter scores per ball (beyond the situation's norm)
  bat_wkt  - how hard a batter is to dismiss
  bowl_run - how well a bowler restricts runs
  bowl_wkt - how often a bowler takes wickets

Each legal delivery is two Elo "games" between batter and bowler, played against the
context baseline (innings, over, wickets down, chase rate, year):

  Wicket game (logistic, like chess Elo):
     P(out) = sigmoid(logit(p0) + A_W * (bowl_wkt - bat_wkt))
     update  bowl_wkt += K * (out - P(out));  bat_wkt -= K * (out - P(out))

  Runs game (exponential tilt of the baseline runs distribution 0/1/2/3/4/6):
     P(k runs | not out) ∝ q_k * exp(theta * k),  theta = A_R * (bat_run - bowl_run)
     update  bat_run += K * (runs - E[runs]);  bowl_run -= K * (runs - E[runs])

Both updates are the gradient of the log-likelihood, so the "weight" of each ball result is
how surprising it was given who was batting/bowling and the match situation: a six when 1.3
runs were expected moves the batter up 4.7K, a dot moves them down 1.3K, a wicket when the
dismissal chance was 5% moves the bowler up 0.95K. Run outs are not credited to the bowler.
"""
import numpy as np
from numba import njit

A_W = np.log(10) / 400   # wicket log-odds per Elo point
A_R = 0.0006             # runs tilt per Elo point (100 pts ~ +/-6% strike rate)
RUNS = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0])
RUNS_NB = RUNS

DEFAULT_PARAMS = dict(k_wkt=4.67, k_run=4.44, n0=173.0, k_floor=0.18,
                      init_bat_run=-78.4, init_bat_wkt=0.6,
                      init_bowl_run=-22.4, init_bowl_wkt=10.1,
                      k_venue_run=0.75, k_venue_wkt=0.20)

VENUE_ALIASES = {
    "Etihad Stadium": "Docklands Stadium", "Marvel Stadium": "Docklands Stadium",
    "Docklands Stadium": "Docklands Stadium",
    "Sydney Showground Stadium": "Sydney Showground", "ENGIE Stadium": "Sydney Showground",
    "Spotless Stadium": "Sydney Showground", "GIANTS Stadium": "Sydney Showground",
    "Metricon Stadium": "Carrara", "Heritage Bank Stadium": "Carrara", "Carrara Oval": "Carrara",
    "People First Stadium": "Carrara",
    "ANZ Stadium": "Stadium Australia", "Accor Stadium": "Stadium Australia",
    "Brisbane Cricket Ground": "The Gabba", "The Gabba": "The Gabba",
    "Perth Stadium": "Perth Stadium", "Optus Stadium": "Perth Stadium",
    "W.A.C.A. Ground": "WACA", "WACA": "WACA", "Western Australia Cricket Association Ground": "WACA",
    "Blundstone Arena": "Bellerive Oval", "Bellerive Oval": "Bellerive Oval", "Ninja Stadium": "Bellerive Oval",
    "Aurora Stadium": "University of Tasmania Stadium",
    "Kardinia Park": "GMHBA Stadium", "Simonds Stadium": "GMHBA Stadium",
}


def norm_venue(v):
    if v is None:
        return "unknown"
    base = v.split(",")[0].strip()
    return VENUE_ALIASES.get(base, base)


@njit(cache=True)
def _tilt(q, theta):
    w = np.empty(6)
    s = 0.0
    for k in range(6):
        w[k] = q[k] * np.exp(theta * RUNS_NB[k])
        s += w[k]
    m = 0.0
    for k in range(6):
        w[k] /= s
        m += w[k] * RUNS_NB[k]
    return w, m


def new_state(n_players, n_venues):
    """R: bat_run, bat_wkt, bowl_run, bowl_wkt (offsets from 1500); V: venue runs, wkt offsets;
    nb/nw: balls faced/bowled; seen flags for applying the debut prior."""
    return (np.zeros((n_players, 4)), np.zeros((n_venues, 2)), np.zeros(n_players),
            np.zeros(n_players), np.zeros(n_players, dtype=np.bool_), np.zeros(n_players, dtype=np.bool_))


@njit(cache=True)
def elo_step(R, V, nb, nw, seen_b, seen_w, start, end, bat, bowl, venue, outcome, P,
             k_wkt, k_run, n0, k_floor, init_br, init_bw, init_wr, init_ww, kv_run, kv_wkt,
             eval_from, run_value, ll):
    """Process legal deliveries [start, end) in place, updating the state arrays."""
    for i in range(start, end):
        t = bat[i]
        w = bowl[i]
        v = venue[i]
        if not seen_b[t]:
            seen_b[t] = True
            R[t, 0] = init_br
            R[t, 1] = init_bw
        if not seen_w[w]:
            seen_w[w] = True
            R[w, 2] = init_wr
            R[w, 3] = init_ww
        kt = k_floor + (1 - k_floor) * n0 / (n0 + nb[t])
        kw = k_floor + (1 - k_floor) * n0 / (n0 + nw[w])
        p = P[i]
        p0 = p[0]
        lg = np.log(p0 / (1 - p0)) + A_W * (R[w, 3] - R[t, 1] + V[v, 1])
        pw = 1.0 / (1.0 + np.exp(-lg))
        prest = 1.0 - p0 - p[1]
        q = p[2:] / prest
        theta = A_R * (R[t, 0] - R[w, 2] + V[v, 0])
        qt, er = _tilt(q, theta)
        o = outcome[i]
        # probability of the observed class under the full model
        if i >= eval_from:
            if o == 0:
                ll[i] = np.log(pw)
            elif o == 1:
                ll[i] = np.log(p[1])
            else:
                ll[i] = np.log(max(1.0 - pw - p[1], 1e-9) * qt[o - 2])
        y = 1.0 if o == 0 else 0.0
        if o != 1:
            e = y - pw
            R[w, 3] += k_wkt * kw * e
            R[t, 1] -= k_wkt * kt * e
            V[v, 1] += kv_wkt * e
        if o >= 2:
            eg = 0.0
            for k in range(6):
                eg += qt[k] * run_value[k]
            e = run_value[o - 2] - eg
            R[t, 0] += k_run * kt * e
            R[w, 2] -= k_run * kw * e
            V[v, 0] += kv_run * e
        nb[t] += 1
        nw[w] += 1


def run_elo(bat, bowl, venue, outcome, P, n_players, n_venues, k_wkt, k_run, n0, k_floor,
            init_br, init_bw, init_wr, init_ww, kv_run, kv_wkt, eval_from, run_value):
    """Process all given legal deliveries from scratch. Returns ratings, venue ratings, ball
    counts and the log-probability of each observed outcome before the update (for scoring)."""
    R, V, nb, nw, sb, sw = new_state(n_players, n_venues)
    ll = np.zeros(len(bat))
    elo_step(R, V, nb, nw, sb, sw, 0, len(bat), bat, bowl, venue, outcome, P,
             k_wkt, k_run, n0, k_floor, init_br, init_bw, init_wr, init_ww, kv_run, kv_wkt,
             eval_from, run_value, ll)
    return R, V, nb, nw, ll


def prepare(balls, baseline):
    leg = balls[balls["legal"]].reset_index(drop=True)
    players = np.unique(np.concatenate([leg.batter.values, leg.bowler.values]))
    pidx = {p: i for i, p in enumerate(players)}
    bat = leg.batter.map(pidx).values.astype(np.int64)
    bowl = leg.bowler.map(pidx).values.astype(np.int64)
    leg["venue_n"] = leg["venue"].map(norm_venue)
    venues = np.unique(leg.venue_n.values)
    vidx = {v: i for i, v in enumerate(venues)}
    ven = leg.venue_n.map(vidx).values.astype(np.int64)
    P = baseline.predict(leg)
    return leg, players, venues, bat, bowl, ven, P


# How a ball's runs count in the runs-game update. "linear" is the likelihood gradient (the
# default); the others are hand-weighted alternatives kept for backtesting.
RUN_WEIGHTINGS = {
    "linear": [0, 1, 2, 3, 4, 6],
    "cap4":   [0, 1, 2, 3, 4, 4],          # a six counts like a four
    "sqrt":   [0, 1, 1.414, 1.732, 2, 2.449],  # concave: rewards rotating strike, damps boundaries
    "convex": [0, 0.5, 1.4, 2.6, 4, 7.3],  # runs^1.5 / 2: boundary-heavy
}


def run_value_vec(name):
    return np.asarray(RUN_WEIGHTINGS[name], dtype=np.float64)


def fit(leg, players, venues, bat, bowl, ven, P, params=None, eval_from=None, weighting="linear"):
    p = {**DEFAULT_PARAMS, **(params or {})}
    if eval_from is None:
        eval_from = len(leg)
    return run_elo(bat, bowl, ven, leg.outcome.values.astype(np.int64), P, len(players), len(venues),
                   p["k_wkt"], p["k_run"], p["n0"], p["k_floor"],
                   p["init_bat_run"], p["init_bat_wkt"], p["init_bowl_run"], p["init_bowl_wkt"],
                   p["k_venue_run"], p["k_venue_wkt"], eval_from, run_value_vec(weighting))
