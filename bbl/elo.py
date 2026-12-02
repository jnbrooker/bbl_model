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

DEFAULT_PARAMS = dict(  # tuned on 2022-23, validated on 2024-26 against the settled-batter baseline
    k_wkt=3.880, k_run=2.593, n0=111.2, k_floor=0.287,
    init_bat_run=-78.4, init_bat_wkt=0.6,
    init_bowl_run=-22.4, init_bowl_wkt=10.1,
    k_venue_run=0.75, k_venue_wkt=0.20,
    k_phase=1.274, phase_decay=0.0048,
    form_tau=0.0, k_inn=0.0, inn_decay=0.0)   # form decay / chase adjustments tested, not adopted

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


PARAM_ORDER = ["k_wkt", "k_run", "n0", "k_floor", "init_bat_run", "init_bat_wkt", "init_bowl_run",
               "init_bowl_wkt", "k_venue_run", "k_venue_wkt", "k_phase", "phase_decay",
               "form_tau", "k_inn", "inn_decay"]


def params_array(p):
    p = {**DEFAULT_PARAMS, **p}
    return np.array([p[k] for k in PARAM_ORDER], dtype=np.float64)


def new_state(n_players, n_venues):
    """R: bat_run, bat_wkt, bowl_run, bowl_wkt (offsets from 1500);
    PH: per-phase adjustments (powerplay / middle / death) to the same four ratings;
    V: venue runs, wkt offsets; nb/nw: balls faced/bowled; seen flags for the debut prior."""
    return dict(R=np.zeros((n_players, 4)), PH=np.zeros((n_players, 3, 4)), V=np.zeros((n_venues, 2)),
                IN=np.zeros((n_players, 2, 4)), last_day=np.full(n_players, -1, dtype=np.int64),
                nb=np.zeros(n_players), nw=np.zeros(n_players),
                sb=np.zeros(n_players, dtype=np.bool_), sw=np.zeros(n_players, dtype=np.bool_))


@njit(cache=True)
def elo_step(R, PH, IN, V, nb, nw, seen_b, seen_w, last_day, start, end, bat, bowl, venue, phase,
             inn, day, outcome, P, prm, eval_from, run_value, ll):
    """Process legal deliveries [start, end) in place, updating the state arrays.

    Effective rating for a ball = main rating + that player's adjustment for the ball's phase.
    Both are updated from the same error; the phase adjustment moves k_phase times as fast and
    decays toward zero, so it only holds what is genuinely phase-specific."""
    k_wkt, k_run, n0, k_floor = prm[0], prm[1], prm[2], prm[3]
    init_br, init_bw, init_wr, init_ww = prm[4], prm[5], prm[6], prm[7]
    kv_run, kv_wkt, k_ph, ph_dec = prm[8], prm[9], prm[10], prm[11]
    tau, k_in, in_dec = prm[12], prm[13], prm[14]
    for i in range(start, end):
        t = bat[i]
        w = bowl[i]
        v = venue[i]
        f = phase[i]
        g = inn[i]
        # form: ratings fade toward average over time away from the game
        if tau > 0:
            for pl in (t, w):
                if last_day[pl] >= 0 and day[i] > last_day[pl]:
                    fac = np.exp(-(day[i] - last_day[pl]) / tau)
                    for k in range(4):
                        R[pl, k] *= fac
                last_day[pl] = day[i]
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
        lg = np.log(p0 / (1 - p0)) + A_W * (R[w, 3] + PH[w, f, 3] + IN[w, g, 3]
                                            - R[t, 1] - PH[t, f, 1] - IN[t, g, 1] + V[v, 1])
        pw = 1.0 / (1.0 + np.exp(-lg))
        prest = 1.0 - p0 - p[1]
        q = p[2:] / prest
        theta = A_R * (R[t, 0] + PH[t, f, 0] + IN[t, g, 0] - R[w, 2] - PH[w, f, 2] - IN[w, g, 2] + V[v, 0])
        qt, er = _tilt(q, theta)
        o = outcome[i]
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
            PH[w, f, 3] = (1 - ph_dec) * PH[w, f, 3] + k_ph * k_wkt * kw * e
            PH[t, f, 1] = (1 - ph_dec) * PH[t, f, 1] - k_ph * k_wkt * kt * e
            IN[w, g, 3] = (1 - in_dec) * IN[w, g, 3] + k_in * k_wkt * kw * e
            IN[t, g, 1] = (1 - in_dec) * IN[t, g, 1] - k_in * k_wkt * kt * e
            V[v, 1] += kv_wkt * e
        if o >= 2:
            eg = 0.0
            for k in range(6):
                eg += qt[k] * run_value[k]
            e = run_value[o - 2] - eg
            R[t, 0] += k_run * kt * e
            R[w, 2] -= k_run * kw * e
            PH[t, f, 0] = (1 - ph_dec) * PH[t, f, 0] + k_ph * k_run * kt * e
            PH[w, f, 2] = (1 - ph_dec) * PH[w, f, 2] - k_ph * k_run * kw * e
            IN[t, g, 0] = (1 - in_dec) * IN[t, g, 0] + k_in * k_run * kt * e
            IN[w, g, 2] = (1 - in_dec) * IN[w, g, 2] - k_in * k_run * kw * e
            V[v, 0] += kv_run * e
        nb[t] += 1
        nw[w] += 1


def step(S, start, end, inputs, p, ll=None, eval_from=None, weighting="linear"):
    """Advance state S (from new_state) over legal deliveries [start, end)."""
    leg, players, venues, bat, bowl, ven, P = inputs
    if ll is None:
        ll = np.zeros(len(leg))
    if eval_from is None:
        eval_from = len(leg)
    day = (leg.date.values.astype("datetime64[D]").astype(np.int64))
    elo_step(S["R"], S["PH"], S["IN"], S["V"], S["nb"], S["nw"], S["sb"], S["sw"], S["last_day"],
             start, end, bat, bowl, ven, leg.phase.values.astype(np.int64),
             (leg.innings.values - 1).astype(np.int64), day, leg.outcome.values.astype(np.int64), P,
             params_array(p), eval_from, run_value_vec(weighting), ll)
    return ll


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


def fit(inputs, params=None, eval_from=None, weighting="linear", end=None):
    """Run from scratch over all (or the first `end`) deliveries. Returns (state, ll)."""
    leg, players, venues = inputs[0], inputs[1], inputs[2]
    S = new_state(len(players), len(venues))
    ll = step(S, 0, len(leg) if end is None else end, inputs, params or {}, eval_from=eval_from,
              weighting=weighting)
    return S, ll
