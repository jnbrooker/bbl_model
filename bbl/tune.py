"""Tune Elo parameters per variant on 2022-23 deliveries, test on 2024+ (never seen in tuning).

    python -m bbl.tune                       # all variants -> data/processed/tuned_variants.json
    python -m bbl.tune --variants linear phase
"""
import argparse
import json
import os

import numpy as np
from scipy.optimize import minimize

from bbl import elo
from bbl.ratings import _load_inputs

TUNE_FROM, TEST_FROM = "2022-01-01", "2024-01-01"
OUT = "data/processed/tuned_variants.json"
CORE = ["k_wkt", "k_run", "n0", "k_floor"]
ZERO_PLAYERS = dict(k_wkt=0, k_run=0, init_bat_run=0, init_bat_wkt=0, init_bowl_run=0, init_bowl_wkt=0)

# variant -> (run weighting, fixed overrides, free parameters, start from linear's tuned params?)
VARIANTS = {
    "no_elo":       ("linear", {**ZERO_PLAYERS, "k_venue_run": 0, "k_venue_wkt": 0}, [], False),
    "venue_only":   ("linear", ZERO_PLAYERS, [], False),
    "runs_only":    ("linear", dict(k_wkt=0), ["k_run", "n0", "k_floor"], False),
    "wickets_only": ("linear", dict(k_run=0), ["k_wkt", "n0", "k_floor"], False),
    "linear":       ("linear", {}, CORE, False),
    "cap4":         ("cap4", {}, CORE, False),
    "sqrt":         ("sqrt", {}, CORE, False),
    "convex":       ("convex", {}, CORE, False),
    # phase adjustments (powerplay / middle / death) on top of the tuned linear model
    "phase":        ("linear", dict(k_phase=0.5, phase_decay=0.002), ["k_phase", "phase_decay"], True),
}
# variants built on top of the adopted model: name -> (start-from variant, start values, free, baseline)
LAYERED = {
    "form":    ("phase_joint", dict(form_tau=730.0), ["form_tau"], "baseline"),
    "chase":   ("phase_joint", dict(k_inn=0.7, inn_decay=0.004), ["k_inn", "inn_decay"], "baseline"),
    "settled": ("phase_joint", {}, ["k_wkt", "k_run", "n0", "k_floor", "k_phase", "phase_decay"],
                "baseline_settled"),
    # on top of settled: chase adjustments, free decay (can become "hot today") vs slow decay (chasing skill)
    "settled_chase":      ("settled", dict(k_inn=0.7, inn_decay=0.004), ["k_inn", "inn_decay"], "baseline_settled"),
    "settled_chase_slow": ("settled", dict(k_inn=0.7, inn_decay=0.002), ["k_inn"], "baseline_settled"),
    "settled_form":       ("settled", dict(form_tau=730.0), ["form_tau"], "baseline_settled"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a = ap.parse_args()
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in a.variants:
        base = dict(elo.DEFAULT_PARAMS)
        base.update(form_tau=0.0, k_inn=0.0, inn_decay=0.0)
        if name in LAYERED:
            src, start, free, baseline = LAYERED[name]
            wt = "linear"
            base.update(results[src]["params"])
            base.update(start)
        else:
            wt, fixed, free, from_linear = VARIANTS[name]
            baseline = "baseline"
            if not name.startswith("phase"):
                base.update(k_phase=0.0, phase_decay=0.0)
            if from_linear:
                base.update(results["linear"]["params"])
            base.update(fixed)
        inputs, _ = _load_inputs(baseline)
        leg = inputs[0]
        d = leg.date.values
        i_tune = int(np.searchsorted(d, np.datetime64(TUNE_FROM)))
        i_test = int(np.searchsorted(d, np.datetime64(TEST_FROM)))
        bbl = leg.event.values == "Big Bash League"

        def run(x):
            p = {**base, **dict(zip(free, x))}
            return elo.fit(inputs, p, eval_from=i_tune, weighting=wt)[1], p

        def obj(x):
            q = dict(zip(free, x))
            if np.any(np.asarray(x) < 0) or q.get("k_floor", 0) > 1 or q.get("phase_decay", 0) > 0.5:
                return 9.0
            return -run(x)[0][i_tune:i_test].mean()

        x0 = [base[k] for k in free]
        x = minimize(obj, x0, method="Nelder-Mead",
                     options=dict(maxfev=120 if len(free) > 2 else 60, xatol=0.002, fatol=1e-6)).x if free else x0
        ll, p = run(x)
        res = dict(weighting=wt, baseline=baseline, params={k: float(v) for k, v in p.items()},
                   tune_ll=float(-ll[i_tune:i_test].mean()),
                   test_ll=float(-ll[i_test:].mean()),
                   test_ll_bbl=float(-ll[i_test:][bbl[i_test:]].mean()))
        results[name] = res
        print(f"{name:<13} tune {res['tune_ll']:.5f}  test {res['test_ll']:.5f}  test BBL {res['test_ll_bbl']:.5f}  "
              + " ".join(f"{k}={p[k]:.4g}" for k in free), flush=True)
        json.dump(results, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
