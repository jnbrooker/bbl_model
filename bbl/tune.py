"""Tune Elo parameters per weighting variant on 2022-23 deliveries, test on 2024+.

    python -m bbl.tune          -> data/processed/tuned_variants.json
"""
import json

import numpy as np
from scipy.optimize import minimize

from bbl import elo
from bbl.ratings import _load_inputs

TUNE_FROM, TEST_FROM = "2022-01-01", "2024-01-01"
TUNED = ["k_wkt", "k_run", "n0", "k_floor"]

# variant -> (run weighting, fixed parameter overrides)
VARIANTS = {
    "no_elo":       ("linear", dict(k_wkt=0, k_run=0, init_bat_run=0, init_bat_wkt=0,
                                    init_bowl_run=0, init_bowl_wkt=0)),
    "venue_only":   ("linear", dict(k_wkt=0, k_run=0, init_bat_run=0, init_bat_wkt=0,
                                    init_bowl_run=0, init_bowl_wkt=0)),
    "runs_only":    ("linear", dict(k_wkt=0)),
    "wickets_only": ("linear", dict(k_run=0)),
    "linear":       ("linear", {}),
    "cap4":         ("cap4", {}),
    "sqrt":         ("sqrt", {}),
    "convex":       ("convex", {}),
}


def main():
    (leg, players, venues, bat, bowl, ven, P), _ = _load_inputs()
    d = leg.date.values
    i_tune = int(np.searchsorted(d, np.datetime64(TUNE_FROM)))
    i_test = int(np.searchsorted(d, np.datetime64(TEST_FROM)))
    bbl = leg.event.values == "Big Bash League"
    results = {}
    for name, (wt, fixed) in VARIANTS.items():
        base = {**elo.DEFAULT_PARAMS, **fixed}
        if name == "no_elo":
            base.update(k_venue_run=0, k_venue_wkt=0)
        free = [k for k in TUNED if k not in fixed]

        def run(x):
            p = {**base, **dict(zip(free, x))}
            return elo.fit(leg, players, venues, bat, bowl, ven, P, p, eval_from=i_tune, weighting=wt)[-1], p

        def obj(x):
            if np.any(np.asarray(x) < 0) or (dict(zip(free, x)).get("k_floor", 0) > 1):
                return 9.0
            ll, _ = run(x)
            return -ll[i_tune:i_test].mean()

        x0 = [base[k] for k in free]
        if free:
            x = minimize(obj, x0, method="Nelder-Mead",
                         options=dict(maxfev=120, xatol=0.05, fatol=1e-6)).x
        else:
            x = x0
        ll, p = run(x)
        res = dict(weighting=wt, params={k: float(v) for k, v in p.items()},
                   tune_ll=float(-ll[i_tune:i_test].mean()),
                   test_ll=float(-ll[i_test:].mean()),
                   test_ll_bbl=float(-ll[i_test:][bbl[i_test:]].mean()))
        results[name] = res
        print(f"{name:<13} tune {res['tune_ll']:.5f}  test {res['test_ll']:.5f}  "
              f"test BBL {res['test_ll_bbl']:.5f}  " +
              " ".join(f"{k}={p[k]:.3g}" for k in TUNED), flush=True)
    json.dump(results, open("data/processed/tuned_variants.json", "w"), indent=1)


if __name__ == "__main__":
    main()
