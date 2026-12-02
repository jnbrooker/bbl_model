"""Context baseline: P(outcome | innings, over, wickets, chase state, year) for an average
batter vs an average bowler. Fit as a multinomial logit on aggregated counts."""
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

N_CLASSES = 8
CTX = ["innings", "over", "wkts", "chase", "year"]
YEAR_MIN, YEAR_MAX = 2010, 2026


def _design(df):
    X = pd.DataFrame({
        "inn_over": df["innings"].astype(str) + "_" + df["over"].astype(str),
        "wkts": df["wkts"].astype(str),
        "phase_wkts": df["phase"].astype(str) + "_" + df["wkts"].clip(upper=7).astype(str),
        "chase_phase": df["chase"].astype(str) + "_" + df["phase"].astype(str),
        "chase_wkts": df["chase"].astype(str) + "_" + df["wkts"].clip(upper=7).astype(str),
        "year": df["year"].clip(YEAR_MIN, YEAR_MAX).astype(str),
    })
    return X


class Baseline:
    def fit(self, balls):
        leg = balls[balls["legal"]]
        agg = leg.groupby(CTX + ["phase", "outcome"], observed=True).size().rename("n").reset_index()
        X = _design(agg)
        self.enc = OneHotEncoder(handle_unknown="ignore")
        Xe = self.enc.fit_transform(X)
        self.clf = LogisticRegression(C=10.0, max_iter=2000)
        self.clf.fit(Xe, agg["outcome"], sample_weight=agg["n"])
        # extras per delivery (not player-specific): wide / no-ball rate & runs, byes/legbyes per legal ball
        self.wide_rate = (balls.wides > 0).mean() / balls.legal.mean()  # wides per legal ball
        self.nb_rate = (balls.noballs > 0).mean() / balls.legal.mean()
        self.wide_runs = balls.loc[balls.wides > 0, "runs_total"].mean()
        self.nb_runs = balls.loc[balls.noballs > 0, "runs_total"].mean()
        self.bye_runs = (leg.byes + leg.legbyes).mean()
        return self

    def predict(self, df):
        """Return (n, 8) class probabilities for rows with the CTX columns + phase."""
        P = self.clf.predict_proba(self.enc.transform(_design(df)))
        out = np.zeros((len(df), N_CLASSES))
        out[:, self.clf.classes_] = P
        return out

    def table(self, year):
        """Full lookup table [innings(2), over(20), wkts(10), chase(8)] -> probs for the simulator."""
        idx = pd.MultiIndex.from_product([[1, 2], range(20), range(10), range(8)],
                                         names=["innings", "over", "wkts", "chase"]).to_frame(index=False)
        idx = idx[(idx.innings == 1) == (idx.chase == 0)]
        idx["year"] = year
        idx["phase"] = np.where(idx.over < 6, 0, np.where(idx.over < 15, 1, 2))
        P = self.predict(idx)
        T = np.zeros((2, 20, 10, 8, N_CLASSES))
        T[idx.innings - 1, idx.over, idx.wkts, idx.chase] = P
        T[0, :, :, 1:] = T[0, :, :, :1]  # first innings ignores chase
        return T


if __name__ == "__main__":
    from bbl.features import load_balls
    import time
    t = time.time()
    balls = load_balls()
    print("loaded", len(balls), time.time() - t)
    from bbl.baseline import Baseline as B
    bl = B().fit(balls)
    print("fit", time.time() - t)
    pickle.dump(bl, open("data/processed/baseline.pkl", "wb"))
    leg = balls[balls.legal]
    P = bl.predict(leg.iloc[-200000:])
    y = leg.outcome.values[-200000:]
    print("baseline logloss (last 200k):", -np.log(P[np.arange(len(y)), y]).mean())
    print("pred class means", P.mean(0).round(4))
    print("obs class means ", np.bincount(y, minlength=8) / len(y))
