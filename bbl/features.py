"""Add game-state context to each delivery (wickets down, balls left, chase state)."""
import numpy as np
import pandas as pd

# Outcome classes for a legal delivery
#   0: bowler-credited wicket, 1: run out, 2..7: runs off bat 0,1,2,3,4,6 (5->4, 7->6)
RUN_VALUES = np.array([0, 1, 2, 3, 4, 6])
BOWLER_WICKETS = {"caught", "bowled", "lbw", "caught and bowled", "stumped", "hit wicket"}
SETTLE_EDGES = np.array([0, 3, 6, 10, 15, 25, 40])  # batter's balls faced so far this innings
N_SETTLE = len(SETTLE_EDGES)
RRR_EDGES = np.array([0.0, 0.9, 1.15, 1.4, 1.65, 1.9, 2.3, 99])  # required runs per ball


def phase_of(over):
    return np.where(over < 6, 0, np.where(over < 15, 1, 2))


def settle_bucket(faced):
    return (np.searchsorted(SETTLE_EDGES, faced, side="right") - 1).astype(np.int8)


def rrr_bucket(need, balls_left):
    rrr = need / np.maximum(balls_left, 1)
    return np.clip(np.searchsorted(RRR_EDGES, rrr, side="right") - 1, 0, len(RRR_EDGES) - 2)


FULL_MEMBERS = {"Australia", "England", "India", "Pakistan", "South Africa", "New Zealand",
                "West Indies", "Sri Lanka", "Bangladesh", "Zimbabwe", "Ireland", "Afghanistan"}
MAJOR_LEAGUES = ["Indian Premier League", "Blast", "Syed Mushtaq Ali", "Big Bash League",
                 "Bangladesh Premier League", "Caribbean Premier League", "Pakistan Super League",
                 "Super Smash", "CSA T20 Challenge", "International League T20", "Lanka Premier League",
                 "Ram Slam", "SA20", "Major League Cricket", "Mzansi Super League", "MiWAY T20",
                 "National T20 Cup", "Global T20 Canada", "Dhaka Premier"]


def rated_matches(m):
    """Matches in the rating pool: any international involving a full member, or a major
    domestic/franchise league. Associate-only cricket is excluded because those player
    pools barely mix with the rest, so Elo cannot calibrate their strength."""
    intl = (m.team_type == "international") & (m.team1.isin(FULL_MEMBERS) | m.team2.isin(FULL_MEMBERS))
    club = (m.team_type == "club") & m.event.fillna("").str.contains("|".join(MAJOR_LEAGUES))
    return m[intl | club]


def load_balls():
    b = pd.read_parquet("data/processed/balls.parquet")
    m = pd.read_parquet("data/processed/matches.parquet")
    b["match_id"] = b["match_id"].astype(str)
    m = rated_matches(m)
    b = b.merge(m[["match_id", "date", "event", "venue"]], on="match_id")
    b["year"] = b["date"].dt.year
    # order deliveries: date, match, innings, sequence within innings (parquet is in file order)
    b["seq"] = np.arange(len(b))
    b = b.sort_values(["date", "match_id", "innings", "seq"]).reset_index(drop=True)
    g = b.groupby(["match_id", "innings"], sort=False)
    # state BEFORE this delivery
    b["wkts"] = (g["wicket"].cumsum() - b["wicket"]).clip(upper=9).astype(np.int8)
    b["score"] = (g["runs_total"].cumsum() - b["runs_total"]).astype(np.int16)
    b["legal_before"] = (g["legal"].cumsum() - b["legal"]).astype(np.int16)
    tgt_overs = b["target_overs"].fillna(20)
    b["balls_left"] = (tgt_overs * 6 - b["legal_before"]).clip(lower=1).astype(np.int16)
    b["need"] = (b["target_runs"] - b["score"]).astype(float)
    b["phase"] = phase_of(b["over"].values).astype(np.int8)
    # balls the striker has faced before this delivery (wides don't count as balls faced)
    faced = (b["wides"] == 0).astype(np.int16)
    gb = faced.groupby([b["match_id"], b["innings"], b["batter"]], sort=False)
    b["bat_faced"] = (gb.cumsum() - faced).astype(np.int16)
    b["settle"] = settle_bucket(b["bat_faced"].values)
    rb = rrr_bucket(b["need"].fillna(0).values, b["balls_left"].values)
    b["chase"] = np.where(b["innings"] == 2, rb + 1, 0).astype(np.int8)  # 0 = first innings
    rb6 = np.where(b.runs_bat.values >= 6, 6, np.where(b.runs_bat.values == 5, 4, b.runs_bat.values))
    run_cls = np.searchsorted(RUN_VALUES, rb6) + 2
    kind = b["wicket_kind"].fillna("")
    out_cls = np.where(kind.isin(BOWLER_WICKETS) & (b["player_out"] == b["batter"]), 0,
               np.where(kind == "run out", 1, run_cls))
    b["outcome"] = out_cls.astype(np.int8)
    b = b[b["innings"] <= 2]
    return b
