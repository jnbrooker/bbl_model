"""Parse Cricsheet JSON into a ball-by-ball parquet of men's 20-over T20 matches.

Output:
  data/processed/balls.parquet   one row per delivery (super overs excluded)
  data/processed/matches.parquet one row per match (teams, XIs, result, venue)
  data/processed/players.parquet registry id -> most recent name
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import pandas as pd

RAW = "data/raw"
OUT = "data/processed"


def parse_file(path):
    with open(path) as f:
        d = json.load(f)
    info = d["info"]
    if info.get("gender") != "male" or info.get("match_type") not in ("T20", "IT20"):
        return None
    if info.get("overs") != 20 or info.get("balls_per_over", 6) != 6:
        return None
    mid = os.path.basename(path)[:-5]
    reg = info.get("registry", {}).get("people", {})
    pid = lambda n: reg.get(n, "name:" + n)
    teams = info["teams"]
    outcome = info.get("outcome", {})
    event = info.get("event", {})
    match = dict(
        match_id=mid,
        date=info["dates"][0],
        season=str(info.get("season")),
        event=event.get("name", ""),
        match_number=event.get("match_number"),
        stage=event.get("stage"),
        team_type=info.get("team_type"),
        match_type=info["match_type"],
        venue=info.get("venue"),
        city=info.get("city"),
        team1=teams[0],
        team2=teams[1],
        toss_winner=info.get("toss", {}).get("winner"),
        toss_decision=info.get("toss", {}).get("decision"),
        winner=outcome.get("winner"),
        result=outcome.get("result"),  # 'no result' / 'tie' / 'draw'
        eliminator=outcome.get("eliminator"),
        method=outcome.get("method"),
        xi1=[pid(p) for p in info.get("players", {}).get(teams[0], [])],
        xi2=[pid(p) for p in info.get("players", {}).get(teams[1], [])],
    )
    names = {v: k for k, v in reg.items()}
    rows = []
    inn_no = 0
    batting_order = {}
    for inn in d.get("innings", []):
        if inn.get("super_over"):
            continue
        inn_no += 1
        bat_team = inn["team"]
        bowl_team = teams[1] if bat_team == teams[0] else teams[0]
        target = inn.get("target", {})
        order = []
        legal_idx = 0
        for ov in inn.get("overs", []):
            for dl in ov["deliveries"]:
                ex = dl.get("extras", {})
                wides = ex.get("wides", 0)
                nb = ex.get("noballs", 0)
                legal = (wides == 0 and nb == 0)
                if legal:
                    legal_idx += 1
                for p in (dl["batter"], dl["non_striker"]):
                    if pid(p) not in order:
                        order.append(pid(p))
                wk = dl.get("wickets", [])
                w0 = wk[0] if wk else {}
                rows.append(dict(
                    match_id=mid,
                    innings=inn_no,
                    bat_team=bat_team,
                    bowl_team=bowl_team,
                    over=ov["over"],
                    legal_ball=legal_idx,
                    batter=pid(dl["batter"]),
                    bowler=pid(dl["bowler"]),
                    non_striker=pid(dl["non_striker"]),
                    runs_bat=dl["runs"]["batter"],
                    runs_extras=dl["runs"]["extras"],
                    runs_total=dl["runs"]["total"],
                    wides=wides,
                    noballs=nb,
                    byes=ex.get("byes", 0),
                    legbyes=ex.get("legbyes", 0),
                    penalty=ex.get("penalty", 0),
                    legal=legal,
                    wicket=len(wk) > 0,
                    wicket_kind=w0.get("kind"),
                    player_out=pid(w0["player_out"]) if w0 else None,
                    target_runs=target.get("runs"),
                    target_overs=target.get("overs"),
                ))
        batting_order[inn_no] = order
    match["n_innings"] = inn_no
    match["bat_first"] = d["innings"][0]["team"] if d.get("innings") else None
    return match, rows, names, batting_order


def main():
    files = sorted(glob.glob(f"{RAW}/*.json"))
    with Pool() as pool:
        res = pool.map(parse_file, files, chunksize=64)
    matches, balls, names, orders = [], [], {}, []
    for r in res:
        if r is None:
            continue
        m, rows, nm, bo = r
        matches.append(m)
        balls.extend(rows)
        names.update(nm)  # later files overwrite: fine
        for inn, order in bo.items():
            for pos, p in enumerate(order, 1):
                orders.append((m["match_id"], inn, p, pos))
    os.makedirs(OUT, exist_ok=True)
    mdf = pd.DataFrame(matches)
    mdf["date"] = pd.to_datetime(mdf["date"])
    mdf = mdf.sort_values(["date", "match_id"]).reset_index(drop=True)
    bdf = pd.DataFrame(balls)
    bdf["match_id"] = bdf["match_id"].astype("category")
    bdf.to_parquet(f"{OUT}/balls.parquet", index=False)
    mdf.to_parquet(f"{OUT}/matches.parquet", index=False)
    pd.DataFrame(sorted(names.items()), columns=["player_id", "name"]).to_parquet(
        f"{OUT}/players.parquet", index=False)
    pd.DataFrame(orders, columns=["match_id", "innings", "player_id", "bat_pos"]).to_parquet(
        f"{OUT}/batting_order.parquet", index=False)
    print(f"{len(mdf)} matches, {len(bdf)} deliveries, {len(names)} players")
    print(mdf.groupby(mdf.date.dt.year).size().to_string())


if __name__ == "__main__":
    main()
