"""Build the BBL|16 projections workbook from data/processed/season.pkl.

    python -m bbl.report  -> output/BBL16_projections.xlsx
"""
import os
import pickle

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from bbl.ratings import RatingState  # noqa: F401

PROC = "data/processed"
OUT = "output/BBL16_projections.xlsx"
FONT = "Avenir"
HDR_FILL = PatternFill("solid", start_color="1F3864")
SUB_FILL = PatternFill("solid", start_color="D9E1F2")
TEAM_FILL = PatternFill("solid", start_color="FFF2CC")
THIN = Side(style="thin", color="BFBFBF")
F = lambda **k: Font(name=FONT, **k)


def style_header(ws, row, ncol, start=1):
    for c in range(start, start + ncol):
        cell = ws.cell(row=row, column=c)
        cell.font = F(bold=True, color="FFFFFF")
        cell.fill = HDR_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def set_widths(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def write_table(ws, df, row=1, col=1, formats=None, header_height=30):
    formats = formats or {}
    for j, h in enumerate(df.columns):
        ws.cell(row=row, column=col + j, value=h)
    style_header(ws, row, len(df.columns), col)
    ws.row_dimensions[row].height = header_height
    for i, rec in enumerate(df.itertuples(index=False), 1):
        for j, v in enumerate(rec):
            if isinstance(v, float) and np.isnan(v):
                v = None
            if isinstance(v, (np.bool_, bool)):
                v = "Y" if v else ""
            if isinstance(v, np.generic):
                v = v.item()
            c = ws.cell(row=row + i, column=col + j, value=v)
            c.font = F()
            fmt = formats.get(df.columns[j])
            if fmt:
                c.number_format = fmt
    return row + len(df)


def font_all(wb):
    """Make every populated cell use FONT, keeping bold/italic/size/colour."""
    from copy import copy
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if c.value is not None and c.font.name != FONT:
                    f = copy(c.font)
                    f.name = FONT
                    c.font = f


def build():
    S = pickle.load(open(f"{PROC}/season.pkl", "rb"))
    st = pickle.load(open(f"{PROC}/state.pkl", "rb"))
    wb = Workbook()

    # ------------------------------------------------------------------ Summary
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "BBL|16 (2026-27) Monte Carlo projections"
    ws["A1"].font = F(bold=True, size=16)
    info = [
        ("Ratings built from", f"Cricsheet ball-by-ball data, men's T20, up to {S['ratings_cutoff'].date()}"),
        ("Simulations per fixture", S["n"]),
        ("Simulated seasons (ladder/finals)", S["seasons"]),
        ("Fixtures source", "austadiums.com BBL 2026-27 fixture (40 league matches)"),
        ("Squads source", "User-supplied 'Squads Sheet.xlsx' (BBL 2026-2027 tab, replacements applied)"),
        ("XI selection", "Auto-picked per team by Elo value: max 3 overseas, a keeper, 6+ specialist "
                         "batters, enough bowling for 20 overs. Same XI every game (no injuries/rotation)."),
        ("Toss", "Each fixture simulated half with each team batting first"),
        ("Finals", "Top 4: Qualifier 1v2, Knockout 3v4, Challenger, Final; higher seed hosts"),
        ("Ladder", "2 pts per win, ties settled by super-over coin flip; NRR tiebreak"),
    ]
    for i, (k, v) in enumerate(info, 3):
        ws.cell(row=i, column=1, value=k).font = F(bold=True)
        ws.cell(row=i, column=2, value=v).font = F()
    r = 3 + len(info) + 1
    ws.cell(row=r, column=1, value="Elo ratings").font = F(bold=True, size=12)
    notes = [
        "1500 = average player in the rating pool (full-member internationals + major T20 leagues).",
        "bat_run: scoring rate  |  bat_wkt: hard to dismiss  |  bowl_run: economy  |  bowl_wkt: wicket taking.",
        "Every legal ball updates batter vs bowler by how surprising the result was given the match situation "
        "(over, wickets, innings, required rate, year) and the venue.",
        "Bat/Bowl Elo = simple average of the two component ratings (a quick overall index).",
        "Phase ratings: each player also has powerplay (overs 1-6), middle (7-15) and death (16-20) adjustments "
        "that move with phase-specific results and decay back toward zero; the sim uses the rating for the "
        "phase being bowled. Headline ratings are the over-weighted average of the three phases.",
        "~100 Elo points on bat_run is roughly +/-6% strike rate; on wickets, ~1.8x odds of dismissal per 100 pts.",
        "Players with no T20 data start at the new-player prior (shown as 'no data').",
        "Settled-batter effect: the situation baseline also knows how many balls the striker has faced "
        "(new batters score ~1.0 runs/ball vs ~1.5 once set), in both the ratings and the simulator.",
    ]
    for i, t in enumerate(notes, r + 1):
        ws.cell(row=i, column=1, value=t).font = F()
    r = r + len(notes) + 2
    ws.cell(row=r, column=1, value="Sheets").font = F(bold=True, size=12)
    sheets = [("Ladder", "Projected wins, points, finals and title chances; finishing-position distribution"),
              ("Fixtures", "Win probabilities, fair odds, projected scores and key players for all 40 games"),
              ("Scorecards", "Projected (average) scorecard for every fixture"),
              ("Player Projections", "Season totals per player (sum of match projections)"),
              ("Elo - Squads", "Elo ratings for every squad player, with selection flags"),
              ("Elo - All Players", "Elo ratings for all active players with 500+ balls"),
              ("XIs", "Auto-picked XIs in batting order"),
              ("Head to Head", "P(row team beats column team) at the row team's home ground"),
              ("Backtest", "Out-of-sample test of Elo variants (ball weighting, phase ratings)")]
    for i, (a, b) in enumerate(sheets, r + 1):
        ws.cell(row=i, column=1, value=a).font = F(bold=True)
        ws.cell(row=i, column=2, value=b).font = F()
    set_widths(ws, [34, 120])

    # ------------------------------------------------------------------ Ladder
    ws = wb.create_sheet("Ladder")
    L = S["ladder"].copy()
    cols = ["team", "exp_wins", "exp_points", "exp_nrr", "avg_position", "p_minor_premiership",
            "p_top4", "p_make_final", "p_champion", "p_wooden_spoon"] + [f"p_pos{i}" for i in range(1, 9)]
    L = L[cols]
    L.columns = ["Team", "Exp wins", "Exp points", "Exp NRR", "Avg position", "Minor premiers",
                 "Top 4", "Make Final", "Champion", "Wooden spoon"] + [f"P({i})" for i in range(1, 9)]
    L.insert(1, "Rank", range(1, len(L) + 1))
    pct = {c: "0.0%" for c in L.columns[6:]}
    end = write_table(ws, L, formats={"Exp wins": "0.0", "Exp points": "0.0", "Exp NRR": "+0.000;-0.000",
                                      "Avg position": "0.0", **pct})
    ws.cell(row=end + 1, column=1, value="Total").font = F(bold=True)
    for c in (3, 4):
        col = get_column_letter(c)
        ws.cell(row=end + 1, column=c, value=f"=SUM({col}2:{col}{end})").number_format = "0.0"
    for c in range(7, len(L.columns) + 1):
        col = get_column_letter(c)
        ws.cell(row=end + 1, column=c, value=f"=SUM({col}2:{col}{end})").number_format = "0%"
    ws.cell(row=end + 3, column=1, value="Totals check: 40 games -> 40 wins / 80 points; Top 4 sums to 400%, "
                                          "Make Final 200%, Champion 100%, each P(position) column 100%.").font = F(italic=True)
    ws.conditional_formatting.add(f"K2:R{end}", ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF",
                                                               end_type="max", end_color="5B9BD5"))
    ws.conditional_formatting.add(f"J2:J{end}", ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF",
                                                               end_type="max", end_color="70AD47"))
    set_widths(ws, [22, 6] + [11] * (len(L.columns) - 2))
    ws.freeze_panes = "C2"

    # ------------------------------------------------------------------ Fixtures
    ws = wb.create_sheet("Fixtures")
    M = S["matches"]
    hdr = ["Match", "Date", "Venue", "City", "Home", "Away", "P(Home win)", "P(Away win)", "Fair odds Home",
           "Fair odds Away", "Projected winner", "Home proj score", "Home 10-90%", "Away proj score",
           "Away 10-90%", "Avg 1st inns", "Home top bat", "Home top bowler", "Away top bat", "Away top bowler"]
    for j, h in enumerate(hdr, 1):
        ws.cell(row=1, column=j, value=h)
    style_header(ws, 1, len(hdr))
    ws.row_dimensions[1].height = 30
    for i, m in enumerate(M.itertuples(index=False), 2):
        vals = [m.match_no, pd.Timestamp(m.date).to_pydatetime(), m.venue, m.city, m.home, m.away,
                float(m.p_home), f"=1-G{i}", f"=1/G{i}", f"=1/H{i}", f'=IF(G{i}>=0.5,E{i},F{i})',
                float(m.home_score), f"{m.home_score_p10:.0f}-{m.home_score_p90:.0f}", float(m.away_score),
                f"{m.away_score_p10:.0f}-{m.away_score_p90:.0f}", float(m.first_inns),
                m.home_top_bat, m.home_top_bowl, m.away_top_bat, m.away_top_bowl]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = F()
        ws.cell(row=i, column=2).number_format = "ddd dd-mmm-yy"
        for j in (7, 8):
            ws.cell(row=i, column=j).number_format = "0.0%"
        for j in (9, 10):
            ws.cell(row=i, column=j).number_format = "0.00"
        for j in (12, 14, 16):
            ws.cell(row=i, column=j).number_format = "0"
    last = len(M) + 1
    ws.conditional_formatting.add(f"G2:H{last}", ColorScaleRule(start_type="num", start_value=0.3, start_color="F8696B",
                                                                mid_type="num", mid_value=0.5, mid_color="FFFFFF",
                                                                end_type="num", end_value=0.7, end_color="63BE7B"))
    set_widths(ws, [7, 14, 26, 12, 20, 20, 10, 10, 10, 10, 20, 10, 10, 10, 10, 10, 16, 16, 16, 16])
    ws.freeze_panes = "G2"

    # ------------------------------------------------------------------ Scorecards
    ws = wb.create_sheet("Scorecards")
    C = S["cards"]
    set_widths(ws, [6, 22, 9, 9, 9, 8, 8, 9, 9, 3, 22, 9, 9, 9, 9, 9])
    row = 1
    ws.cell(row=row, column=1, value="Projected scorecards: average outcome across all simulations "
                                      "(runs/balls/wickets are expectations, so they won't look like a single real game)").font = F(italic=True)
    row = 3
    bat_hdr = ["#", "Batter", "Runs", "Balls", "SR", "4s", "6s", "P(bats)", "P(50+)"]
    bowl_hdr = ["Bowler", "Overs", "Runs", "Wkts", "Econ", "P(3w+)"]
    for m in M.itertuples(index=False):
        t = f"Match {m.match_no}: {m.home} v {m.away}  |  {m.venue}, {m.date}  |  {m.home} {m.p_home:.0%} - {m.away} {1 - m.p_home:.0%}"
        c = ws.cell(row=row, column=1, value=t)
        c.font = F(bold=True, color="FFFFFF", size=11)
        for j in range(1, 17):
            ws.cell(row=row, column=j).fill = HDR_FILL
        row += 1
        for team, opp, score in ((m.home, m.away, m.home_score), (m.away, m.home, m.away_score)):
            bat = C[(C.match_no == m.match_no) & (C.team == team)].sort_values("pos")
            bowl = C[(C.match_no == m.match_no) & (C.team == opp)]
            bowl = bowl[bowl.exp_overs > 0.05].sort_values("exp_overs", ascending=False)
            ws.cell(row=row, column=1, value=f"{team} batting").font = F(bold=True)
            ws.cell(row=row, column=11, value=f"{opp} bowling").font = F(bold=True)
            for j in range(1, 17):
                ws.cell(row=row, column=j).fill = TEAM_FILL
            row += 1
            for j, h in enumerate(bat_hdr, 1):
                c = ws.cell(row=row, column=j, value=h); c.font = F(bold=True); c.fill = SUB_FILL
            for j, h in enumerate(bowl_hdr, 11):
                c = ws.cell(row=row, column=j, value=h); c.font = F(bold=True); c.fill = SUB_FILL
            row += 1
            first = row
            for k, b in enumerate(bat.itertuples(index=False)):
                r_ = row + k
                vals = [b.pos, b.player, b.exp_runs, b.exp_balls, f"=IF(D{r_}>0,100*C{r_}/D{r_},\"\")",
                        b.exp_4s, b.exp_6s, b.p_bat, b.p_50plus]
                fm = ["0", None, "0.0", "0.0", "0.0", "0.0", "0.0", "0%", "0%"]
                for j, (v, f_) in enumerate(zip(vals, fm), 1):
                    c = ws.cell(row=r_, column=j, value=v); c.font = F()
                    if f_: c.number_format = f_
            for k, b in enumerate(bowl.itertuples(index=False)):
                r_ = row + k
                vals = [b.player, b.exp_overs, b.exp_conceded, b.exp_wkts,
                        f"=IF(L{r_}>0,M{r_}/L{r_},\"\")", b.p_3wkts]
                fm = [None, "0.0", "0.0", "0.00", "0.00", "0%"]
                for j, (v, f_) in enumerate(zip(vals, fm), 11):
                    c = ws.cell(row=r_, column=j, value=v); c.font = F()
                    if f_: c.number_format = f_
            nrows = max(len(bat), len(bowl))
            lastb = row + len(bat) - 1
            row += nrows
            ws.cell(row=row, column=2, value="Extras").font = F(italic=True)
            ws.cell(row=row, column=3, value=f"=C{row + 1}-SUM(C{first}:C{lastb})").number_format = "0.0"
            ws.cell(row=row + 1, column=2, value="Projected total").font = F(bold=True)
            c = ws.cell(row=row + 1, column=3, value=float(score)); c.number_format = "0.0"; c.font = F(bold=True)
            lastw = first + len(bowl) - 1
            ws.cell(row=row + 1, column=11, value="Totals").font = F(bold=True)
            for col in ("L", "M", "N"):
                c = ws.cell(row=row + 1, column=ord(col) - 64, value=f"=SUM({col}{first}:{col}{lastw})")
                c.number_format = "0.0"; c.font = F(bold=True)
            row += 3
        row += 1

    # ------------------------------------------------------------------ Player projections
    ws = wb.create_sheet("Player Projections")
    P = S["season_players"].sort_values(["team", "runs"], ascending=[True, False])
    P = P[["team", "player", "matches", "runs", "balls", "dismissals", "fours", "sixes", "fifties",
           "overs", "conceded", "wickets", "three_fors"]]
    hdr = ["Team", "Player", "Matches", "Runs", "Balls", "Dismissals", "Average", "Strike rate", "4s", "6s",
           "50+ scores", "Overs", "Runs conceded", "Wickets", "Economy", "Bowling avg", "3+ wkt hauls"]
    for j, h in enumerate(hdr, 1):
        ws.cell(row=1, column=j, value=h)
    style_header(ws, 1, len(hdr))
    ws.row_dimensions[1].height = 30
    for i, p in enumerate(P.itertuples(index=False), 2):
        vals = [p.team, p.player, int(p.matches), p.runs, p.balls, p.dismissals,
                f"=IF(F{i}>0.05,D{i}/F{i},\"\")", f"=IF(E{i}>0,100*D{i}/E{i},\"\")",
                p.fours, p.sixes, p.fifties, p.overs, p.conceded, p.wickets,
                f"=IF(L{i}>0.1,M{i}/L{i},\"\")", f"=IF(N{i}>0.05,M{i}/N{i},\"\")", p.three_fors]
        fm = [None, None, "0", "0", "0", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "0", "0.0", "0.00", "0.0", "0.0"]
        for j, (v, f_) in enumerate(zip(vals, fm), 1):
            c = ws.cell(row=i, column=j, value=v); c.font = F()
            if f_: c.number_format = f_
    set_widths(ws, [20, 22] + [10] * 15)
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(hdr))}{len(P) + 1}"

    # ------------------------------------------------------------------ Elo squads
    ws = wb.create_sheet("Elo - Squads")
    Q = S["squads"].copy()
    Q["balls_faced"] = [int(st.nb[st.pidx[p]]) if p in st.pidx else 0 for p in Q.player_id]
    Q["balls_bowled"] = [int(st.nw[st.pidx[p]]) if p in st.pidx else 0 for p in Q.player_id]
    Q = Q.sort_values(["team", "in_xi", "bat_pos"], ascending=[True, False, True])
    hdr = ["Team", "Player (sheet)", "Cricsheet name", "In XI", "Overseas", "Keeper", "Bat run", "Bat wkt",
           "Bat Elo", "Bowl run", "Bowl wkt", "Bowl Elo", "Bat Elo PP", "Bat Elo Mid", "Bat Elo Death",
           "Bowl Elo PP", "Bowl Elo Mid", "Bowl Elo Death", "Balls faced", "Balls bowled", "Usual bat pos",
           "Overs / match", "BBL apps", "Last played", "Note"]
    for j, h in enumerate(hdr, 1):
        ws.cell(row=1, column=j, value=h)
    style_header(ws, 1, len(hdr))
    ws.row_dimensions[1].height = 30
    for i, q in enumerate(Q.itertuples(index=False), 2):
        lp = q.last_played.to_pydatetime() if pd.notna(q.last_played) else None
        vals = [q.team, q.sheet_name, q.cricsheet_name, "Y" if q.in_xi else "", "Y" if q.overseas else "",
                "Y" if q.wk else "", q.bat_run, q.bat_wkt, f"=AVERAGE(G{i}:H{i})", q.bowl_run, q.bowl_wkt,
                f"=AVERAGE(J{i}:K{i})", q.bat_elo_pp, q.bat_elo_mid, q.bat_elo_death,
                q.bowl_elo_pp, q.bowl_elo_mid, q.bowl_elo_death, q.balls_faced, q.balls_bowled,
                q.bat_pos if q.balls_faced > 0 else None, q.exp_overs, q.bbl_apps, lp,
                "new-player prior (no T20 data)" if q.cricsheet_name == "(no data)" else (q.match_note or "")]
        fm = [None] * 6 + ["0"] * 12 + ["#,##0", "#,##0", "0.0", "0.0", "0", "dd-mmm-yy", None]
        for j, (v, f_) in enumerate(zip(vals, fm), 1):
            c = ws.cell(row=i, column=j, value=v); c.font = F(bold=bool(q.in_xi) and j == 2)
            if f_: c.number_format = f_
    last = len(Q) + 1
    for col in ("G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R"):
        ws.conditional_formatting.add(f"{col}2:{col}{last}", ColorScaleRule(
            start_type="num", start_value=1400, start_color="F8696B", mid_type="num", mid_value=1500,
            mid_color="FFFFFF", end_type="num", end_value=1650, end_color="63BE7B"))
    set_widths(ws, [20, 22, 18, 6, 9, 7] + [9] * 12 + [10, 10, 10, 10, 9, 11, 34])
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:Y{last}"

    # ------------------------------------------------------------------ Elo all
    ws = wb.create_sheet("Elo - All Players")
    A = st.table(min_balls=500)
    m = pd.read_parquet(f"{PROC}/matches.parquet")
    apps = pd.concat([m[["date", "xi1"]].rename(columns={"xi1": "x"}), m[["date", "xi2"]].rename(columns={"xi2": "x"})]).explode("x")
    lastp = apps.groupby("x").date.max()
    A["last_played"] = A.player_id.map(lastp)
    A = A[(A.last_played >= "2025-01-01") & ((A.balls_faced >= 500) | (A.balls_bowled >= 500))]
    A = A.sort_values("bat_elo", ascending=False)
    hdr = ["Player", "Bat run", "Bat wkt", "Bat Elo", "Bowl run", "Bowl wkt", "Bowl Elo", "Balls faced",
           "Balls bowled", "Last played", "Bat Elo PP", "Bat Elo Mid", "Bat Elo Death",
           "Bowl Elo PP", "Bowl Elo Mid", "Bowl Elo Death"]
    for j, h in enumerate(hdr, 1):
        ws.cell(row=1, column=j, value=h)
    style_header(ws, 1, len(hdr))
    for i, a in enumerate(A.itertuples(index=False), 2):
        vals = [a.name, a.bat_run, a.bat_wkt, f'=IF(COUNT(B{i}:C{i})=2,AVERAGE(B{i}:C{i}),"")', a.bowl_run, a.bowl_wkt,
                f'=IF(COUNT(E{i}:F{i})=2,AVERAGE(E{i}:F{i}),"")', a.balls_faced, a.balls_bowled,
                a.last_played.to_pydatetime(), a.bat_elo_pp, a.bat_elo_mid, a.bat_elo_death,
                a.bowl_elo_pp, a.bowl_elo_mid, a.bowl_elo_death]
        fm = [None, "0", "0", "0", "0", "0", "0", "#,##0", "#,##0", "dd-mmm-yy"] + ["0"] * 6
        for j, (v, f_) in enumerate(zip(vals, fm), 1):
            if isinstance(v, float) and np.isnan(v):
                v = None
            c = ws.cell(row=i, column=j, value=v); c.font = F()
            if f_: c.number_format = f_
    ws.cell(row=len(A) + 3, column=1, value="Active since 2025 with 500+ balls faced or bowled; ratings shown only "
                                            "for the discipline with 500+ balls.").font = F(italic=True)
    set_widths(ws, [24, 9, 9, 9, 9, 9, 9, 11, 11, 12] + [10] * 6)
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:P{len(A) + 1}"

    # ------------------------------------------------------------------ XIs
    ws = wb.create_sheet("XIs")
    teams = sorted(S["xis"])
    for j, t in enumerate(teams, 1):
        ws.cell(row=1, column=j, value=t)
        for i, p in enumerate(S["xis"][t], 2):
            ws.cell(row=i, column=j, value=p).font = F()
    style_header(ws, 1, len(teams))
    set_widths(ws, [20] * len(teams))
    ws.cell(row=14, column=1, value="Batting order top to bottom. Edit lineups/<Team>.txt and run "
                                    "`python -m bbl.season --use-lineups` then `python -m bbl.report` to change.").font = F(italic=True)

    # ------------------------------------------------------------------ H2H
    ws = wb.create_sheet("Head to Head")
    H = S["P_home"]
    ws.cell(row=1, column=1, value="Home \\ Away")
    for j, t in enumerate(H.columns, 2):
        ws.cell(row=1, column=j, value=t)
    style_header(ws, 1, len(H.columns) + 1)
    ws.row_dimensions[1].height = 30
    for i, t in enumerate(H.index, 2):
        ws.cell(row=i, column=1, value=t).font = F(bold=True)
        for j, u in enumerate(H.columns, 2):
            c = ws.cell(row=i, column=j, value=None if t == u else float(H.loc[t, u]))
            c.number_format = "0%"; c.font = F()
    n = len(H) + 1
    ws.conditional_formatting.add(f"B2:{get_column_letter(n)}{n}", ColorScaleRule(
        start_type="num", start_value=0.3, start_color="F8696B", mid_type="num", mid_value=0.5,
        mid_color="FFFFFF", end_type="num", end_value=0.7, end_color="63BE7B"))
    ws.cell(row=n + 2, column=1, value="P(row team beats column team) with the row team at its home ground "
                                       "(used for finals).").font = F(italic=True)
    set_widths(ws, [22] + [12] * len(H.columns))

    # ------------------------------------------------------------------ Backtest
    if os.path.exists(f"{PROC}/backtest_summary.csv"):
        ws = wb.create_sheet("Backtest")
        B = pd.read_csv(f"{PROC}/backtest_summary.csv")
        ws["A1"] = "Elo weighting variants: tuned on 2022-23 deliveries, tested on 2024-26 deliveries (never seen in tuning)"
        ws["A1"].font = F(bold=True)
        end = write_table(ws, B, row=3, formats={c: "0.00000" for c in B.columns if "logloss" in c})
        notes = ["Per-ball log loss over the full outcome (wicket / run out / 0,1,2,3,4,6). Lower = better.",
                 "linear = current model: a ball's runs count at face value, weighted by how surprising they were.",
                 "cap4 = six counts as four; sqrt = damps boundaries; convex = boosts boundaries; "
                 "runs_only / wickets_only = one rating dimension switched off; venue_only / no_elo = no player ratings.",
                 "phase = linear plus powerplay/middle/death adjustments. Gain over linear on 2024-26: "
                 "0.00030 +/- 0.00009 per ball (2 s.e., clustered by match); BBL 0.00046 +/- 0.00028.",
                 "settled batter (adopted) = phase plus balls-faced-this-innings in the baseline. Gain over phase: "
                 "0.00655 +/- 0.00036 per ball; BBL 0.00626 +/- 0.00139 (larger than all player ratings combined).",
                 "Rejected on top of settled: chase adjustments (+0.00005 +/- 0.00003; BBL +0.00005 +/- 0.00010, and "
                 "behaves like within-match 'hot today' form rather than chasing skill); form decay "
                 "(+0.00002 +/- 0.00003; tuner pushed the decay to ~22 years, i.e. off).",
                 "Match-level check (earlier, BBL 2023/24-2025/26, 115 games, walk-forward): log loss 0.674 vs coin flip 0.693, "
                 "Brier 0.240 vs 0.250, picked the winner 61.7%."]
        for k, t in enumerate(notes):
            ws.cell(row=end + 2 + k, column=1, value=t).font = F(italic=True)
        set_widths(ws, [16] + [12] * (len(B.columns) - 1))

    font_all(wb)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    wb.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
