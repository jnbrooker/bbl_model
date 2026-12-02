"""Read BBL squads from 'Squads Sheet.xlsx' and match names to Cricsheet player ids.

The sheet uses full names ("Mitchell Marsh"), Cricsheet uses initials ("MR Marsh"), so names
are matched on surname (typo-tolerant) + first initial, preferring players with BBL /
Australian experience and recent activity. Anything the matcher gets wrong can be pinned in
OVERRIDES below (sheet name -> Cricsheet name, or None for "no data / debutant").
"""
import difflib
import re
import unicodedata

import numpy as np
import openpyxl
import pandas as pd

SHEET = "Squads Sheet.xlsx"
TEAMS = ["Adelaide Strikers", "Brisbane Heat", "Hobart Hurricanes", "Melbourne Renegades",
         "Melbourne Stars", "Perth Scorchers", "Sydney Sixers", "Sydney Thunder"]

# sheet name (or (team, sheet name)) -> cricsheet display name; None = treat as no data
OVERRIDES = {
    "Tom Balkin": "Thomas Balkin",
    "Fergus O'Niel": "F O'Neill",
    "Lachie Bangs": None,          # matcher picked an unrelated 'L Banks'
    "Harjas Singh": None,          # no T20 data; matcher picked an unrelated Singh
    "Jake Scott": None,            # 'JE Scott' (last played 2023, no Aus games) is not him
    ("Melbourne Stars", "Tom Rogers"): "TF Rogers",
    ("Melbourne Renegades", "Tom Rogers"): "TS Rogers",
}


def _is_flag(ch):
    o = ord(ch)
    return o >= 0x1F000 or 0xE0000 <= o <= 0xE007F or o in (0xFE0F, 0x200D)


def clean(cell):
    s = str(cell)
    overseas = any(_is_flag(c) for c in s)
    wk = "(wk)" in s.lower()
    captain = "(c)" in s.lower()
    s = "".join(c for c in s if not _is_flag(c))
    s = re.sub(r"\((c|wk|sup)\)", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return s, overseas, wk, captain


def read_squads(season="BBL 2026-2027"):
    ws = openpyxl.load_workbook(SHEET, data_only=True)["BBL"]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    start = next(i for i, r in enumerate(rows) if r[0] and str(r[0]).strip() == season)
    hdr = [str(c).strip() if c else None for c in rows[start + 1]]
    assert hdr[:8] == TEAMS, hdr
    squads = {t: [] for t in TEAMS}
    i = start + 3  # skip team header + coaches row
    while i < len(rows) and not (rows[i][0] and "REPLACEMENTS" in str(rows[i][0]).upper()):
        for j, t in enumerate(TEAMS):
            c = rows[i][j]
            if c and str(c).strip():
                squads[t].append(clean(c))
        i += 1
    # replacements: "🔻 Out  🔺 In" per team column, until the next season header
    i += 1
    while i < len(rows) and not (rows[i][0] and str(rows[i][0]).startswith("BBL ")):
        for j, t in enumerate(TEAMS):
            c = rows[i][j]
            if c and "🔻" in str(c):
                m = re.match(r"\s*🔻(.*?)🔺(.*)", str(c))
                out_n, in_n = clean(m.group(1))[0], clean(m.group(2))
                squads[t] = [p for p in squads[t] if p[0].lower() != out_n.lower()]
                if in_n[0].lower() != "xx" and in_n[0].lower() not in [p[0].lower() for p in squads[t]]:
                    squads[t].append(in_n)
        i += 1
    rows_out = []
    for t, ps in squads.items():
        for name, ovs, wk, cap in ps:
            rows_out.append(dict(team=t, sheet_name=name, overseas=ovs, wk=wk, captain=cap))
    return pd.DataFrame(rows_out)


def _norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def candidate_table(st):
    """Per Cricsheet player: name tokens, activity and Australian experience."""
    m = pd.read_parquet("data/processed/matches.parquet")
    m["xi"] = [list(a) + list(b) for a, b in zip(m.xi1, m.xi2)]
    apps = m[["date", "event", "xi"]].explode("xi").dropna()
    g = apps.groupby("xi")
    last = g.date.max()
    bbl = apps[apps.event == "Big Bash League"].groupby("xi").size()
    aus = apps[apps.event.fillna("").str.contains("Big Bash|Australia")].groupby("xi").size()
    rows = []
    for pid, nm in st.names.items():
        toks = nm.split()
        rows.append(dict(player_id=pid, name=nm, first=toks[0], last=" ".join(toks[1:]) or toks[0],
                         last_n=_norm(toks[-1]), lastall_n=_norm("".join(toks[1:])),
                         last_played=last.get(pid), bbl_apps=int(bbl.get(pid, 0)),
                         aus_apps=int(aus.get(pid, 0)),
                         balls=float(st.nb[st.pidx[pid]] + st.nw[st.pidx[pid]]) if pid in st.pidx else 0.0))
    return pd.DataFrame(rows)


def match_name(sheet_name, cand):
    toks = sheet_name.split()
    first, last = toks[0], toks[-1]
    last_n, multi_n = _norm(last), _norm("".join(toks[1:]))
    # surname similarity (handles typos like 'Labuschnage', 'Braynt', 'Stanlanke')
    sim = np.maximum(
        cand.last_n.map(lambda x: difflib.SequenceMatcher(None, x, last_n).ratio()).values,
        cand.lastall_n.map(lambda x: difflib.SequenceMatcher(None, x, multi_n).ratio()).values)
    ok = sim >= 0.8
    c = cand[ok].copy()
    if c.empty:
        return None, 0.0, "no surname match"
    c["sim"] = sim[ok]
    f = first[0].lower()
    is_init = c["first"].str.fullmatch(r"[A-Z]{1,4}")
    init_ok = np.where(is_init, c["first"].str[0].str.lower() == f,
                       c["first"].map(lambda x: difflib.SequenceMatcher(None, _norm(x), _norm(first)).ratio() >= 0.75))
    c = c[init_ok]
    if c.empty:
        return None, 0.0, "surname only (initial mismatch)"
    recent = c.last_played.fillna(pd.Timestamp("2000-01-01")).dt.year.clip(2015, 2026) - 2015
    c["score"] = (3 * c.sim + 0.5 * np.log1p(c.bbl_apps) + 0.3 * np.log1p(c.aus_apps)
                  + 0.15 * np.log1p(c.balls) + 0.1 * recent)
    c = c.sort_values("score", ascending=False)
    best = c.iloc[0]
    note = ""
    if len(c) > 1 and c.iloc[1].score > best.score - 0.5:
        note = "close alt: " + c.iloc[1]["name"]
    return best.player_id, best.score, note


def resolve_squads(st):
    sq = read_squads()
    cand = candidate_table(st)
    by_name = dict(zip(cand.name, cand.player_id))
    ids, notes, names = [], [], []
    for t, n in zip(sq.team, sq.sheet_name):
        key = (t, n) if (t, n) in OVERRIDES else n
        if key in OVERRIDES:
            o = OVERRIDES[key]
            pid = by_name.get(o) if o else None
            note = "override"
        else:
            pid, _, note = match_name(n, cand)
        ids.append(pid if pid else "new:" + n)
        names.append(st.names.get(pid, "(no data)") if pid else "(no data)")
        notes.append(note)
    sq["player_id"], sq["cricsheet_name"], sq["match_note"] = ids, names, notes
    info = cand.set_index("player_id")
    sq["bbl_apps"] = sq.player_id.map(info.bbl_apps).fillna(0).astype(int)
    sq["last_played"] = sq.player_id.map(info.last_played)
    return sq


if __name__ == "__main__":
    import pickle
    from bbl.ratings import RatingState  # noqa: F401
    st = pickle.load(open("data/processed/state.pkl", "rb"))
    sq = resolve_squads(st)
    pd.set_option("display.width", 200, "display.max_rows", 300)
    print(sq[["team", "sheet_name", "cricsheet_name", "overseas", "wk", "bbl_apps", "last_played", "match_note"]].to_string())
