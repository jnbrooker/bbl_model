# BBL Monte Carlo model

Ball-by-ball Elo ratings for T20 batters and bowlers, feeding a Monte Carlo match simulator for
the Big Bash League. Data: [Cricsheet](https://cricsheet.org) `all_json.zip`.

## Pipeline

```bash
python -m bbl.parse        # zip -> data/processed/*.parquet (men's 20-over T20s)
python -m bbl.baseline     # context model: outcome probs by innings/over/wickets/chase/year
python -m bbl.ratings      # run Elo over all history -> data/processed/ratings.csv, state.pkl
python -m bbl.backtest     # walk-forward test on the last 3 BBL seasons
python -m bbl.predict --init-lineups
python -m bbl.predict "Perth Scorchers" "Sydney Sixers" --venue "Perth Stadium"
```

Season projections (squads from `Squads Sheet.xlsx`, fixtures in `inputs/fixtures_bbl16.csv`):

```bash
python -m bbl.squads       # check squad-name -> player matching (fix in OVERRIDES in bbl/squads.py)
python -m bbl.season       # auto-pick XIs, sim all fixtures + 50k seasons/finals
python -m bbl.season --use-lineups   # after hand-editing lineups/<Team>.txt
python -m bbl.report       # -> output/BBL16_projections.xlsx
python -m bbl.tune         # retune / compare Elo weighting variants (ball-level, out of sample)
```

(Unzip `all_json.zip` into `data/raw/` first. When Cricsheet updates, re-download, re-unzip,
delete `data/processed/elo_input.pkl` and rerun the pipeline.)

## The Elo system

Each player has four ratings (1500 = average player in the rating pool):

| rating | meaning |
|---|---|
| `bat_run` | scoring rate (how far the batter tilts outcomes toward 4s/6s) |
| `bat_wkt` | wicket resistance |
| `bowl_run` | run restriction |
| `bowl_wkt` | wicket taking |

Every legal ball is two head-to-head Elo "games" between the striker and the bowler, scored
against a **context baseline** (what an average batter vs average bowler does at this over,
wickets down, innings, required rate and year):

* **Wicket game** — `P(out) = sigmoid(logit(p_baseline) + ln10/400 · (bowl_wkt − bat_wkt + venue))`.
  After the ball, the bowler gains and the batter loses `K·(out − P(out))`. Run outs aren't credited
  to the bowler.
* **Runs game** — the baseline distribution over 0/1/2/3/4/6 is exponentially tilted by
  `θ = 0.0006 · (bat_run − bowl_run + venue)`, i.e. `P(k) ∝ q_k·e^{θk}`. After the ball the batter
  gains and the bowler loses `K·(runs − expected runs)`.

**How each ball result is weighted:** the weight is how surprising the result was,
given the match situation and who was batting and bowling. These updates are the gradient of the
log-likelihood, so nothing is hand-tuned. With expected runs of ~1.3:
a six = +4.7K for the batter, a four = +2.7K, a single = −0.3K, a dot = −1.3K. A wicket when the
model gave 5% moves the bowler +0.95K; a dot in the 19th over (when the baseline expects ~1.8)
is worth more to the bowler than a dot in the 8th.

Other details:
* **Phase ratings:** each player also carries powerplay / middle / death adjustments (decaying toward
  zero) on top of the four ratings; the sim uses the rating for the phase being bowled.
* **Settled batter:** the baseline includes how many balls the striker has faced this innings
  (new batters ~1.0 runs/ball vs ~1.5 once set). This was the single biggest accuracy gain.
* Tested and rejected (code kept, switched off): form/inactivity decay, batting-first vs chasing
  adjustments, and hand-weighted run values (cap sixes, sqrt, convex). See `python -m bbl.tune`.
* K shrinks with experience: `K · (floor + (1−floor)·n0/(n0+balls))`. All parameters (K values,
  shrinkage, starting ratings for debutants, venue K) were tuned by minimising out-of-sample
  log loss on 2023–26 deliveries.
* **Venues** carry their own run and wicket ratings (Bellerive and the Gabba ≠ the SCG).
* **Rating pool:** only internationals involving a full member, plus major domestic and franchise
  leagues. Associate-only cricket is left out because those players rarely meet the rest
  of the pool, so Elo can't calibrate them (before this filter, Ugandan bowlers rated above Bumrah).

## Simulator

`bbl/sim.py` plays the match ball by ball, vectorised over thousands of sims, with the
same model used to fit the ratings, so ratings → probabilities are consistent. Bowlers are
picked each over in proportion to each player's historical usage at that over number (max 4,
no consecutive overs). Ties go to a 50/50 super over.

Lineups come from `lineups/<Team>.txt` (one player per line, in batting order).
`--init-lineups` writes each team's last BBL XI, so you can edit them once squads are known.

## Known simplifications / next steps
* Extras happen at league-average rates, and every bowler concedes them at the same rate.
* The BBL Power Surge and DLS aren't modelled; venue ratings partly absorb scoring levels.
* No ageing or form decay beyond the K floor; no home advantage term.
* Season/ladder/finals simulation isn't built yet.
