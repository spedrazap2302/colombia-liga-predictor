"""Live cuadrangular helpers for the app: group tables, the fixture list with
kickoff times, and a fast "what if" simulation of the rest of the groups and
the final.

The simulation follows the same rules as run_monte_carlo in
simulate_season.py: double round-robin, ties on points go to the seed (the
group's best-placed regular-season team, the "punto invisible"), then goal
difference; the two group winners play a two-legged final, first leg at the
Group A winner's ground, with a coin flip standing in for penalties.
"""
import numpy as np
import pandas as pd

from predict_match import scoreline_probabilities, MAX_GOALS

GROUPS = ("group_A", "group_B")

# Kickoff times (Colombia time) and stadiums for the remaining 2026-II games,
# from Dimayor's schedule as reported by Infobae on 4 Dec 2026. The app still
# lists any remaining game that isn't here, just without a date.
SCHEDULE = {
    ("Cali", "America"):        ("Fecha 5", "Sat 5 Dec · 7:00 PM", "Estadio Deportivo Cali"),
    ("Bucaramanga", "Millonarios"): ("Fecha 5", "Sat 5 Dec · 7:00 PM", "Estadio Américo Montanini"),
    ("Once Caldas", "Santa Fe"): ("Fecha 5", "Sun 6 Dec · 6:30 PM", "Estadio Palogrande"),
    ("Medellin", "Nacional"):    ("Fecha 5", "Sun 6 Dec · 6:30 PM", "Estadio Atanasio Girardot"),
    ("Millonarios", "Cali"):     ("Fecha 6", "Tue 8 Dec · 8:15 PM", "Estadio El Campín"),
    ("America", "Bucaramanga"):  ("Fecha 6", "Tue 8 Dec · 8:15 PM", "Estadio Pascual Guerrero"),
    ("Santa Fe", "Medellin"):    ("Fecha 6", "Wed 9 Dec · 7:30 PM", "Estadio El Campín"),
    ("Nacional", "Once Caldas"): ("Fecha 6", "Wed 9 Dec · 7:30 PM", "Estadio Atanasio Girardot"),
}


def remaining_games(group):
    """Every home/away pairing in the group that hasn't been played yet,
    in schedule order when the schedule is known."""
    done = {(h, a) for h, a, _, _ in group["played"]}
    games = [(h, a) for h in group["teams"] for a in group["teams"] if h != a and (h, a) not in done]
    order = list(SCHEDULE)
    return sorted(games, key=lambda g: order.index(g) if g in order else len(order))


def group_table(group, extra_results=()):
    """Table for one group from the real results (plus any what-if results).
    Ties on points go to the seed (slot 0), then goal difference, then goals."""
    teams = group["teams"]
    seed = teams[0]
    s = {t: {"PJ": 0, "G": 0, "E": 0, "P": 0, "GF": 0, "GC": 0, "Pts": 0, "form": []} for t in teams}
    for h, a, hg, ag in list(group["played"]) + list(extra_results):
        for team, gf, gc in ((h, hg, ag), (a, ag, hg)):
            row = s[team]
            row["PJ"] += 1
            row["GF"] += gf
            row["GC"] += gc
            if gf > gc:
                row["G"] += 1; row["Pts"] += 3; row["form"].append("W")
            elif gf == gc:
                row["E"] += 1; row["Pts"] += 1; row["form"].append("D")
            else:
                row["P"] += 1; row["form"].append("L")
    rows = [{"team": t, **{k: v for k, v in r.items() if k != "form"},
             "DG": r["GF"] - r["GC"], "form": r["form"], "seed": t == seed} for t, r in s.items()]
    rows.sort(key=lambda r: (r["Pts"], r["seed"], r["DG"], r["GF"]), reverse=True)
    return pd.DataFrame(rows)


def _cdf(home, away, ratings, home_adjustments):
    grid = scoreline_probabilities(ratings[home], ratings[away], home, away, home_adjustments.get(home, 0))
    p = np.array(list(grid.values()))
    return np.cumsum(p / p.sum())


def _sample(rng, cdf, n):
    idx = np.searchsorted(cdf, rng.random(n), side="right")
    idx = np.minimum(idx, len(cdf) - 1)
    return idx // (MAX_GOALS + 1), idx % (MAX_GOALS + 1)


def simulate_rest(live, ratings, home_adjustments, fixed=None, n=20000, seed=7):
    """Simulates every remaining cuadrangular game and the final n times.

    fixed: {(home, away): (home_goals, away_goals)} results to hold fixed
    (the "what if" picks); everything else is drawn from the model.
    Returns a DataFrame with each team's chance of winning its group
    (= reaching the final) and of winning the title, in %, plus its
    average final group points."""
    fixed = fixed or {}
    rng = np.random.default_rng(seed)
    winners, rows = {}, []
    for stage in GROUPS:
        g = live[stage]
        teams = g["teams"]
        slot = {t: i for i, t in enumerate(teams)}
        pts = np.zeros((n, 4)); gd = np.zeros((n, 4)); gf = np.zeros((n, 4))

        def add(hs, as_, hg, ag):
            pts[:, hs] += np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
            pts[:, as_] += np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
            gd[:, hs] += hg - ag; gd[:, as_] += ag - hg
            gf[:, hs] += hg; gf[:, as_] += ag

        for h, a, hg, ag in g["played"]:
            add(slot[h], slot[a], np.full(n, hg), np.full(n, ag))
        for h, a in remaining_games(g):
            if (h, a) in fixed:
                hg, ag = fixed[(h, a)]
                add(slot[h], slot[a], np.full(n, hg), np.full(n, ag))
            else:
                hg, ag = _sample(rng, _cdf(h, a, ratings, home_adjustments), n)
                add(slot[h], slot[a], hg, ag)

        is_seed = np.zeros((n, 4)); is_seed[:, 0] = 1
        # lexicographic sort: points, then seed, then goal difference, then goals
        key = pts * 1e6 + is_seed * 1e5 + (gd + 500) * 1e2 + gf
        win_slot = key.argmax(axis=1)
        winners[stage] = np.array(teams)[win_slot]
        for i, t in enumerate(teams):
            rows.append({"team": t, "group": stage[-1],
                         "final_%": (win_slot == i).mean() * 100,
                         "avg_pts": pts[:, i].mean()})

    # Final: two legs, first at the Group A winner's ground, coin flip if level
    wa, wb = winners["group_A"], winners["group_B"]
    champion = np.empty(n, dtype=object)
    pairs = pd.Series(list(zip(wa, wb))).value_counts()
    for (a, b), _ in pairs.items():
        mask = (wa == a) & (wb == b)
        k = int(mask.sum())
        h1, a1 = _sample(rng, _cdf(a, b, ratings, home_adjustments), k)
        h2, a2 = _sample(rng, _cdf(b, a, ratings, home_adjustments), k)
        agg_a, agg_b = h1 + a2, a1 + h2
        coin = rng.random(k) < 0.5
        champion[mask] = np.where(agg_a > agg_b, a, np.where(agg_b > agg_a, b, np.where(coin, a, b)))

    out = pd.DataFrame(rows)
    out["title_%"] = out["team"].map(lambda t: (champion == t).mean() * 100)
    return out


def season_champion(played, season):
    """Once both legs of a season's final are in the data, returns
    {"champion", "runner_up", "legs", "aggregate", "penalties"}; otherwise None.

    legs: list of (home, away, home_goals, away_goals) in date order.
    aggregate: {team: goals over both legs}. penalties is True when the tie
    was level and settled by the penalty_winner column. Works for any season
    whose final rows have stage "final" (cuadrangular or knockout format)."""
    rows = played[(played["season"] == season) & (played["stage"] == "final")].sort_values("date")
    if len(rows) < 2:
        return None
    legs = [(m.home_team, m.away_team, int(m.home_goals), int(m.away_goals)) for m in rows.itertuples()][:2]
    agg = {}
    for h, a, hg, ag in legs:
        agg[h] = agg.get(h, 0) + hg
        agg[a] = agg.get(a, 0) + ag
    if len(agg) != 2:
        return None
    t1, t2 = list(agg)
    penalties = agg[t1] == agg[t2]
    if not penalties:
        champ = t1 if agg[t1] > agg[t2] else t2
    else:
        pw = [p for p in rows.get("penalty_winner", pd.Series(dtype=object)) if isinstance(p, str) and p in agg]
        if not pw:
            return None  # level on aggregate and the shoot-out isn't saved yet
        champ = pw[-1]
    return {"champion": champ, "runner_up": t2 if champ == t1 else t1,
            "legs": legs, "aggregate": agg, "penalties": penalties}
