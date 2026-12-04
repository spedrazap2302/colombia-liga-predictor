"""Save the current title odds to data/title_odds.json.

The GitHub Action runs this every morning after the new results come in.
My portfolio site reads the file to show the live odds on its home page.

Run it by hand with:  python src/export_odds.py
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from load_data import load_data
from elo_model import build_ratings
from simulate_season import run_monte_carlo, N_SIMULATIONS
from standings import CURRENT_SEASON

OUT = Path(__file__).resolve().parent.parent / "data" / "title_odds.json"

played, upcoming = load_data()
ratings = build_ratings(played)
odds = run_monte_carlo(played, upcoming, ratings, CURRENT_SEASON)

result = {
    "season": CURRENT_SEASON,
    "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    "latest_result": played["date"].max().strftime("%Y-%m-%d"),
    "simulations": N_SIMULATIONS,
    # Only teams that still have a chance, highest first
    "odds": [
        {"team": row["team"], "probability": float(row["title_probability_%"])}
        for _, row in odds.iterrows()
        if row["title_probability_%"] > 0
    ],
}

OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
print(f"Saved {len(result['odds'])} teams to {OUT.name} (latest result {result['latest_result']})")
