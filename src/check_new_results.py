"""Decides whether the results updater needs to run right now.

The GitHub Action wakes up every 30 minutes on match evenings and runs this
first. It looks at ESPN's Liga BetPlay schedule for yesterday and today
(Colombian time) and answers "yes" only when a game has finished that isn't
in data/matches.csv yet. So the site updates shortly after each match day,
following the real fixture list (including rescheduled games and the final),
and the rest of the time the job stops after a couple of seconds.

Uses only Python's standard library, so the Action doesn't have to install
anything for this check.

    python src/check_new_results.py      # prints yes/no and, inside GitHub
                                         # Actions, sets the step output run=true/false
"""
import csv
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone

DATA_PATH = "data/matches.csv"
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/soccer/col.1/scoreboard"
COLOMBIA_TZ = timezone(timedelta(hours=-5))


def saved_ids(path=DATA_PATH):
    with open(path, newline="", encoding="utf-8") as f:
        return {row["espn_id"] for row in csv.DictReader(f) if row.get("espn_id")}


def events_on(day):
    req = urllib.request.Request(f"{SCOREBOARD}?dates={day:%Y%m%d}",
                                 headers={"User-Agent": "colombia-liga-predictor (personal project)"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp).get("events", [])


def finished_but_unsaved(now=None):
    """ESPN ids of games that have ended and aren't in the CSV yet."""
    today = (now or datetime.now(COLOMBIA_TZ)).date()
    have = saved_ids()
    missing = []
    for day in (today - timedelta(days=1), today):
        for e in events_on(day):
            if e["status"]["type"].get("completed") and str(e["id"]) not in have:
                missing.append(f'{e["id"]} {e.get("name", "")}')
    return missing


def main():
    try:
        missing = finished_but_unsaved()
    except Exception as err:  # ESPN down: let the daily catch-up run handle it
        print(f"Couldn't read ESPN's schedule ({err}); skipping this check.")
        missing = []
    run = bool(missing)
    print("New finished games:\n  " + "\n  ".join(missing) if run else "No new finished games.")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"run={'true' if run else 'false'}\n")


if __name__ == "__main__":
    sys.exit(main())
