import sys
sys.path.append("src")

import os
import random
import zlib
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from load_data import load_data
from elo_model import build_ratings
from predict_match import match_probabilities, scoreline_probabilities, expected_goals
from standings import compute_standings, latest_season, next_season_label
from simulate_season import run_monte_carlo, simulate_one_season_detailed, simulate_score, get_live_cuadrangular
from team_home_advantage import compute_team_home_adjustments
from altitude import altitude_boost
from teams import crest_url, full_name
from cuadrangular import GROUPS, SCHEDULE, remaining_games, group_table, simulate_rest, season_champion

# Palette: Colombian-flag yellow for the leader / highlights, blue as the
# default series colour, red for the away side. W/D/L form pills always carry
# their letter too, so they never rely on colour alone.
GOLD = "#f5c518"
BLUE = "#3b82f6"
RED = "#ef4444"
GREEN = "#22c55e"
MUTED = "#93a0b8"

st.set_page_config(page_title="Liga BetPlay Predictor", page_icon="⚽", layout="wide")

# ----------------------------------------------------------------- styling
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;700;800&family=Inter:wght@400;500;600;700&display=swap');
:root{--bg:#0a1020;--panel:#111a2e;--panel2:#16223b;--line:#24324f;--text:#e9eef8;--muted:#93a0b8;
--gold:#f5c518;--blue:#3b82f6;--red:#ef4444;--green:#22c55e;}
html, body, [class*="st-"], .stMarkdown {font-family:'Inter',system-ui,sans-serif;}
h1,h2,h3,.display{font-family:'Outfit','Inter',sans-serif !important;letter-spacing:-.01em;}
.block-container{padding-top:3rem;max-width:1280px;}
/* tabs */
.stTabs [role="tablist"]{gap:.35rem;justify-content:center;border-bottom:1px solid var(--line);flex-wrap:wrap;}
.stTabs [role="tab"]{background:var(--panel);border:1px solid var(--line);border-bottom:none;
  border-radius:10px 10px 0 0;padding:.55rem 1rem;font-weight:600;transition:all .15s;}
.stTabs [role="tab"]:hover{background:var(--panel2);color:var(--gold);}
.stTabs [aria-selected="true"]{background:linear-gradient(180deg,#1d2b4a,#16223b);color:var(--gold)!important;}
/* champion hero */
.champ{position:relative;overflow:hidden;border-radius:20px;padding:1.8rem 1.8rem 1.5rem;margin-bottom:1rem;text-align:center;
  background:radial-gradient(700px 260px at 50% -30%,rgba(245,197,24,.45),transparent 70%),
             radial-gradient(900px 300px at 100% 120%,rgba(59,130,246,.22),transparent 60%),linear-gradient(135deg,#1a1a0f,#0b1226);
  border:1px solid rgba(245,197,24,.6);box-shadow:0 0 40px rgba(245,197,24,.15);}
.champ .flag{position:absolute;left:0;top:0;bottom:0;width:8px;background:linear-gradient(180deg,#fcd116 0 50%,#003893 50% 75%,#ce1126 75%);}
.champ .ctag{font-family:'Outfit',sans-serif;font-weight:800;letter-spacing:.18em;color:var(--gold);font-size:.8rem;}
.champ .crestwrap{margin:.7rem auto .4rem;width:max-content;filter:drop-shadow(0 0 18px rgba(245,197,24,.55));animation:float 3s ease-in-out infinite;}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}
.champ h1{margin:.2rem 0 0;font-size:2.3rem;font-weight:800;color:var(--text);}
.champ h1 span{color:var(--gold);}
.champ .legs{display:flex;justify-content:center;gap:.6rem;flex-wrap:wrap;margin:.9rem 0 .3rem;}
.champ .leg{background:rgba(255,255,255,.05);border:1px solid var(--line);border-radius:999px;padding:.3rem .8rem;font-size:.85rem;display:flex;align-items:center;gap:.4rem;}
.champ .leg b{font-family:'Outfit',sans-serif;color:var(--gold);}
.champ p{margin:.35rem 0 0;color:var(--muted);font-size:.95rem;}
.champ .next{display:inline-block;margin-top:.8rem;padding:.35rem .9rem;border-radius:999px;background:rgba(59,130,246,.14);border:1px solid rgba(59,130,246,.4);color:#a9c8ff;font-size:.85rem;font-weight:600;}
.final.done .side.win b{color:var(--gold);}
.final.done .side.lose{opacity:.6;}
.final .score{white-space:nowrap;font-family:'Outfit',sans-serif;font-weight:800;font-size:1.6rem;color:var(--text);}
/* hero */
.hero{position:relative;overflow:hidden;border-radius:18px;padding:1.6rem 1.8rem 1.4rem;margin-bottom:1rem;
  background:radial-gradient(1200px 300px at 10% -40%,rgba(245,197,24,.25),transparent 60%),
             radial-gradient(900px 300px at 100% 120%,rgba(59,130,246,.25),transparent 60%),linear-gradient(135deg,#101a33,#0b1226);
  border:1px solid var(--line);}
.hero .flag{position:absolute;left:0;top:0;bottom:0;width:8px;background:linear-gradient(180deg,#fcd116 0 50%,#003893 50% 75%,#ce1126 75%);}
.hero h1{margin:0;font-size:2.1rem;font-weight:800;color:var(--text);}
.hero h1 span{color:var(--gold);}
.hero p{margin:.3rem 0 0;color:var(--muted);font-size:.95rem;}
.pill{display:inline-flex;align-items:center;gap:.35rem;background:rgba(34,197,94,.12);color:#7ee2a0;border:1px solid rgba(34,197,94,.35);
  padding:.15rem .6rem;border-radius:999px;font-size:.78rem;font-weight:600;margin-top:.6rem;}
.pill .dot{width:7px;height:7px;border-radius:50%;background:var(--green);animation:pulse 1.6s infinite;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(34,197,94,.6)}70%{box-shadow:0 0 0 8px rgba(34,197,94,0)}100%{box-shadow:0 0 0 0 rgba(34,197,94,0)}}
/* cards */
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:.8rem;margin:.2rem 0 1.1rem;}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:1rem 1.1rem;transition:transform .15s,border-color .15s,box-shadow .15s;}
.card:hover{transform:translateY(-2px);border-color:#3a4c75;box-shadow:0 10px 24px rgba(0,0,0,.35);}
.kpi .lbl{color:var(--muted);font-size:.75rem;text-transform:uppercase;letter-spacing:.08em;font-weight:600;}
.kpi .row{display:flex;align-items:center;gap:.6rem;margin-top:.45rem;}
.kpi .val{font-family:'Outfit',sans-serif;font-size:1.25rem;font-weight:700;color:var(--text);line-height:1.1;}
.kpi .sub{color:var(--muted);font-size:.8rem;}
.kpi .big{font-family:'Outfit',sans-serif;font-size:1.6rem;font-weight:800;color:var(--gold);margin-left:auto;}
.crest{object-fit:contain;filter:drop-shadow(0 2px 3px rgba(0,0,0,.45));vertical-align:middle;}
.section-title{font-family:'Outfit',sans-serif;font-size:1.35rem;font-weight:700;margin:1.2rem 0 .2rem;color:var(--text);}
.section-sub{color:var(--muted);font-size:.88rem;margin-bottom:.7rem;}
/* bracket */
.bracket{display:grid;grid-template-columns:1fr 300px 1fr;gap:1.2rem;align-items:center;}
@media (max-width:900px){.bracket{grid-template-columns:1fr;}}
.bgroup h4{margin:0 0 .6rem;font-family:'Outfit',sans-serif;font-size:1.05rem;color:var(--text);display:flex;justify-content:space-between;}
.bgroup h4 small{color:var(--muted);font-weight:500;font-size:.75rem;}
.bteam{display:flex;align-items:center;gap:.6rem;padding:.45rem .55rem;border-radius:10px;margin-bottom:.35rem;
  background:var(--panel2);border:1px solid transparent;position:relative;cursor:default;transition:all .15s;}
.bteam:hover{border-color:var(--gold);transform:translateX(3px);}
.bteam.lead{border-color:rgba(245,197,24,.55);background:linear-gradient(90deg,rgba(245,197,24,.14),var(--panel2));}
.bteam .nm{font-weight:600;font-size:.92rem;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.bteam .pts{font-family:'Outfit',sans-serif;font-weight:700;color:var(--muted);font-size:.85rem;width:44px;text-align:right;}
.bteam .pct{font-family:'Outfit',sans-serif;font-weight:700;width:52px;text-align:right;}
.bar{height:5px;border-radius:3px;background:#24324f;overflow:hidden;margin-top:3px;}
.bar>i{display:block;height:100%;border-radius:3px;}
.final{text-align:center;padding:1.2rem 1rem;border-radius:16px;border:1px solid rgba(245,197,24,.45);
  background:radial-gradient(300px 160px at 50% 0%,rgba(245,197,24,.22),transparent 70%),var(--panel);}
.final .trophy{font-size:2.4rem;line-height:1;}
.final .t{font-family:'Outfit',sans-serif;font-weight:800;letter-spacing:.12em;color:var(--gold);font-size:.85rem;margin:.3rem 0 .7rem;}
.final .vs{display:flex;align-items:center;justify-content:center;gap:.8rem;}
.final .vs .side{display:flex;flex-direction:column;align-items:center;gap:.3rem;width:100px;}
.final .vs .side b{font-size:.85rem;}
.final .vs .side span{color:var(--muted);font-size:.75rem;}
.final .x{font-family:'Outfit',sans-serif;color:var(--muted);font-weight:800;}
.final .note{color:var(--muted);font-size:.75rem;margin-top:.8rem;}
/* group tables */
table.gt{width:100%;border-collapse:separate;border-spacing:0 4px;font-size:.88rem;}
table.gt th{color:var(--muted);font-weight:600;font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;text-align:center;padding:.2rem .3rem;}
table.gt th:nth-child(2){text-align:left;}
table.gt td{background:var(--panel2);padding:.45rem .35rem;text-align:center;}
table.gt tr td:first-child{border-radius:9px 0 0 9px;font-family:'Outfit',sans-serif;font-weight:700;color:var(--muted);width:26px;}
table.gt tr td:last-child{border-radius:0 9px 9px 0;}
table.gt td.tm{text-align:left;font-weight:600;white-space:nowrap;}
table.gt td.pts{font-family:'Outfit',sans-serif;font-weight:800;font-size:1rem;color:var(--text);}
table.gt tr.lead td{background:rgba(245,197,24,.12);}
table.gt tr.lead td:first-child{color:var(--gold);box-shadow:inset 3px 0 0 var(--gold);}
table.gt tr.q td:first-child{box-shadow:inset 3px 0 0 var(--green);}
table.gt tr:hover td{background:#1c2a48;}
.seed{color:var(--gold);font-size:.8rem;cursor:help;margin-left:.25rem;}
.form{display:inline-flex;gap:3px;}
.form b{width:18px;height:18px;border-radius:5px;font-size:.66rem;display:inline-flex;align-items:center;justify-content:center;color:#0a1020;}
.form .W{background:var(--green);} .form .D{background:#a3aec4;} .form .L{background:var(--red);color:white;}
/* match cards */
.matches{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:.75rem;}
.match .meta{display:flex;justify-content:space-between;color:var(--muted);font-size:.74rem;margin-bottom:.55rem;}
.match .meta b{color:var(--gold);font-weight:700;}
.match .teams{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:.4rem;}
.match .tside{display:flex;flex-direction:column;align-items:center;gap:.25rem;text-align:center;font-weight:600;font-size:.86rem;}
.match .score{font-family:'Outfit',sans-serif;font-size:1.5rem;font-weight:800;color:var(--text);padding:0 .4rem;}
.match .score.vs{font-size:.9rem;color:var(--muted);}
.pbar{display:flex;height:22px;border-radius:7px;overflow:hidden;margin-top:.7rem;font-size:.72rem;font-weight:700;}
.pbar div{display:flex;align-items:center;justify-content:center;color:white;min-width:0;transition:filter .15s;}
.pbar div:hover{filter:brightness(1.2);}
.plegend{display:flex;justify-content:space-between;color:var(--muted);font-size:.7rem;margin-top:.25rem;}
.played{opacity:.92;}
.tag{font-size:.68rem;padding:.08rem .45rem;border-radius:6px;background:#24324f;color:var(--muted);font-weight:600;}
.tag.win{background:rgba(34,197,94,.15);color:#7ee2a0;}
/* face-off */
.faceoff{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:1rem;text-align:center;}
.faceoff .side{display:flex;flex-direction:column;align-items:center;gap:.35rem;}
.faceoff .side .n{font-family:'Outfit',sans-serif;font-weight:700;font-size:1.15rem;}
.faceoff .side .e{color:var(--muted);font-size:.8rem;}
.faceoff .mid{font-family:'Outfit',sans-serif;font-weight:800;font-size:1.4rem;color:var(--muted);}
.champ{text-align:center;padding:1.4rem;border-radius:16px;margin-top:1rem;border:1px solid var(--gold);
  background:radial-gradient(400px 180px at 50% 0%,rgba(245,197,24,.3),transparent 70%),var(--panel);}
.champ .n{font-family:'Outfit',sans-serif;font-weight:800;font-size:1.7rem;color:var(--gold);margin-top:.4rem;}
.foot{color:var(--muted);font-size:.78rem;text-align:center;margin:2rem 0 .5rem;}
.foot a{color:var(--gold);}
</style>
""")


def crest(team, size=28):
    return (f'<img class="crest" src="{crest_url(team)}" width="{size}" height="{size}" '
            f'alt="{escape(team)} crest" title="{escape(full_name(team))}">')


def form_pills(results):
    return '<span class="form">' + "".join(f'<b class="{r}" title="{ {"W": "Win", "D": "Draw", "L": "Loss"}[r] }">{r}</b>' for r in results) + "</span>"


def prob_bar(hw, d, aw, home, away):
    segs = [(hw, BLUE, f"{home} win"), (d, "#64748b", "Draw"), (aw, RED, f"{away} win")]
    inner = "".join(
        f'<div style="width:{p*100:.1f}%;background:{c}" title="{escape(lbl)}: {p*100:.1f}%">{f"{p*100:.0f}%" if p > .12 else ""}</div>'
        for p, c, lbl in segs)
    return f'<div class="pbar">{inner}</div><div class="plegend"><span>{escape(home)}</span><span>Draw</span><span>{escape(away)}</span></div>'


def bar(pct, color):
    return f'<div class="bar"><i style="width:{min(pct, 100):.1f}%;background:{color}"></i></div>'


# ----------------------------------------------------------------- data + model
data_path = "data/matches.csv"
mtime = os.path.getmtime(data_path)


@st.cache_data
def get_data(file_mtime):
    return load_data(data_path)


@st.cache_data
def get_model(file_mtime):
    played, _ = get_data(file_mtime)
    history = []
    ratings = build_ratings(played, history=history)
    hist = pd.DataFrame(history, columns=["date", "season", "team", "rating"])
    return ratings, compute_team_home_adjustments(played), hist


@st.cache_data(show_spinner=False)
def get_championship_probabilities(file_mtime):
    played, upcoming = get_data(file_mtime)
    ratings, _, _ = get_model(file_mtime)
    return run_monte_carlo(played, upcoming, ratings, CURRENT_SEASON)


@st.cache_data(show_spinner=False)
def get_live_odds(file_mtime, fixed_items=()):
    played, upcoming = get_data(file_mtime)
    ratings, home_adj, _ = get_model(file_mtime)
    live = get_live_cuadrangular(played, upcoming, CURRENT_SEASON)
    return simulate_rest(live, ratings, home_adj, fixed=dict(fixed_items), n=40000)


played, upcoming = get_data(mtime)
# The current season is whatever the latest result belongs to, so the app
# rolls over to the new season by itself once its first game is in the data.
CURRENT_SEASON = latest_season(played)
champ = season_champion(played, CURRENT_SEASON)  # None until both legs of the final are in
ratings, home_adjustments, rating_history = get_model(mtime)
live = get_live_cuadrangular(played, upcoming, CURRENT_SEASON)
season_teams = sorted(set(played.loc[played["season"] == CURRENT_SEASON, "home_team"])
                      | set(played.loc[played["season"] == CURRENT_SEASON, "away_team"]))

with st.spinner("Simulating the rest of the season 100,000 times..."):
    probabilities = get_championship_probabilities(mtime)
title_pct = dict(zip(probabilities["team"], probabilities["title_probability_%"]))

# ----------------------------------------------------------------- hero + KPIs
last_game = played["date"].max().strftime("%b %d, %Y")
stage_txt = "Cuadrangulares semifinal groups in progress" if live else "Regular season in progress"


def leg_txt(leg):
    h, a, hg, ag = leg
    return f'<span class="leg">{crest(h, 20)}{escape(h)} <b>{hg}–{ag}</b> {escape(a)}{crest(a, 20)}</span>'


if champ:
    c, r = champ["champion"], champ["runner_up"]
    agg = champ["aggregate"]
    how = (f"{agg[c]}–{agg[r]} on aggregate, won on penalties" if champ["penalties"]
           else f"{agg[c]}–{agg[r]} on aggregate")
    nxt_season = next_season_label(CURRENT_SEASON)
    nxt_txt = "next season" if nxt_season == "next season" else f"the {nxt_season} season"
    st.html(f"""
<div class="champ"><div class="flag"></div>
  <div class="ctag">🏆 LIGA BETPLAY {escape(CURRENT_SEASON)} · CHAMPIONS 🏆</div>
  <div class="crestwrap">{crest(c, 110)}</div>
  <h1><span>{escape(full_name(c))}</span> are the champions of the league!</h1>
  <p>They beat {escape(full_name(r))} in the final, {how}.</p>
  <div class="legs">{"".join(leg_txt(l) for l in champ["legs"])}</div>
  <div class="next">⏳ The season is over. New predictions begin when {nxt_txt} kicks off.</div>
</div>""")
    if not st.session_state.get("celebrated"):
        st.session_state["celebrated"] = True
        st.balloons()
else:
    st.html(f"""
<div class="hero"><div class="flag"></div>
  <h1>⚽ Liga BetPlay <span>{CURRENT_SEASON}</span> Predictor</h1>
  <p>Elo ratings + a Poisson goals model, simulated 100,000 times to estimate who lifts the trophy. {stage_txt}.</p>
  <span class="pill"><span class="dot"></span>Auto-updated daily from ESPN · latest result {last_game}</span>
</div>""")

leader = probabilities.iloc[0]
if champ:
    c, r = champ["champion"], champ["runner_up"]
    agg = champ["aggregate"]
    kpis = [f"""<div class="card kpi"><div class="lbl">Champion</div><div class="row">{crest(c, 40)}
      <div><div class="val">{escape(full_name(c))}</div><div class="sub">{CURRENT_SEASON} title</div></div><div class="big">🏆</div></div></div>""",
            f"""<div class="card kpi"><div class="lbl">Runner-up</div><div class="row">{crest(r, 40)}
      <div><div class="val">{escape(full_name(r))}</div><div class="sub">lost the final</div></div></div></div>""",
            f"""<div class="card kpi"><div class="lbl">Final</div><div class="row">{crest(c, 32)}<span class="x" style="color:var(--gold);font-weight:800;font-family:Outfit,sans-serif;font-size:1.3rem;white-space:nowrap">{agg[c]}–{agg[r]}</span>{crest(r, 32)}
      <div><div class="sub">{"aggregate · won on penalties" if champ["penalties"] else "aggregate over two legs"}</div></div></div></div>""",
            f"""<div class="card kpi"><div class="lbl">Next season</div><div class="row"><div class="big" style="margin-left:0">⏳</div>
      <div><div class="val" style="font-size:1rem">{escape(next_season_label(CURRENT_SEASON))}</div><div class="sub">predictions return at kick-off</div></div></div></div>"""]
    st.html('<div class="kpis">' + "".join(kpis) + "</div>")
kpis = [f"""<div class="card kpi"><div class="lbl">Title favourite</div><div class="row">{crest(leader['team'], 40)}
  <div><div class="val">{escape(full_name(leader['team']))}</div><div class="sub">to win the {CURRENT_SEASON} title</div></div>
  <div class="big">{leader['title_probability_%']:.0f}%</div></div></div>"""]
if live:
    for stage in GROUPS:
        t = group_table(live[stage]).iloc[0]
        kpis.append(f"""<div class="card kpi"><div class="lbl">Group {stage[-1]} leader</div><div class="row">{crest(t['team'], 40)}
          <div><div class="val">{escape(t['team'])}</div><div class="sub">{t['Pts']} pts · DG {t['DG']:+d} · {t['PJ']} played</div></div></div></div>""")
    nxt = [g for st_ in GROUPS for g in remaining_games(live[st_])]
    nxt = sorted(nxt, key=lambda g: list(SCHEDULE).index(g) if g in SCHEDULE else 99)
    if nxt:
        h, a = nxt[0]
        when = SCHEDULE.get((h, a), ("", "Date TBC", ""))[1]
        kpis.append(f"""<div class="card kpi"><div class="lbl">Next match</div><div class="row">{crest(h, 32)}<span class="x" style="color:var(--muted);font-weight:800">vs</span>{crest(a, 32)}
          <div><div class="val" style="font-size:1rem">{escape(h)} – {escape(a)}</div><div class="sub">{escape(when)}</div></div></div></div>""")
if not champ:
    st.html('<div class="kpis">' + "".join(kpis) + "</div>")

tabs = st.tabs(["🏟️ Cuadrangulares", "🏆 Title odds", "🔮 Match predictor", "📈 Elo ratings", "🎲 Simulate a season", "📋 Standings"])

# ================================================================= CUADRANGULARES
with tabs[0]:
    if not live:
        st.info("The cuadrangular groups aren't set yet. They appear here as soon as the first group game is in the data.")
    else:
        odds = get_live_odds(mtime)
        final_pct = dict(zip(odds["team"], odds["final_%"]))

        # ---- bracket overview
        def bracket_group(stage):
            tbl = group_table(live[stage])
            ranked = tbl["team"].tolist()  # same order as the real group table
            fav = max(ranked, key=lambda t: final_pct[t])  # most likely to reach the final
            pts = dict(zip(tbl["team"], tbl["Pts"]))
            rows = []
            for i, t in enumerate(ranked):
                p = final_pct[t]
                hot = t == fav
                tip = f"{full_name(t)}: {pts[t]} pts now · {p:.1f}% to win the group · {title_pct.get(t, 0):.1f}% to win the title"
                rows.append(f"""<div class="bteam {'lead' if i == 0 else ''}" title="{escape(tip)}">{crest(t, 30)}
                  <div style="flex:1;min-width:0"><div class="nm">{escape(t)}{' <span class="seed" title="Seed: wins ties on points (punto invisible)">★</span>' if t == live[stage]['teams'][0] else ''}</div>
                  {bar(p, GOLD if hot else BLUE)}</div><div class="pts">{pts[t]} pts</div><div class="pct" style="color:{GOLD if hot else 'var(--text)'}">{p:.0f}%</div></div>""")
            return f'<div class="bgroup card"><h4>Group {stage[-1]}<small>points · chance to reach the final</small></h4>{"".join(rows)}</div>'

        fa = max(live["group_A"]["teams"], key=lambda t: final_pct[t])
        fb = max(live["group_B"]["teams"], key=lambda t: final_pct[t])
        final_html = f"""<div class="final"><div class="trophy">🏆</div><div class="t">GRAN FINAL · 2 LEGS</div>
          <div class="vs"><div class="side">{crest(fa, 58)}<b>{escape(fa)}</b><span>{title_pct.get(fa, 0):.0f}% title</span></div>
          <div class="x">VS</div>
          <div class="side">{crest(fb, 58)}<b>{escape(fb)}</b><span>{title_pct.get(fb, 0):.0f}% title</span></div></div>
          <div class="note">Most likely final today. Group winners meet home and away; the bars show each team's chance to get there.</div></div>"""
        if champ:
            c, r = champ["champion"], champ["runner_up"]
            agg = champ["aggregate"]
            legs_html = "".join(f'<div class="note" style="margin-top:.25rem">{escape(h)} {hg}–{ag} {escape(a)}</div>' for h, a, hg, ag in champ["legs"])
            final_html = f"""<div class="final done"><div class="trophy">🏆</div><div class="t">GRAN FINAL · FULL TIME</div>
              <div class="vs"><div class="side win">{crest(c, 58)}<b>{escape(c)}</b><span>Champions</span></div>
              <div class="score">{agg[c]}–{agg[r]}</div>
              <div class="side lose">{crest(r, 58)}<b>{escape(r)}</b><span>Runner-up</span></div></div>
              {legs_html}<div class="note">{"Level on aggregate: " + escape(c) + " won on penalties." if champ["penalties"] else "Aggregate over two legs."}</div></div>"""

        st.html('<div class="section-title">The road to the final</div>'
                + ('<div class="section-sub">Final group tables and the result of the final.</div>' if champ else
                '<div class="section-sub">Teams are in table order. The % is each team’s chance to win the group and reach the final, so a team with a game in hand or an easier last match can be more likely than the team above it. Hover for title odds.</div>')
                + f'<div class="bracket">{bracket_group("group_A")}{final_html}{bracket_group("group_B")}</div>')

        # ---- group tables
        st.html('<div class="section-title">Group tables</div><div class="section-sub">★ = group seed, who wins ties on points (the "punto invisible" from finishing 1st or 2nd in the regular season). Only the group winner reaches the final.</div>')

        def table_html(stage, extra=()):
            tbl = group_table(live[stage], extra)
            body = ""
            for i, r in enumerate(tbl.itertuples(), 1):
                seed = ' <span class="seed" title="Seed: wins ties on points">★</span>' if r.seed else ""
                body += (f'<tr class="{"lead" if i == 1 else ""}"><td>{i}</td><td class="tm">{crest(r.team, 24)} {escape(r.team)}{seed}</td>'
                         f'<td>{r.PJ}</td><td>{r.G}</td><td>{r.E}</td><td>{r.P}</td><td>{r.GF}:{r.GC}</td><td>{r.DG:+d}</td>'
                         f'<td class="pts">{r.Pts}</td><td>{form_pills(r.form)}</td></tr>')
            return (f'<div class="card"><h4 style="margin:0 0 .4rem;font-family:Outfit,sans-serif">Group {stage[-1]}</h4><table class="gt"><thead><tr><th>#</th><th>Team</th>'
                    '<th title="Played">PJ</th><th title="Won">G</th><th title="Drawn">E</th><th title="Lost">P</th><th title="Goals for:against">Goals</th>'
                    f'<th title="Goal difference">DG</th><th>Pts</th><th>Form</th></tr></thead><tbody>{body}</tbody></table></div>')

        c1, c2 = st.columns(2)
        c1.html(table_html("group_A"))
        c2.html(table_html("group_B"))

        # ---- fixtures & results
        st.html('<div class="section-title">Matches</div>')
        view = st.segmented_control("Show", ["Still to play", "Results"], default="Results" if champ or not any(remaining_games(live[s_]) for s_ in GROUPS) else "Still to play", key="mview", label_visibility="collapsed")
        cards = []
        if view == "Results":
            for stage in GROUPS:
                for h, a, hg, ag in reversed(live[stage]["played"]):
                    row = played[(played["home_team"] == h) & (played["away_team"] == a) & (played["phase_type"] == "cuadrangular")].iloc[-1]
                    cards.append((row["date"], f"""<div class="card match played"><div class="meta"><span><b>Group {stage[-1]}</b> · {row['date']:%a %d %b}</span><span class="tag win">FT</span></div>
                      <div class="teams"><div class="tside">{crest(h, 44)}{escape(h)}</div><div class="score">{hg} – {ag}</div><div class="tside">{crest(a, 44)}{escape(a)}</div></div></div>"""))
            finals = played[(played["season"] == CURRENT_SEASON) & (played["stage"] == "final")]
            for i, row in enumerate(finals.sort_values("date").itertuples(), 1):
                pw = row.penalty_winner if isinstance(getattr(row, "penalty_winner", None), str) else ""
                tag = f"{escape(pw)} on pens" if pw else "FT"
                cards.append((row.date, f"""<div class="card match played" style="border-color:rgba(245,197,24,.5)"><div class="meta"><span><b>🏆 Final · leg {i}</b> · {row.date:%a %d %b}</span><span class="tag win">{tag}</span></div>
                  <div class="teams"><div class="tside">{crest(row.home_team, 44)}{escape(row.home_team)}</div><div class="score">{int(row.home_goals)} – {int(row.away_goals)}</div><div class="tside">{crest(row.away_team, 44)}{escape(row.away_team)}</div></div></div>"""))
            cards = [c for _, c in sorted(cards, key=lambda x: x[0], reverse=True)]
        else:
            order_ = list(SCHEDULE)
            todo = sorted(((stage, g) for stage in GROUPS for g in remaining_games(live[stage])),
                          key=lambda x: order_.index(x[1]) if x[1] in order_ else 99)
            for stage, (h, a) in todo:
                if True:
                    hw, d, aw = match_probabilities(ratings[h], ratings[a], h, a, home_adjustments.get(h, 0))
                    fecha, when, venue = SCHEDULE.get((h, a), ("", "Date TBC", ""))
                    cards.append(f"""<div class="card match"><div class="meta"><span><b>Group {stage[-1]}</b> · {escape(fecha)}</span><span>{escape(when)}</span></div>
                      <div class="teams"><div class="tside">{crest(h, 44)}{escape(h)}</div><div class="score vs">VS</div><div class="tside">{crest(a, 44)}{escape(a)}</div></div>
                      {prob_bar(hw, d, aw, h, a)}<div class="plegend" style="justify-content:center;margin-top:.35rem">📍 {escape(venue) or 'Venue TBC'}</div></div>""")
        st.html('<div class="matches">' + "".join(cards) + "</div>" if cards else
                '<div class="section-sub">No group games left to play. Switch to Results to see them all.</div>')

        # ---- what-if simulator
        if any(remaining_games(live[s_]) for s_ in GROUPS):  # nothing to pick once the groups are over
            st.html('<div class="section-title">🔮 What if…?</div><div class="section-sub">Pick results for the games still to play and see how the groups and the title odds change. Anything left on 🎲 is simulated by the model.</div>')
            HOME_SCORES = ["1-0", "2-0", "2-1", "3-0", "3-1", "3-2", "4-0", "4-1"]
            DRAW_SCORES = ["0-0", "1-1", "2-2", "3-3"]
            fixed = {}
            pending = sorted(((stage, g) for stage in GROUPS for g in remaining_games(live[stage])),
                             key=lambda x: list(SCHEDULE).index(x[1]) if x[1] in SCHEDULE else 99)
            cols = st.columns(2)
            for i, (stage, (h, a)) in enumerate(pending):
                with cols[i % 2].container(border=True):
                    fecha = SCHEDULE.get((h, a), ("",))[0]
                    st.markdown(f"**Group {stage[-1]}** · {fecha} &nbsp; {h} vs {a}")
                    pick = st.segmented_control("Result", ["🎲", f"{h} win", "Draw", f"{a} win"], default="🎲",
                                                key=f"pick_{h}_{a}", label_visibility="collapsed")
                    if pick and pick != "🎲":
                        if pick == "Draw":
                            options = DRAW_SCORES
                        elif pick.startswith(h):
                            options = HOME_SCORES
                        else:
                            options = ["-".join(reversed(s.split("-"))) for s in HOME_SCORES]
                        score = st.select_slider("Score", options=options, key=f"score_{h}_{a}_{pick}", label_visibility="collapsed")
                        hg, ag = map(int, score.split("-"))
                        fixed[(h, a)] = (hg, ag)

            if fixed:
                new = get_live_odds(mtime, tuple(sorted(fixed.items())))
                extra = {stage: [(h, a, hg, ag) for (h, a), (hg, ag) in fixed.items() if h in live[stage]["teams"]] for stage in GROUPS}
                c1, c2 = st.columns(2)
                c1.html(table_html("group_A", extra["group_A"]))
                c2.html(table_html("group_B", extra["group_B"]))
                cmp = odds.merge(new, on=["team", "group"], suffixes=("_now", "_new"))
                cmp["Δ final"] = cmp["final_%_new"] - cmp["final_%_now"]
                cmp = cmp.sort_values(["group", "final_%_new"], ascending=[True, False])
                cmp["Crest"] = cmp["team"].map(crest_url)
                st.dataframe(
                    cmp[["Crest", "team", "group", "final_%_now", "final_%_new", "Δ final", "title_%_now", "title_%_new"]],
                    hide_index=True, width="stretch",
                    column_config={
                        "Crest": st.column_config.ImageColumn("", width="small"),
                        "team": "Team", "group": "Group",
                        "final_%_now": st.column_config.ProgressColumn("Reach final now", format="%.0f%%", min_value=0, max_value=100),
                        "final_%_new": st.column_config.ProgressColumn("Reach final with your picks", format="%.0f%%", min_value=0, max_value=100),
                        "Δ final": st.column_config.NumberColumn("Change", format="%+.0f pp"),
                        "title_%_now": st.column_config.NumberColumn("Title now", format="%.1f%%"),
                        "title_%_new": st.column_config.NumberColumn("Title with your picks", format="%.1f%%"),
                    },
                )
            else:
                st.caption("Pick at least one result above to see the updated tables.")

# ================================================================= TITLE ODDS
with tabs[1]:
    if champ:
        st.html(f'<div class="section-title">{escape(full_name(champ["champion"]))} won the {CURRENT_SEASON} title</div>'
                f'<div class="section-sub">The season is over, so the odds are settled. New title odds appear when {escape(next_season_label(CURRENT_SEASON))} kicks off.</div>')
    else:
        st.html(f'<div class="section-title">Who wins the {CURRENT_SEASON} title?</div>'
                '<div class="section-sub">Share of 100,000 simulated seasons each team won. Hover a bar for details.</div>')
    df = probabilities[probabilities["title_probability_%"] > 0].copy()
    df["crest"] = df["team"].map(crest_url)
    df["name"] = df["team"].map(full_name)
    df["is_leader"] = df["team"] == leader["team"]
    if live:
        df = df.merge(get_live_odds(mtime)[["team", "final_%"]], on="team", how="left")
    df["label"] = df["title_probability_%"].map(lambda v: f"{v:.1f}%")
    tooltip = [alt.Tooltip("name:N", title="Team"), alt.Tooltip("title_probability_%:Q", title="Title chance (%)", format=".1f")]
    if live:
        tooltip.append(alt.Tooltip("final_%:Q", title="Reach final (%)", format=".1f"))
    hover = alt.selection_point(on="pointerover", fields=["team"], empty=False)
    order = df.sort_values("title_probability_%", ascending=False)["team"].tolist()
    base = alt.Chart(df).encode(y=alt.Y("team:N", sort=order, title=None, axis=alt.Axis(labelFontSize=13, labelPadding=40)))
    bars = base.mark_bar(cornerRadiusEnd=6, height=26).encode(
        x=alt.X("title_probability_%:Q", title="Title probability (%)", scale=alt.Scale(domain=[0, max(df["title_probability_%"]) * 1.18])),
        color=alt.condition(alt.datum.is_leader, alt.value(GOLD), alt.value(BLUE)),
        opacity=alt.condition(hover, alt.value(1), alt.value(0.82)),
        tooltip=tooltip,
    ).add_params(hover)
    imgs = base.mark_image(width=28, height=28, xOffset=-22).encode(x=alt.datum(0), url="crest:N", tooltip=tooltip)
    labels = base.mark_text(align="left", dx=6, fontSize=13, fontWeight="bold", color="#e9eef8").encode(x="title_probability_%:Q", text="label:N")
    st.altair_chart((bars + imgs + labels).properties(height=alt.Step(42)), width="stretch")

    if live:
        st.html('<div class="section-title">Reach the final vs. win it</div><div class="section-sub">Getting to the final is half the job: the gap between the bars is the chance of losing the final once there.</div>')
        long = df.melt(id_vars=["team", "name"], value_vars=["final_%", "title_probability_%"], var_name="what", value_name="pct")
        long["what"] = long["what"].map({"final_%": "Reach the final", "title_probability_%": "Win the title"})
        ch = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("team:N", sort=alt.EncodingSortField("pct", op="max", order="descending"), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="what:N",
            y=alt.Y("pct:Q", title="%"),
            color=alt.Color("what:N", scale=alt.Scale(range=[BLUE, GOLD]), legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("name:N", title="Team"), alt.Tooltip("what:N", title=" "), alt.Tooltip("pct:Q", title="%", format=".1f")],
        ).properties(height=320)
        st.altair_chart(ch, width="stretch")

# ================================================================= MATCH PREDICTOR
with tabs[2]:
    st.html('<div class="section-title">Head-to-head predictor</div><div class="section-sub">Pick any two teams to see the model\'s odds and the most likely scorelines.</div>')
    default_home = live["group_A"]["teams"][1] if live else season_teams[0]
    default_away = live["group_A"]["teams"][0] if live else season_teams[1]
    c1, c2 = st.columns(2)
    home = c1.selectbox("🏠 Home team", season_teams, index=season_teams.index(default_home), format_func=full_name)
    away_opts = [t for t in season_teams if t != home]
    away = c2.selectbox("✈️ Away team", away_opts, index=away_opts.index(default_away) if default_away in away_opts else 0, format_func=full_name)

    hw, d, aw = match_probabilities(ratings[home], ratings[away], home, away, home_adjustments.get(home, 0))
    hxg, axg = expected_goals(ratings[home], ratings[away], home, away, home_adjustments.get(home, 0))
    alt_boost = altitude_boost(home, away)
    st.html(f"""<div class="card" style="margin-top:.6rem"><div class="faceoff">
      <div class="side">{crest(home, 84)}<div class="n">{escape(full_name(home))}</div><div class="e">Elo {ratings[home]:.0f} · xG {hxg:.2f}</div></div>
      <div class="mid">VS</div>
      <div class="side">{crest(away, 84)}<div class="n">{escape(full_name(away))}</div><div class="e">Elo {ratings[away]:.0f} · xG {axg:.2f}</div></div></div>
      {prob_bar(hw, d, aw, home, away)}
      <div class="plegend" style="justify-content:center;margin-top:.5rem">Home advantage included{f" · +{alt_boost:.0f} Elo altitude boost for {escape(home)}" if alt_boost > 0.5 else ""}</div></div>""")

    grid = scoreline_probabilities(ratings[home], ratings[away], home, away, home_adjustments.get(home, 0))
    gdf = pd.DataFrame([(h, a, p * 100) for (h, a), p in grid.items() if h <= 5 and a <= 5], columns=["home_goals", "away_goals", "pct"])
    gdf["cell"] = gdf["pct"].map(lambda v: f"{v:.0f}%" if v >= 0.5 else "")
    gdf["score"] = gdf["home_goals"].astype(str) + " – " + gdf["away_goals"].astype(str)
    gdf["outcome"] = np.where(gdf.home_goals > gdf.away_goals, f"{home} win", np.where(gdf.home_goals < gdf.away_goals, f"{away} win", "Draw"))
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Scoreline probabilities** · hover a cell")
        heat = alt.Chart(gdf).encode(
            x=alt.X("away_goals:O", title=f"{away} goals", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("home_goals:O", title=f"{home} goals", sort="descending"),
        )
        rect = heat.mark_rect(cornerRadius=4, stroke="#0a1020", strokeWidth=2).encode(
            color=alt.Color("pct:Q", scale=alt.Scale(range=["#16223b", "#3b5b9a", GOLD]), legend=None),
            tooltip=[alt.Tooltip("score:N", title="Score"), alt.Tooltip("outcome:N", title="Result"), alt.Tooltip("pct:Q", title="Chance (%)", format=".1f")],
        )
        txt = heat.mark_text(fontSize=12, fontWeight="bold").encode(
            text="cell:N",
            color=alt.condition(alt.datum.pct > 9, alt.value("#0a1020"), alt.value("#e9eef8")),
        )
        st.altair_chart((rect + txt).properties(height=340), width="stretch")
    with c2:
        st.markdown("**Most likely scores**")
        top = gdf.sort_values("pct", ascending=False).head(6)
        st.dataframe(top[["score", "outcome", "pct"]], hide_index=True, width="stretch",
                     column_config={"score": "Score", "outcome": "Result",
                                    "pct": st.column_config.ProgressColumn("Chance", format="%.1f%%", min_value=0, max_value=float(top["pct"].max()))})
        if st.button("🎲 Roll a random result", width="stretch"):
            np.random.seed(random.randrange(2**32))
            sh, sa = simulate_score(home, away, ratings)
            st.html(f'<div class="card" style="text-align:center"><div class="faceoff"><div class="side">{crest(home, 40)}</div>'
                    f'<div class="mid" style="color:var(--text);font-size:2rem">{sh} – {sa}</div><div class="side">{crest(away, 40)}</div></div></div>')

    if len(upcoming):
        st.html('<div class="section-title">Other scheduled fixtures</div>')
        rows = []
        for _, r in upcoming.iterrows():
            h, a = r["home_team"], r["away_team"]
            if h in ratings and a in ratings:
                p = match_probabilities(ratings[h], ratings[a], h, a, home_adjustments.get(h, 0))
                rows.append(f'<div class="card match"><div class="meta"><span>{r["date"]:%a %d %b}</span></div><div class="teams"><div class="tside">{crest(h, 40)}{escape(h)}</div>'
                            f'<div class="score vs">VS</div><div class="tside">{crest(a, 40)}{escape(a)}</div></div>{prob_bar(*p, h, a)}</div>')
        st.html('<div class="matches">' + "".join(rows) + "</div>")

# ================================================================= ELO
with tabs[3]:
    st.html('<div class="section-title">Team strength (Elo)</div><div class="section-sub">1500 is average. Every result moves the two teams\' ratings, more for a bigger margin.</div>')
    edf = pd.DataFrame([(t, ratings[t]) for t in season_teams], columns=["team", "rating"])
    edf["crest"] = edf["team"].map(crest_url)
    edf["name"] = edf["team"].map(full_name)
    edf["rank"] = edf["rating"].rank(ascending=False).astype(int)
    edf["in_cuad"] = edf["team"].isin(live["group_A"]["teams"] + live["group_B"]["teams"]) if live else False
    edf["label"] = edf["rating"].round().astype(int).astype(str)
    lo = edf["rating"].min() - 40
    eorder = edf.sort_values("rating", ascending=False)["team"].tolist()
    ebase = alt.Chart(edf).encode(y=alt.Y("team:N", sort=eorder, title=None, axis=alt.Axis(labelFontSize=12, labelPadding=36)))
    etip = [alt.Tooltip("name:N", title="Team"), alt.Tooltip("rank:Q", title="Rank"), alt.Tooltip("rating:Q", title="Elo", format=".0f")]
    ebars = ebase.mark_bar(cornerRadiusEnd=5, height=20).encode(
        x=alt.X("rating:Q", title="Elo rating", scale=alt.Scale(domain=[lo, edf["rating"].max() + 30], zero=False)),
        x2=alt.datum(lo),
        color=alt.condition(alt.datum.in_cuad, alt.value(GOLD), alt.value(BLUE)),
        tooltip=etip)
    eimg = ebase.mark_image(width=24, height=24, xOffset=-18).encode(x=alt.datum(lo), url="crest:N", tooltip=etip)
    etxt = ebase.mark_text(align="left", dx=5, color="#e9eef8", fontWeight="bold").encode(x="rating:Q", text="label:N")
    st.altair_chart((ebars + eimg + etxt).properties(height=alt.Step(32)), width="stretch")
    if live:
        st.caption("Gold = still alive in the cuadrangulares.")

    st.html('<div class="section-title">Ratings over time</div><div class="section-sub">Pick teams to compare. Drag across the lower chart to zoom into a period, hover the lines for exact values.</div>')
    default_lines = (live["group_A"]["teams"][:2] + live["group_B"]["teams"][:2]) if live else season_teams[:4]
    c1, c2 = st.columns([3, 1])
    picks = c1.multiselect("Teams", sorted(rating_history["team"].unique()), default=default_lines, format_func=full_name, max_selections=8)
    years = sorted(rating_history["date"].dt.year.unique())
    since = c2.select_slider("Since", options=years, value=max(years[0], years[-1] - 3))
    if picks:
        h = rating_history[rating_history["team"].isin(picks) & (rating_history["date"].dt.year >= since)].copy()
        h = h.groupby(["team", pd.Grouper(key="date", freq="W")])["rating"].last().reset_index()
        h["name"] = h["team"].map(full_name)
        colors = [GOLD, BLUE, RED, GREEN, "#a78bfa", "#22d3ee", "#fb923c", "#f472b6"][:len(picks)]
        brush = alt.selection_interval(encodings=["x"])
        nearest = alt.selection_point(nearest=True, on="pointerover", fields=["date"], empty=False)
        color = alt.Color("team:N", scale=alt.Scale(domain=picks, range=colors), legend=alt.Legend(orient="top", title=None))
        upper_base = alt.Chart(h).encode(x=alt.X("date:T", title=None, scale=alt.Scale(domain=brush)), y=alt.Y("rating:Q", title="Elo", scale=alt.Scale(zero=False)), color=color)
        lines = upper_base.mark_line(strokeWidth=2.5, interpolate="monotone")
        pts = upper_base.mark_circle(size=60).encode(
            opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("name:N", title="Team"), alt.Tooltip("date:T", title="Week of"), alt.Tooltip("rating:Q", title="Elo", format=".0f")],
        ).add_params(nearest)
        rule = alt.Chart(h).mark_rule(color=MUTED).encode(x="date:T").transform_filter(nearest)
        upper = (lines + pts + rule).properties(height=340)
        lower = alt.Chart(h).mark_line(opacity=.7, interpolate="monotone").encode(
            x=alt.X("date:T", title=None), y=alt.Y("rating:Q", title=None, axis=None, stack=None, scale=alt.Scale(zero=False)), color=color
        ).properties(height=60).add_params(brush)
        st.altair_chart(alt.vconcat(upper, lower), width="stretch")

# ================================================================= SIMULATE
with tabs[4]:
    st.html('<div class="section-title">Play out the rest of the season once</div>'
            '<div class="section-sub">Each click is one random, equally plausible way the season could end, using the real results so far.</div>')
    if st.button("🎲 Simulate the rest of the season", type="primary"):
        result = simulate_one_season_detailed(played, upcoming, ratings, CURRENT_SEASON, seed=random.randrange(2**31))

        def sim_group(rows, winner, label):
            body = "".join(
                f'<tr class="{"lead" if r["team"] == winner else ""}"><td>{i}</td><td class="tm">{crest(r["team"], 24)} {escape(r["team"])}</td>'
                f'<td>{r["goal_diff"]:+d}</td><td class="pts">{r["points"]}</td></tr>' for i, r in enumerate(rows, 1))
            return (f'<div class="card"><h4 style="margin:0 0 .4rem;font-family:Outfit,sans-serif">{label}</h4><table class="gt"><thead><tr><th>#</th><th>Team</th>'
                    f'<th>DG</th><th>Pts</th></tr></thead><tbody>{body}</tbody></table></div>')

        c1, c2 = st.columns(2)
        c1.html(sim_group(result["group_a_table"], result["winner_a"], "Group A (final table)"))
        c2.html(sim_group(result["group_b_table"], result["winner_b"], "Group B (final table)"))
        l1, l2 = result["final_legs"]["leg1"], result["final_legs"]["leg2"]
        legs = "".join(
            f'<div class="card match"><div class="meta"><span><b>Final · {name}</b></span></div><div class="teams"><div class="tside">{crest(l["home"], 44)}{escape(l["home"])}</div>'
            f'<div class="score">{l["home_goals"]} – {l["away_goals"]}</div><div class="tside">{crest(l["away"], 44)}{escape(l["away"])}</div></div></div>'
            for name, l in (("Leg 1", l1), ("Leg 2", l2)))
        st.html(f'<div class="matches" style="margin-top:.8rem">{legs}</div>'
                f'<div class="champ"><div style="font-size:2rem">🏆</div>{crest(result["champion"], 90)}<div class="n">{escape(full_name(result["champion"]))} are champions!</div></div>')
        st.balloons()

# ================================================================= STANDINGS
with tabs[5]:
    st.html(f'<div class="section-title">{CURRENT_SEASON} regular-season table</div>'
            '<div class="section-sub">Green marker = top 8, who qualified for the cuadrangulares. Gold = the two seeds.</div>')
    table = compute_standings(played)
    body = ""
    for pos, r in table.iterrows():
        cls = "lead" if pos <= 2 else ("q" if pos <= 8 else "")
        body += (f'<tr class="{cls}"><td>{pos}</td><td class="tm">{crest(r["team"], 24)} {escape(full_name(r["team"]))}</td><td>{r["PJ"]}</td><td>{r["G"]}</td>'
                 f'<td>{r["E"]}</td><td>{r["P"]}</td><td>{r["Goals"]}</td><td>{r["DG"]:+d}</td><td class="pts">{r["PTS"]}</td><td>{form_pills(r["Form"].split())}</td></tr>')
    st.html('<div class="card"><table class="gt"><thead><tr><th>#</th><th>Team</th><th>PJ</th><th>G</th><th>E</th><th>P</th><th>Goals</th><th>DG</th><th>Pts</th><th>Last 5</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>')

st.html('<div class="foot">Model: Elo + Poisson with draw calibration, backtested on every Primera A match since 2015 · '
        'Crests: ESPN · <a href="https://github.com/spedrazap2302/colombia-liga-predictor" target="_blank">Source on GitHub</a></div>')
