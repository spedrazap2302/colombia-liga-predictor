"""Display info for every team: full name, club colour and crest.

Crests are ESPN's own team logos (the same source the daily updater reads
results from), loaded by the viewer's browser straight from ESPN's image CDN.
Teams that are no longer in Primera A (Huila, Envigado, Patriotas...) have no
ESPN id here, so they get a simple coloured badge with their initials instead.
"""
from urllib.parse import quote

ESPN_LOGO = "https://a.espncdn.com/i/teamlogos/soccer/500/{}.png"

# short name used in matches.csv -> (full name, ESPN team id or None, club colour)
TEAM_INFO = {
    "Aguilas":      ("Águilas Doradas", 9762, "#d9b400"),
    "Alianza":      ("Alianza FC", 9761, "#f2d300"),
    "America":      ("América de Cali", 8109, "#e10600"),
    "Boyaca C":     ("Boyacá Chicó", 5480, "#1f3fd6"),
    "Bucaramanga":  ("Atlético Bucaramanga", 6137, "#f2c200"),
    "Cali":         ("Deportivo Cali", 2672, "#0f8a3c"),
    "Cucuta":       ("Cúcuta Deportivo", 6101, "#b3121b"),
    "Fortaleza":    ("Fortaleza CEIF", 4928, "#dc0000"),
    "Inter Bogota": ("Internacional de Bogotá", 7445, "#c5a065"),
    "Jaguares":     ("Jaguares de Córdoba", 10309, "#329bd4"),
    "Junior":       ("Junior de Barranquilla", 4815, "#c60000"),
    "Llaneros":     ("Llaneros FC", 7915, "#2b7a3d"),
    "Medellin":     ("Independiente Medellín", 2690, "#d70000"),
    "Millonarios":  ("Millonarios", 5484, "#1749c2"),
    "Nacional":     ("Atlético Nacional", 5264, "#06933c"),
    "Once Caldas":  ("Once Caldas", 2919, "#e8e8e8"),
    "Pasto":        ("Deportivo Pasto", 5485, "#fc0100"),
    "Pereira":      ("Deportivo Pereira", 5486, "#f2d300"),
    "Santa Fe":     ("Independiente Santa Fe", 5488, "#e33439"),
    "Tolima":       ("Deportes Tolima", 5489, "#8a1040"),
    # former Primera A teams still in the historical data
    "Envigado":     ("Envigado FC", None, "#f28c00"),
    "Huila":        ("Atlético Huila", None, "#f2c200"),
    "Patriotas":    ("Patriotas Boyacá", None, "#c8102e"),
    "Magdalena":    ("Unión Magdalena", None, "#1d4ea8"),
    "Quindio":      ("Deportes Quindío", None, "#0a7a3b"),
    "Inter Palmira": ("Orsomarso / Inter Palmira", None, "#6a1b9a"),
    "Leones":       ("Leones FC", None, "#f2a900"),
    "Tigres":       ("Tigres FC", None, "#f28c00"),
    "Uniautonoma":  ("Uniautónoma", None, "#1565c0"),
}


def full_name(team):
    return TEAM_INFO.get(team, (team, None, "#888888"))[0]


def team_color(team):
    return TEAM_INFO.get(team, (team, None, "#888888"))[2]


def _initials(team):
    words = [w for w in team.replace(".", "").split() if w]
    return "".join(w[0] for w in words[:2]).upper() or "?"


def crest_url(team):
    """URL of the team's crest: ESPN's logo, or an inline SVG badge with the
    team's initials for teams ESPN doesn't list any more."""
    _, espn_id, color = TEAM_INFO.get(team, (team, None, "#888888"))
    if espn_id:
        return ESPN_LOGO.format(espn_id)
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64'>"
        f"<circle cx='32' cy='32' r='30' fill='{color}' stroke='white' stroke-width='3'/>"
        "<text x='32' y='40' font-family='Arial' font-size='22' font-weight='700' "
        f"text-anchor='middle' fill='white'>{_initials(team)}</text></svg>"
    )
    return "data:image/svg+xml;utf8," + quote(svg)
