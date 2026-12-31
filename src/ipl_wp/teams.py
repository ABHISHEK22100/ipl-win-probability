"""Franchise name canonicalisation and muted chart colours.

Cricsheet records the official name used in each season. Renames are mapped
to the current franchise name so ratings, filters, and labels stay stable.
Defunct sides keep their own identity: Deccan Chargers are not treated as
Sunrisers Hyderabad, and Pune Warriors are not treated as the later Pune
franchise.
"""

from __future__ import annotations

# Historical spelling -> display name used everywhere in this project.
TEAM_ALIASES: dict[str, str] = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

# Short labels for tight chart legends.
TEAM_SHORT: dict[str, str] = {
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR",
    "Rajasthan Royals": "RR",
    "Delhi Capitals": "DC",
    "Punjab Kings": "PBKS",
    "Sunrisers Hyderabad": "SRH",
    "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
    "Deccan Chargers": "DCH",
    "Pune Warriors": "PWI",
    "Kochi Tuskers Kerala": "KTK",
    "Gujarat Lions": "GL",
    "Rising Pune Supergiant": "RPS",
}

# Muted colours chosen for a light, neutral dashboard. They are deliberately
# quieter than official franchise palettes so two lines can share a chart.
TEAM_COLORS: dict[str, str] = {
    "Chennai Super Kings": "#B0893E",
    "Mumbai Indians": "#3D5A80",
    "Royal Challengers Bengaluru": "#8E3B46",
    "Kolkata Knight Riders": "#5C4D7A",
    "Rajasthan Royals": "#C46B8A",
    "Delhi Capitals": "#3E6B8A",
    "Punjab Kings": "#B85C4A",
    "Sunrisers Hyderabad": "#C47A3A",
    "Gujarat Titans": "#3F5C6B",
    "Lucknow Super Giants": "#3E7A78",
    "Deccan Chargers": "#6B7C5A",
    "Pune Warriors": "#6A7F99",
    "Kochi Tuskers Kerala": "#7A5C4A",
    "Gujarat Lions": "#A56B3C",
    "Rising Pune Supergiant": "#7A4E6D",
}

FALLBACK_COLOR = "#4F5D6B"


def canonical_team(name: str) -> str:
    """Return the stable franchise name for a Cricsheet team string."""
    return TEAM_ALIASES.get(name, name)


def team_short(name: str) -> str:
    canonical = canonical_team(name)
    return TEAM_SHORT.get(canonical, canonical)


def team_color(name: str) -> str:
    canonical = canonical_team(name)
    return TEAM_COLORS.get(canonical, FALLBACK_COLOR)
