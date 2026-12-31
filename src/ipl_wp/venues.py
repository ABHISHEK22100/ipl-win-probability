"""Venue name canonicalisation.

Cricsheet venue strings change when a ground is renamed or when the city
suffix is added or dropped. Scoring tendencies are estimated on the
canonical name so earlier matches still inform later ones.
"""

from __future__ import annotations

VENUE_ALIASES: dict[str, str] = {
    "M Chinnaswamy Stadium, Bangalore": "M Chinnaswamy Stadium, Bengaluru",
    "M Chinnaswamy Stadium": "M Chinnaswamy Stadium, Bengaluru",
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, Delhi",
    "Feroz Shah Kotla": "Arun Jaitley Stadium, Delhi",
    "Arun Jaitley Stadium": "Arun Jaitley Stadium, Delhi",
    "Arun Jaitley Stadium, Delhi": "Arun Jaitley Stadium, Delhi",
    "Sardar Patel Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium, Ahmedabad",
    "Narendra Modi Stadium, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "Subrata Roy Sahara Stadium, Pune": "Maharashtra Cricket Association Stadium, Pune",
    "Maharashtra Cricket Association Stadium, Pune": "Maharashtra Cricket Association Stadium, Pune",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium, Hyderabad",
    "Rajiv Gandhi International Stadium": "Rajiv Gandhi International Stadium, Hyderabad",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium, Chennai",
    "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium, Chennai",
    "MA Chidambaram Stadium, Chennai": "MA Chidambaram Stadium, Chennai",
    "Wankhede Stadium, Mumbai": "Wankhede Stadium, Mumbai",
    "Eden Gardens, Kolkata": "Eden Gardens, Kolkata",
    "Sawai Mansingh Stadium, Jaipur": "Sawai Mansingh Stadium, Jaipur",
}


def canonical_venue(name: str) -> str:
    """Return a stable venue label. Unknown grounds pass through unchanged."""
    cleaned = " ".join(name.split())
    return VENUE_ALIASES.get(cleaned, cleaned)
