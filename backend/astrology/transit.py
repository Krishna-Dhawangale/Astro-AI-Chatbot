"""
Transit Calculation Module (backend/astrology/transit.py)
-----------------------------------------------------------
Calculates exact sidereal planetary transit longitudes via Swiss Ephemeris
at a configurable reference datetime and reference location, and maps them
to the user's natal houses when birth_time_known=True.
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

try:
    from backend.ephemeris import (
        HAS_SWISSEPH,
        StrictEphemerisError,
        calculate_strict_planet_positions,
        get_astronomical_features,
        swe,
    )
except ImportError:
    from ephemeris import (
        HAS_SWISSEPH,
        StrictEphemerisError,
        calculate_strict_planet_positions,
        get_astronomical_features,
        swe,
    )

ZODIAC_SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer",
    "Leo", "Virgo", "Libra", "Scorpio",
    "Sagittarius", "Capricorn", "Aquarius", "Pisces"
]

# Configurable default reference observer location (New Delhi, India) — kept distinct from birthplace
DEFAULT_TRANSIT_LAT = 28.6139
DEFAULT_TRANSIT_LON = 77.2090

_TRANSIT_CACHE: Dict[Tuple[str, float, float], Dict[str, Any]] = {}


def calculate_transit_planets(
    dt: Optional[datetime] = None,
    *,
    latitude: float = DEFAULT_TRANSIT_LAT,
    longitude: float = DEFAULT_TRANSIT_LON,
    strict: bool = False,
) -> Dict[str, Any]:
    """
    Calculates planetary transit positions at reference datetime `dt` (UTC).
    When pyswisseph is available (or strict=True), computes exact sidereal longitudes,
    degree_in_rashi, nakshatra, pada, navamsa_sign, speed, and retrograde status.
    """
    if dt is None:
        dt = datetime.now(timezone.utc)
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    cache_key = (dt.isoformat(), round(float(latitude), 4), round(float(longitude), 4))
    if cache_key in _TRANSIT_CACHE:
        return dict(_TRANSIT_CACHE[cache_key])

    if HAS_SWISSEPH and swe is not None:
        utc_hour = dt.hour + (dt.minute / 60.0) + (dt.second / 3600.0)
        jd_ut = swe.julday(dt.year, dt.month, dt.day, utc_hour)
        raw_planets, _ = calculate_strict_planet_positions(jd_ut, latitude, longitude, altitude=0.0)
        _TRANSIT_CACHE[cache_key] = raw_planets
        return dict(raw_planets)

    if strict:
        raise StrictEphemerisError("pyswisseph is required for strict exact transit calculations.")

    # Legacy non-strict fallback when swisseph is absent
    hour = dt.hour + (dt.minute / 60.0)
    features = get_astronomical_features(dt.year, dt.month, dt.day, hour, latitude, longitude)
    planet_keys = ["Ascendant", "Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]
    transits: Dict[str, Any] = {}
    for idx, key in enumerate(planet_keys):
        if idx < len(features):
            sign_idx = int(features[idx]) % 12
            transits[key] = {
                "rashi": ZODIAC_SIGNS[sign_idx],
                "longitude": sign_idx * 30.0 + 15.0,
            }
    return transits


def add_transit_houses(transit_data: Dict[str, Any], chart_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Maps transit planetary positions onto the natal whole-sign house structure.
    When birth_time_known=False or ascendant is missing, transit_house is None.
    """
    birth_time_known = chart_data.get("birth_time_known", True)
    ascendant = chart_data.get("ascendant") or {}
    asc_rashi = ascendant.get("rashi") if isinstance(ascendant, dict) else None
    asc_idx = ZODIAC_SIGNS.index(asc_rashi) if (birth_time_known and asc_rashi in ZODIAC_SIGNS) else None

    results: Dict[str, Any] = {}
    for p_name, p_data in transit_data.items():
        if p_name == "Ascendant":
            continue
        p_rashi = p_data.get("rashi")
        p_idx = ZODIAC_SIGNS.index(p_rashi) if p_rashi in ZODIAC_SIGNS else None
        house_num = (((p_idx - asc_idx) % 12) + 1) if (asc_idx is not None and p_idx is not None) else None

        results[p_name] = {
            "rashi": p_rashi,
            "longitude": p_data.get("longitude"),
            "degree_in_rashi": p_data.get("degree_in_rashi"),
            "nakshatra": p_data.get("nakshatra"),
            "pada": p_data.get("pada"),
            "navamsa_sign": p_data.get("navamsa_sign"),
            "speed": p_data.get("speed"),
            "retrograde": p_data.get("retrograde"),
            "transit_house": house_num,
        }

    return results
