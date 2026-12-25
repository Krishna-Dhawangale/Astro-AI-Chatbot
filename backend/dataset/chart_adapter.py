"""
Strict Chart Calculation Adapter (backend/dataset/chart_adapter.py)
------------------------------------------------------------------
Connects the dataset pipeline to the existing local Swiss Ephemeris,
Vimshottari Dasha, and Transit engines in strict exact mode (no approximations).

Stages:
  - Stage A: Fast candidate features for distribution optimization (no LLM).
  - Stage B: Full enriched canonical chart + active Dasha + transits at reference_date.
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional

try:
    from backend.astrology.transit import (
        DEFAULT_TRANSIT_LAT,
        DEFAULT_TRANSIT_LON,
        add_transit_houses,
        calculate_transit_planets,
    )
    from backend.dasha_calculator import assess_dasha_uncertainty, calculate_strict_vimshottari_dasha
    from backend.ephemeris import (
        StrictEphemerisError,
        calculate_strict_full_chart,
        local_to_utc_julian_day,
    )
except ImportError:
    from astrology.transit import (
        DEFAULT_TRANSIT_LAT,
        DEFAULT_TRANSIT_LON,
        add_transit_houses,
        calculate_transit_planets,
    )
    from dasha_calculator import assess_dasha_uncertainty, calculate_strict_vimshottari_dasha
    from ephemeris import (
        StrictEphemerisError,
        calculate_strict_full_chart,
        local_to_utc_julian_day,
    )


def calculate_stage_a_candidate(
    *,
    year: int,
    month: int,
    day: int,
    birth_time_known: bool,
    hour: Optional[float],
    latitude: float,
    longitude: float,
    timezone_offset: float,
    reference_dt_utc: datetime,
) -> Dict[str, Any]:
    """
    Stage A: Calculates exact candidate-pool features required for distribution
    optimization (zero LLM calls, strict Swiss Ephemeris).
    """
    chart = calculate_strict_full_chart(
        year=year,
        month=month,
        day=day,
        birth_time_known=birth_time_known,
        hour=hour,
        latitude=latitude,
        longitude=longitude,
        timezone_offset=timezone_offset,
    )

    if not birth_time_known or hour is None:
        dasha_info = assess_dasha_uncertainty(
            year, month, day, birth_time_known=False, timezone_offset=timezone_offset
        )
        return {
            "birth_time_known": False,
            "lagna": None,
            "moon_rashi": chart["planets"]["Moon"]["rashi"],
            "moon_nakshatra": chart["planets"]["Moon"]["nakshatra"],
            "moon_pada": chart["planets"]["Moon"]["pada"],
            "birth_mahadasha": None,
            "active_mahadasha": None,
            "active_antardasha": None,
            "has_exalted": any(p.get("dignity") == "exalted" for p in chart["planets"].values()),
            "has_debilitated": any(p.get("dignity") == "debilitated" for p in chart["planets"].values()),
            "has_retrograde": any(
                p.get("retrograde") is True
                for name, p in chart["planets"].items()
                if name not in ("Rahu", "Ketu", "Sun", "Moon")
            ),
            "chart": chart,
            "dasha": dasha_info,
        }

    _, birth_dt_utc = local_to_utc_julian_day(year, month, day, float(hour), timezone_offset)
    moon_lon = chart["planets"]["Moon"]["longitude"]
    dasha_info = calculate_strict_vimshottari_dasha(
        birth_dt_utc=birth_dt_utc,
        moon_longitude=moon_lon,
        reference_dt_utc=reference_dt_utc,
    )
    return {
        "birth_time_known": True,
        "lagna": chart["ascendant"]["rashi"],
        "moon_rashi": chart["planets"]["Moon"]["rashi"],
        "moon_nakshatra": chart["planets"]["Moon"]["nakshatra"],
        "moon_pada": chart["planets"]["Moon"]["pada"],
        "birth_mahadasha": dasha_info["birth_mahadasha"],
        "active_mahadasha": dasha_info["active_mahadasha"],
        "active_antardasha": dasha_info["active_antardasha"],
        "house_7_lord_house": chart["house_lordships"]["7"],
        "house_10_lord_house": chart["house_lordships"]["10"],
        "house_2_lord_house": chart["house_lordships"]["2"],
        "house_6_lord_house": chart["house_lordships"]["6"],
        "has_exalted": any(p.get("dignity") == "exalted" for p in chart["planets"].values()),
        "has_debilitated": any(p.get("dignity") == "debilitated" for p in chart["planets"].values()),
        "has_retrograde": any(
            p.get("retrograde") is True
            for name, p in chart["planets"].items()
            if name not in ("Rahu", "Ketu", "Sun", "Moon")
        ),
        "chart": chart,
        "dasha": dasha_info,
    }


def calculate_stage_b_enriched_chart(
    *,
    year: int,
    month: int,
    day: int,
    birth_time_known: bool,
    hour: Optional[float],
    latitude: float,
    longitude: float,
    timezone_offset: float,
    reference_dt_utc: datetime,
    transit_latitude: float = DEFAULT_TRANSIT_LAT,
    transit_longitude: float = DEFAULT_TRANSIT_LON,
) -> Dict[str, Any]:
    """
    Stage B: Complete canonical chart + exact Dasha + exact Transits at reference_dt_utc.
    """
    stage_a = calculate_stage_a_candidate(
        year=year,
        month=month,
        day=day,
        birth_time_known=birth_time_known,
        hour=hour,
        latitude=latitude,
        longitude=longitude,
        timezone_offset=timezone_offset,
        reference_dt_utc=reference_dt_utc,
    )
    chart = stage_a["chart"]
    raw_transits = calculate_transit_planets(
        reference_dt_utc,
        latitude=transit_latitude,
        longitude=transit_longitude,
        strict=True,
    )
    transit_houses = add_transit_houses(raw_transits, chart)
    chart["calculation_context"]["reference_date"] = reference_dt_utc.isoformat()
    chart["calculation_context"]["transit_location"] = {
        "latitude": transit_latitude,
        "longitude": transit_longitude,
    }

    return {
        "chart": chart,
        "dasha": stage_a["dasha"],
        "transits": transit_houses,
    }
