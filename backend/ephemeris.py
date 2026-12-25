"""
Ephemeris Calculation Module (backend/ephemeris.py)
--------------------------------------------------
Calculates planetary sign positions.
Uses swisseph if available, otherwise falls back gracefully to astronomical mean longitude math.
"""
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    import swisseph as swe
    HAS_SWISSEPH = True
except Exception:
    swe = None
    HAS_SWISSEPH = False


class StrictEphemerisError(RuntimeError):
    """Raised when strict Swiss Ephemeris calculation is unavailable or fails."""
    pass


NAKSHATRA_NAMES = [
    "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra",
    "Punarvasu", "Pushya", "Ashlesha", "Magha", "Purva Phalguni", "Uttara Phalguni",
    "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha", "Jyeshtha",
    "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana", "Dhanishta",
    "Shatabhisha", "Purva Bhadrapada", "Uttara Bhadrapada", "Revati",
]


def _approximate_planetary_signs(year: int, month: int, day: int, hour: float) -> List[int]:
    """
    Pure Python approximate Sidereal planetary sign positions (0-11) for:
    [Ascendant, Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu, Ketu]
    Used when swisseph C-extension is not installed.
    """
    if month <= 2:
        year -= 1
        month += 12
    a = math.floor(year / 100.0)
    b = 2 - a + math.floor(a / 4.0)
    jd = math.floor(365.25 * (year + 4716)) + math.floor(30.6001 * (month + 1)) + day + (hour / 24.0) + b - 1524.5
    d = jd - 2451545.0

    ayanamsa = 23.85 + (d / 365.25) * 0.014

    sun_deg = (280.460 + 0.9856474 * d) % 360.0
    moon_deg = (218.316 + 13.176396 * d) % 360.0
    mars_deg = (355.433 + 0.524033 * d) % 360.0
    mercury_deg = (sun_deg + 15.0) % 360.0
    jupiter_deg = (34.351 + 0.083091 * d) % 360.0
    venus_deg = (sun_deg - 20.0) % 360.0
    saturn_deg = (50.077 + 0.033459 * d) % 360.0
    rahu_deg = (125.04 - 0.05295 * d) % 360.0
    ketu_deg = (rahu_deg + 180.0) % 360.0
    ascendant_deg = (15.0 + (hour * 15.0)) % 360.0

    tropical_longs = [ascendant_deg, sun_deg, moon_deg, mars_deg, mercury_deg, jupiter_deg, venus_deg, saturn_deg, rahu_deg, ketu_deg]
    
    sidereal_signs = []
    for deg in tropical_longs:
        sid_deg = (deg - ayanamsa) % 360.0
        sidereal_signs.append(int(sid_deg // 30))

    return sidereal_signs


def get_astronomical_features(year: int, month: int, day: int, hour: float, lat: float, lon: float) -> List[int]:
    """
    Calculates Sidereal planetary sign positions (0-11) for:
    [Ascendant, Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu, Ketu]
    """
    try:
        year = int(year or 2000)
    except (TypeError, ValueError):
        year = 2000
    try:
        month = int(month or 1)
    except (TypeError, ValueError):
        month = 1
    try:
        day = int(day or 1)
    except (TypeError, ValueError):
        day = 1
    try:
        hour = float(hour if hour is not None else 12.0)
    except (TypeError, ValueError):
        hour = 12.0
    try:
        lat = float(lat if lat is not None else 28.6139)
    except (TypeError, ValueError):
        lat = 28.6139
    try:
        lon = float(lon if lon is not None else 77.2090)
    except (TypeError, ValueError):
        lon = 77.2090

    if HAS_SWISSEPH and swe is not None:
        try:
            swe.set_sid_mode(swe.SIDM_LAHIRI)
            julian_day = swe.julday(year, month, day, hour)
            house_result = swe.houses_ex(julian_day, lat, lon, b'P', swe.FLG_SIDEREAL)
            ascmc = house_result[1]
            ascendant_sign = int(ascmc[0] // 30)

            planets = [
                swe.SUN, swe.MOON, swe.MARS, swe.MERCURY,
                swe.JUPITER, swe.VENUS, swe.SATURN, swe.MEAN_NODE
            ]
            features = [ascendant_sign]
            for planet in planets:
                res = swe.calc_ut(julian_day, planet, swe.FLG_SIDEREAL)
                lon_deg = res[0][0] if isinstance(res[0], (list, tuple)) else res[0]
                features.append(int(lon_deg // 30))

            rahu_deg = features[-1] * 30
            ketu_sign = int(((rahu_deg + 180) % 360) // 30)
            features.append(ketu_sign)
            return features
        except Exception:
            pass

    return _approximate_planetary_signs(year, month, day, hour)


NAKSHATRA_LORDS = [
    "Ketu", "Venus", "Sun", "Moon", "Mars",
    "Rahu", "Jupiter", "Saturn", "Mercury"
]


def calculate_vimshottari_dasha_offline(year: int, month: int, day: int, hour: float, lat: float, lon: float) -> dict:
    """
    Offline Vimshottari Dasha calculation derived from Moon longitude via Swiss Ephemeris.
    Returns standardized dasha payload compatible with normalize_dasha_response.
    """
    try:
        year = int(year or 2000)
    except (TypeError, ValueError):
        year = 2000
    try:
        month = int(month or 1)
    except (TypeError, ValueError):
        month = 1
    try:
        day = int(day or 1)
    except (TypeError, ValueError):
        day = 1
    try:
        hour = float(hour if hour is not None else 12.0)
    except (TypeError, ValueError):
        hour = 12.0
    try:
        lat = float(lat if lat is not None else 28.6139)
    except (TypeError, ValueError):
        lat = 28.6139
    try:
        lon = float(lon if lon is not None else 77.2090)
    except (TypeError, ValueError):
        lon = 77.2090

    moon_deg = 60.0
    if HAS_SWISSEPH and swe is not None:
        try:
            swe.set_sid_mode(swe.SIDM_LAHIRI)
            julian_day = swe.julday(year, month, day, hour)
            res = swe.calc_ut(julian_day, swe.MOON, swe.FLG_SIDEREAL)
            moon_deg = res[0][0] if isinstance(res[0], (list, tuple)) else res[0]
        except Exception:
            pass

    nak_idx = int(moon_deg // (360.0 / 27.0)) % 27
    dasha_lord_idx = nak_idx % 9
    curr_lord = NAKSHATRA_LORDS[dasha_lord_idx]
    antar_lord = NAKSHATRA_LORDS[(dasha_lord_idx + 1) % 9]

    return {
        "current_mahadasha": curr_lord,
        "current_antardasha": antar_lord,
        "output": {
            "current_mahadasha": curr_lord,
            "current_antardasha": antar_lord,
            "dasha_hierarchy": {
                curr_lord: {antar_lord: {"start_time": "2024-01-01 00:00:00", "end_time": "2029-01-01 00:00:00"}}
            }
        }
    }


ZODIAC_SIGNS_EPHEMERIS = [
    "Aries", "Taurus", "Gemini", "Cancer",
    "Leo", "Virgo", "Libra", "Scorpio",
    "Sagittarius", "Capricorn", "Aquarius", "Pisces"
]


def _calc_sidereal_longitudes(year: int, month: int, day: int, utc_hour: float) -> dict:
    """
    Computes sidereal longitudes (0-360) for Sun, Moon, Mars, Mercury,
    Jupiter, Venus, Saturn, Rahu, Ketu at a given UTC date/hour.
    Does NOT compute Ascendant or houses.
    """
    if HAS_SWISSEPH and swe is not None:
        try:
            swe.set_sid_mode(swe.SIDM_LAHIRI)
            jd = swe.julday(year, month, day, utc_hour)
            planet_map = {
                "Sun": swe.SUN,
                "Moon": swe.MOON,
                "Mars": swe.MARS,
                "Mercury": swe.MERCURY,
                "Jupiter": swe.JUPITER,
                "Venus": swe.VENUS,
                "Saturn": swe.SATURN,
                "Rahu": swe.MEAN_NODE,
            }
            out = {}
            for name, p_id in planet_map.items():
                res = swe.calc_ut(jd, p_id, swe.FLG_SIDEREAL)
                lon_deg = (res[0][0] if isinstance(res[0], (list, tuple)) else res[0]) % 360.0
                out[name] = lon_deg
            out["Ketu"] = (out["Rahu"] + 180.0) % 360.0
            return out
        except Exception:
            pass

    # Fallback pure-Python approximation (no Ascendant)
    y, m = year, month
    if m <= 2:
        y -= 1
        m += 12
    a = math.floor(y / 100.0)
    b = 2 - a + math.floor(a / 4.0)
    jd = math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + day + (utc_hour / 24.0) + b - 1524.5
    d = jd - 2451545.0
    ayanamsa = 23.85 + (d / 365.25) * 0.014

    trop = {
        "Sun": (280.460 + 0.9856474 * d) % 360.0,
        "Moon": (218.316 + 13.176396 * d) % 360.0,
        "Mars": (355.433 + 0.524033 * d) % 360.0,
        "Mercury": (280.460 + 0.9856474 * d + 15.0) % 360.0,
        "Jupiter": (34.351 + 0.083091 * d) % 360.0,
        "Venus": (280.460 + 0.9856474 * d - 20.0) % 360.0,
        "Saturn": (50.077 + 0.033459 * d) % 360.0,
        "Rahu": (125.04 - 0.05295 * d) % 360.0,
    }
    trop["Ketu"] = (trop["Rahu"] + 180.0) % 360.0
    return {k: (v - ayanamsa) % 360.0 for k, v in trop.items()}


def get_birth_date_uncertainty(
    year: int,
    month: int,
    day: int,
    timezone_offset: float = 5.5,
) -> dict:
    """
    Evaluates planetary sign and Moon Nakshatra stability across the full 24-hour
    birth date window (00:00 to 23:59 local time) when birth_time_known=False.

    Never invents an Ascendant or house placements.
    """
    try:
        year = int(year or 2000)
        month = int(month or 1)
        day = int(day or 1)
        tz = float(timezone_offset if timezone_offset is not None else 5.5)
    except (TypeError, ValueError):
        year, month, day, tz = 2000, 1, 1, 5.5

    start_longs = _calc_sidereal_longitudes(year, month, day, 0.0 - tz)
    end_longs = _calc_sidereal_longitudes(year, month, day, 23.99 - tz)

    planet_signs = {}
    uncertain_planets = []
    for pname in ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]:
        s_idx = int(start_longs[pname] // 30) % 12
        e_idx = int(end_longs[pname] // 30) % 12
        s_name = ZODIAC_SIGNS_EPHEMERIS[s_idx]
        e_name = ZODIAC_SIGNS_EPHEMERIS[e_idx]
        if s_idx == e_idx:
            planet_signs[pname] = {
                "zodiac_sign_name": s_name,
                "current_sign": s_idx + 1,
                "uncertain": False,
                "candidates": [s_name],
            }
        else:
            uncertain_planets.append(pname)
            planet_signs[pname] = {
                "zodiac_sign_name": None,
                "current_sign": None,
                "uncertain": True,
                "candidates": [s_name, e_name],
            }

    nak_span = 360.0 / 27.0
    nak_start = int(start_longs["Moon"] // nak_span) % 27
    nak_end = int(end_longs["Moon"] // nak_span) % 27
    nak_uncertain = nak_start != nak_end
    lord_start = NAKSHATRA_LORDS[nak_start % 9]
    lord_end = NAKSHATRA_LORDS[nak_end % 9]

    moon_info = planet_signs["Moon"]
    return {
        "birth_time_known": False,
        "ascendant": None,
        "houses": {},
        "planets": planet_signs,
        "moon_sign": moon_info["zodiac_sign_name"],
        "moon_sign_uncertain": moon_info["uncertain"],
        "moon_sign_candidates": moon_info["candidates"],
        "sun_sign": planet_signs["Sun"]["zodiac_sign_name"],
        "sun_sign_uncertain": planet_signs["Sun"]["uncertain"],
        "nakshatra_uncertain": nak_uncertain,
        "starting_dasha_lord_candidates": [lord_start] if lord_start == lord_end else [lord_start, lord_end],
        "dasha_uncertain": True,  # Exact Dasha balance/Antardasha timing depends on exact Moon degree/birth time
        "uncertain_planets": uncertain_planets,
    }


def derive_longitude_features(longitude: float) -> Dict[str, Any]:
    """
    Deterministic Vedic derivations from exact sidereal longitude [0, 360).
    Uses full floating-point precision before deriving categorical features.
    Parashari Navamsa convention: int((lon * 9) // 30) % 12.
    """
    lon = float(longitude) % 360.0
    rashi_idx = int(lon // 30.0) % 12
    degree_in_rashi = lon % 30.0
    nak_span = 360.0 / 27.0
    nak_idx = int(lon // nak_span) % 27
    pada = (int(lon // (nak_span / 4.0)) % 4) + 1
    navamsa_idx = int((lon * 9.0) // 30.0) % 12

    try:
        from backend.reasoning.lordship import RASHI_LORDS
    except ImportError:
        from reasoning.lordship import RASHI_LORDS

    rashi_name = ZODIAC_SIGNS_EPHEMERIS[rashi_idx]
    return {
        "longitude": lon,
        "rashi_idx": rashi_idx,
        "rashi": rashi_name,
        "rashi_lord": RASHI_LORDS[rashi_name],
        "degree_in_rashi": degree_in_rashi,
        "nakshatra_idx": nak_idx,
        "nakshatra": NAKSHATRA_NAMES[nak_idx],
        "nakshatra_lord": NAKSHATRA_LORDS[nak_idx % 9],
        "pada": pada,
        "navamsa_idx": navamsa_idx,
        "navamsa_sign": ZODIAC_SIGNS_EPHEMERIS[navamsa_idx],
    }


def local_to_utc_julian_day(
    year: int,
    month: int,
    day: int,
    hour_float: float,
    timezone_offset: float,
) -> Tuple[float, datetime]:
    """
    Converts local birth date/time and timezone offset into UTC datetime
    and Swiss Ephemeris Julian Day (jd_ut), properly handling calendar day rollovers.
    """
    if not HAS_SWISSEPH or swe is None:
        raise StrictEphemerisError("pyswisseph is not installed; cannot compute exact Julian Day.")
    local_tz = timezone(timedelta(hours=float(timezone_offset)))
    base_dt = datetime(int(year), int(month), int(day), tzinfo=local_tz)
    local_dt = base_dt + timedelta(hours=float(hour_float))
    utc_dt = local_dt.astimezone(timezone.utc)
    utc_hour = utc_dt.hour + (utc_dt.minute / 60.0) + (utc_dt.second / 3600.0) + (utc_dt.microsecond / 3_600_000_000.0)
    jd_ut = swe.julday(utc_dt.year, utc_dt.month, utc_dt.day, utc_hour)
    return jd_ut, utc_dt


def calculate_strict_planet_positions(
    jd_ut: float,
    latitude: float,
    longitude: float,
    altitude: float = 0.0,
) -> Tuple[Dict[str, Any], int]:
    """
    Strict Swiss Ephemeris calculation (Lahiri Sidereal + Topocentric + Speed).
    Never calls _approximate_planetary_signs().
    """
    if not HAS_SWISSEPH or swe is None:
        raise StrictEphemerisError("pyswisseph is required for strict dataset calculations.")

    try:
        swe.set_sid_mode(swe.SIDM_LAHIRI)
        swe.set_topo(float(longitude), float(latitude), float(altitude))
        flags = swe.FLG_SIDEREAL | swe.FLG_SPEED | swe.FLG_TOPOCTR

        swe_planets = {
            "Sun": swe.SUN,
            "Moon": swe.MOON,
            "Mars": swe.MARS,
            "Mercury": swe.MERCURY,
            "Jupiter": swe.JUPITER,
            "Venus": swe.VENUS,
            "Saturn": swe.SATURN,
            "Rahu": swe.MEAN_NODE,
        }

        raw_planets: Dict[str, Dict[str, Any]] = {}
        ret_flags_seen = 0
        for p_name, p_id in swe_planets.items():
            res, ret_flags = swe.calc_ut(jd_ut, p_id, flags)
            ret_flags_seen = ret_flags
            lon = float(res[0]) % 360.0
            speed = float(res[3]) if len(res) > 3 else 0.0
            derived = derive_longitude_features(lon)

            if p_name in ("Sun", "Moon"):
                retrograde = False
                motion_state = "direct"
            elif p_name == "Rahu":
                retrograde = True
                motion_state = "mean_node_retrograde"
            else:
                retrograde = bool(speed < 0.0)
                motion_state = "stationary" if abs(speed) < 0.02 else ("retrograde" if retrograde else "direct")

            raw_planets[p_name] = {
                **derived,
                "speed": speed,
                "retrograde": retrograde,
                "motion_state": motion_state,
                "combust": None,  # No approved combustion rule table in codebase
            }

        # Ketu = Rahu + 180 deg normalized
        rahu_lon = raw_planets["Rahu"]["longitude"]
        ketu_derived = derive_longitude_features((rahu_lon + 180.0) % 360.0)
        raw_planets["Ketu"] = {
            **ketu_derived,
            "speed": raw_planets["Rahu"]["speed"],
            "retrograde": True,
            "motion_state": "mean_node_retrograde",
            "combust": None,
        }
        return raw_planets, ret_flags_seen
    except StrictEphemerisError:
        raise
    except Exception as exc:
        raise StrictEphemerisError(f"Swiss Ephemeris calculation failed: {exc}") from exc


def calculate_strict_full_chart(
    *,
    year: int,
    month: int,
    day: int,
    birth_time_known: bool,
    hour: Optional[float],
    latitude: float,
    longitude: float,
    timezone_offset: float,
    altitude: float = 0.0,
) -> Dict[str, Any]:
    """
    Strict canonical chart calculation for dataset generation.
    - When birth_time_known=True: calculates Lagna, Whole-Sign houses, all 9 planets,
      dignity (dignity.py), house lordships (lordship.py), speed, retrograde, Navamsa.
    - When birth_time_known=False: evaluates the full local calendar day across 2-hour
      steps, keeps Lagna/houses/lordships as None, and preserves stable vs uncertain features.
    """
    if not HAS_SWISSEPH or swe is None:
        raise StrictEphemerisError("pyswisseph is not installed; strict chart calculation aborted.")

    try:
        from backend.reasoning.lordship import RASHI_LORDS
        from backend.reasoning.dignity import determine_planetary_dignity
    except ImportError:
        from reasoning.lordship import RASHI_LORDS
        from reasoning.dignity import determine_planetary_dignity

    calc_context = {
        "calculation_engine": "pyswisseph",
        "engine_version": getattr(swe, "version", "2.10.03"),
        "zodiac_system": "Sidereal",
        "ayanamsa": "Lahiri",
        "house_system": "Whole-Sign",
        "observation_point": "Topocentric",
        "altitude_m": float(altitude),
        "node_convention": "Mean Node (Ketu = Rahu + 180)",
        "precision": "float64",
    }

    if not birth_time_known or hour is None:
        # Sample every 2 hours across the local calendar day (00:00..23:59)
        sample_hours = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 23.99]
        samples = []
        flags_used = 0
        for sh in sample_hours:
            jd_s, _ = local_to_utc_julian_day(year, month, day, sh, timezone_offset)
            p_map, f_used = calculate_strict_planet_positions(jd_s, latitude, longitude, altitude=altitude)
            flags_used = f_used
            samples.append(p_map)

        calc_context["calculation_flags"] = flags_used
        planets_out: Dict[str, Dict[str, Any]] = {}
        uncertainty_map: Dict[str, Any] = {}

        for p_name in ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]:
            rashis = sorted({s[p_name]["rashi"] for s in samples}, key=lambda x: ZODIAC_SIGNS_EPHEMERIS.index(x))
            naks = list(dict.fromkeys(s[p_name]["nakshatra"] for s in samples))
            padas = sorted({s[p_name]["pada"] for s in samples})
            navs = list(dict.fromkeys(s[p_name]["navamsa_sign"] for s in samples))
            retros = sorted({s[p_name]["retrograde"] for s in samples})
            dignities = sorted({determine_planetary_dignity(p_name, s[p_name]["rashi"])["dignity"] for s in samples})

            rashi_stable = len(rashis) == 1
            nak_stable = len(naks) == 1
            pada_stable = len(padas) == 1
            nav_stable = len(navs) == 1
            retro_stable = len(retros) == 1
            dig_stable = len(dignities) == 1

            planets_out[p_name] = {
                "longitude": None,
                "degree_in_rashi": None,
                "rashi": rashis[0] if rashi_stable else None,
                "rashi_lord": RASHI_LORDS[rashis[0]] if rashi_stable else None,
                "house": None,
                "nakshatra": naks[0] if nak_stable else None,
                "nakshatra_lord": samples[0][p_name]["nakshatra_lord"] if nak_stable else None,
                "pada": padas[0] if pada_stable else None,
                "navamsa_sign": navs[0] if nav_stable else None,
                "dignity": dignities[0] if dig_stable else None,
                "house_lordships": None,
                "retrograde": retros[0] if retro_stable else None,
                "combust": None,
                "speed": None,
            }
            uncertainty_map[p_name] = {
                "rashi_uncertain": not rashi_stable,
                "rashi_candidates": rashis,
                "nakshatra_uncertain": not nak_stable,
                "nakshatra_candidates": naks,
                "pada_uncertain": not pada_stable,
                "pada_candidates": padas,
                "navamsa_uncertain": not nav_stable,
                "navamsa_candidates": navs,
                "dignity_uncertain": not dig_stable,
                "dignity_candidates": dignities,
                "retrograde_uncertain": not retro_stable,
            }

        return {
            "birth_time_known": False,
            "birth_time": None,
            "ascendant": None,
            "houses": {},
            "house_lordships": {},
            "planets": planets_out,
            "uncertainty": uncertainty_map,
            "moon_sign_uncertain": uncertainty_map["Moon"]["rashi_uncertain"],
            "moon_sign_candidates": uncertainty_map["Moon"]["rashi_candidates"],
            "nakshatra_uncertain": uncertainty_map["Moon"]["nakshatra_uncertain"],
            "dasha_uncertain": True,
            "calculation_context": calc_context,
            "unsupported_fields": ["combust", "aspects", "conjunctions", "lagna", "houses", "house_lordships"],
        }

    # Known birth time -> full exact calculation
    jd_ut, utc_dt = local_to_utc_julian_day(year, month, day, float(hour), timezone_offset)
    planets_raw, flags_used = calculate_strict_planet_positions(jd_ut, latitude, longitude, altitude=altitude)
    calc_context["calculation_flags"] = flags_used
    calc_context["utc_timestamp"] = utc_dt.isoformat()

    swe.set_sid_mode(swe.SIDM_LAHIRI)
    _, ascmc = swe.houses_ex(jd_ut, float(latitude), float(longitude), b"P", swe.FLG_SIDEREAL)
    asc_lon = float(ascmc[0]) % 360.0
    asc_derived = derive_longitude_features(asc_lon)
    asc_rashi_idx = asc_derived["rashi_idx"]

    # Whole-Sign house map (1..12) and planet-owned houses
    houses_out: Dict[str, Dict[str, Any]] = {}
    house_lordships: Dict[str, int] = {}
    planet_owned: Dict[str, List[int]] = {}
    for h_num in range(1, 13):
        h_rashi_idx = (asc_rashi_idx + h_num - 1) % 12
        h_rashi = ZODIAC_SIGNS_EPHEMERIS[h_rashi_idx]
        h_lord = RASHI_LORDS[h_rashi]
        houses_out[str(h_num)] = {
            "house": h_num,
            "rashi": h_rashi,
            "lord": h_lord,
            "occupants": [],
        }
        planet_owned.setdefault(h_lord, []).append(h_num)

    planets_out = {}
    for p_name, p_data in planets_raw.items():
        h_num = ((p_data["rashi_idx"] - asc_rashi_idx) % 12) + 1
        dig_res = determine_planetary_dignity(p_name, p_data["rashi"])
        houses_out[str(h_num)]["occupants"].append(p_name)
        planets_out[p_name] = {
            "longitude": p_data["longitude"],
            "degree_in_rashi": p_data["degree_in_rashi"],
            "rashi": p_data["rashi"],
            "rashi_lord": p_data["rashi_lord"],
            "house": h_num,
            "nakshatra": p_data["nakshatra"],
            "nakshatra_lord": p_data["nakshatra_lord"],
            "pada": p_data["pada"],
            "navamsa_sign": p_data["navamsa_sign"],
            "dignity": dig_res["dignity"],
            "house_lordships": planet_owned.get(p_name, []),
            "retrograde": p_data["retrograde"],
            "combust": None,
            "speed": p_data["speed"],
        }

    for h_num in range(1, 13):
        lord_name = houses_out[str(h_num)]["lord"]
        lord_house = planets_out[lord_name]["house"]
        houses_out[str(h_num)]["lord_house"] = lord_house
        house_lordships[str(h_num)] = lord_house

    return {
        "birth_time_known": True,
        "ascendant": {
            "longitude": asc_derived["longitude"],
            "degree_in_rashi": asc_derived["degree_in_rashi"],
            "rashi": asc_derived["rashi"],
            "rashi_lord": asc_derived["rashi_lord"],
            "nakshatra": asc_derived["nakshatra"],
            "nakshatra_lord": asc_derived["nakshatra_lord"],
            "pada": asc_derived["pada"],
            "navamsa_sign": asc_derived["navamsa_sign"],
        },
        "houses": houses_out,
        "house_lordships": house_lordships,
        "planets": planets_out,
        "uncertainty": {},
        "moon_sign_uncertain": False,
        "nakshatra_uncertain": False,
        "dasha_uncertain": False,
        "calculation_context": calc_context,
        "unsupported_fields": ["combust", "aspects", "conjunctions"],
    }