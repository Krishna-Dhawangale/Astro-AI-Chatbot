"""
normalize.py — Standardized Adapter Layer
------------------------------------------
Adapts raw API response payloads (FreeAstrologyAPI / Prokerala API)
into the unified InternalAstroSchema expected by Your Reasoning Engine.
"""

from typing import Dict, Any, List

ZODIAC_SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer",
    "Leo", "Virgo", "Libra", "Scorpio",
    "Sagittarius", "Capricorn", "Aquarius", "Pisces"
]


def normalize_api_response(api_response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalizes FreeAstrologyAPI planet extended payload into the
    Common Internal Astro Schema required by stage8_pipeline and pipeline_helper.
    """
    if not isinstance(api_response, dict):
        raise ValueError("Invalid API response: expected dictionary.")

    output = api_response.get("output", {})
    if not isinstance(output, dict):
        output = api_response  # Fallback if unnested

    planets: Dict[str, Dict[str, Any]] = {}
    ascendant = {"longitude": 0.0, "rashi": "Aries", "degree_in_rashi": 0.0}

    planet_names = [
        "Ascendant", "Sun", "Moon", "Mars", "Mercury",
        "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"
    ]

    for p_name in planet_names:
        p_data = output.get(p_name, {})
        if not isinstance(p_data, dict):
            continue

        # Extract Sign Name & Lord
        rashi = p_data.get("zodiac_sign_name")
        if not isinstance(rashi, str):
            curr_sign = p_data.get("current_sign")
            if isinstance(curr_sign, int) and 1 <= curr_sign <= 12:
                rashi = ZODIAC_SIGNS[curr_sign - 1]
            else:
                rashi = None
        else:
            rashi = rashi.strip().title()

        rashi_lord = p_data.get("zodiac_sign_lord")

        # Extract Longitude / Degrees
        full_deg = p_data.get("fullDegree", p_data.get("longitude"))
        norm_deg = p_data.get("normDegree", full_deg % 30 if isinstance(full_deg, (int, float)) else None)
        house = p_data.get("house_number")

        nakshatra = p_data.get("nakshatra_name") or p_data.get("nakshatra")
        nakshatra_pada = p_data.get("nakshatra_pada") or p_data.get("pada")
        nakshatra_lord = p_data.get("nakshatra_vimsottari_lord") or p_data.get("nakshatra_lord_name") or p_data.get("nakshatra_lord")

        derived_navamsa = None
        if isinstance(full_deg, (int, float)):
            try:
                try:
                    from backend.ephemeris import derive_longitude_features
                except ImportError:
                    from ephemeris import derive_longitude_features
                derived = derive_longitude_features(float(full_deg))
                derived_navamsa = derived["navamsa_sign"]
                if not nakshatra:
                    nakshatra = derived["nakshatra"]
                if not nakshatra_pada:
                    nakshatra_pada = derived["pada"]
                if not nakshatra_lord:
                    nakshatra_lord = derived["nakshatra_lord"]
                if not rashi_lord:
                    rashi_lord = derived["rashi_lord"]
            except Exception:
                pass

        if not rashi_lord and rashi:
            try:
                from backend.reasoning.lordship import RASHI_LORDS
            except ImportError:
                from reasoning.lordship import RASHI_LORDS
            rashi_lord = RASHI_LORDS.get(rashi)

        dignity_val = None
        if p_name != "Ascendant" and rashi:
            try:
                try:
                    from backend.reasoning.dignity import determine_planetary_dignity
                except ImportError:
                    from reasoning.dignity import determine_planetary_dignity
                dignity_val = determine_planetary_dignity(p_name, rashi)["dignity"]
            except Exception:
                dignity_val = None

        raw_retro = p_data.get("isRetro", p_data.get("retrograde"))
        if isinstance(raw_retro, str):
            retro_val: Any = raw_retro.strip().lower() == "true"
        elif isinstance(raw_retro, bool):
            retro_val = raw_retro
        else:
            retro_val = None

        planet_obj = {
            "longitude": float(full_deg) if isinstance(full_deg, (int, float)) else None,
            "degree_in_rashi": float(norm_deg) if isinstance(norm_deg, (int, float)) else None,
            "rashi": rashi,
            "rashi_lord": rashi_lord,
            "house": int(house) if isinstance(house, int) else None,
            "nakshatra": nakshatra,
            "nakshatra_pada": nakshatra_pada,
            "pada": nakshatra_pada,
            "nakshatra_lord": nakshatra_lord,
            "navamsa_sign": derived_navamsa,
            "dignity": dignity_val,
            "house_lordships": p_data.get("house_lordships"),
            "retrograde": retro_val,
            "combust": None,
        }

        if p_name == "Ascendant":
            ascendant = {
                "longitude": planet_obj["longitude"],
                "rashi": planet_obj["rashi"],
                "rashi_lord": planet_obj["rashi_lord"],
                "degree_in_rashi": planet_obj["degree_in_rashi"],
                "nakshatra": nakshatra,
                "pada": nakshatra_pada,
                "navamsa_sign": derived_navamsa,
            }
        else:
            planets[p_name] = planet_obj

    # Derive whole-sign house_lordships if ascendant rashi is known
    asc_rashi = ascendant.get("rashi") if isinstance(ascendant, dict) else None
    if asc_rashi in ZODIAC_SIGNS:
        try:
            from backend.reasoning.lordship import RASHI_LORDS
        except ImportError:
            from reasoning.lordship import RASHI_LORDS
        asc_idx = ZODIAC_SIGNS.index(asc_rashi)
        owned_map: Dict[str, List[int]] = {}
        for h_num in range(1, 13):
            h_sign = ZODIAC_SIGNS[(asc_idx + h_num - 1) % 12]
            h_lord = RASHI_LORDS[h_sign]
            owned_map.setdefault(h_lord, []).append(h_num)
        for p_name, p_obj in planets.items():
            if p_obj.get("house_lordships") is None:
                p_obj["house_lordships"] = owned_map.get(p_name, [])
            if p_obj.get("house") is None and p_obj.get("rashi") in ZODIAC_SIGNS:
                p_obj["house"] = ((ZODIAC_SIGNS.index(p_obj["rashi"]) - asc_idx) % 12) + 1

    houses: Dict[str, Dict[str, Any]] = {}
    if asc_rashi in ZODIAC_SIGNS:
        try:
            from backend.reasoning.lordship import RASHI_LORDS
        except ImportError:
            from reasoning.lordship import RASHI_LORDS
        asc_idx = ZODIAC_SIGNS.index(asc_rashi)
        for h_num in range(1, 13):
            h_sign = ZODIAC_SIGNS[(asc_idx + h_num - 1) % 12]
            h_lord = RASHI_LORDS[h_sign]
            occupants = [p_name for p_name, p_obj in planets.items() if p_obj.get("house") == h_num]
            lord_house = (planets.get(h_lord) or {}).get("house")
            houses[str(h_num)] = {
                "house": h_num,
                "rashi": h_sign,
                "lord": h_lord,
                "occupants": occupants,
                "house_lord_placement": lord_house,
            }

    return {
        "ascendant": ascendant,
        "planets": planets,
        "houses": houses,
        "raw_source": "FreeAstrologyAPI"
    }


def normalize_dasha_response(
    dasha_response: Dict[str, Any],
    reference_datetime: str = None,
) -> Dict[str, Any]:
    """
    Normalizes Vimshottari Dasha payload into standardized Dasha hierarchy.
    When reference_datetime is provided, resolves active Mahadasha/Antardasha and
    their exact start/end dates from dasha_hierarchy at that reference datetime.
    """
    if not isinstance(dasha_response, dict):
        return {"current_dasha": {}, "dasha_hierarchy": {}, "raw_source": "FreeAstrologyAPI"}

    output = dasha_response.get("output", dasha_response)
    if isinstance(output, str):
        import json
        try:
            output = json.loads(output)
        except Exception:
            output = {}

    current_mahadasha = dasha_response.get("current_mahadasha") or (output.get("current_mahadasha") if isinstance(output, dict) else None)
    current_antardasha = dasha_response.get("current_antardasha") or (output.get("current_antardasha") if isinstance(output, dict) else None)
    start_date = dasha_response.get("start_date") or (output.get("start_date") if isinstance(output, dict) else None)
    end_date = dasha_response.get("end_date") or (output.get("end_date") if isinstance(output, dict) else None)
    mahadasha_start_date = None
    mahadasha_end_date = None

    hierarchy_dict = output.get("dasha_hierarchy", output) if isinstance(output, dict) else output

    if isinstance(hierarchy_dict, dict) and (reference_datetime or not (current_mahadasha and current_antardasha)):
        from datetime import datetime
        if reference_datetime:
            ref_dt = datetime.fromisoformat(reference_datetime.replace("Z", "+00:00"))
            target_dt = ref_dt.replace(tzinfo=None)
        else:
            target_dt = datetime.now()
        matched_maha = None
        for maha, antars in hierarchy_dict.items():
            if isinstance(antars, dict):
                for antar, dates in antars.items():
                    if isinstance(dates, dict):
                        st_str = dates.get("start_time") or dates.get("start")
                        et_str = dates.get("end_time") or dates.get("end")
                        if st_str and et_str:
                            try:
                                st = datetime.strptime(st_str[:19], "%Y-%m-%d %H:%M:%S")
                                et = datetime.strptime(et_str[:19], "%Y-%m-%d %H:%M:%S")
                                if st <= target_dt < et:
                                    current_mahadasha = maha
                                    current_antardasha = antar
                                    start_date = st_str
                                    end_date = et_str
                                    matched_maha = maha
                                    break
                            except Exception:
                                pass
                if matched_maha:
                    break

    if isinstance(hierarchy_dict, dict) and current_mahadasha and isinstance(hierarchy_dict.get(current_mahadasha), dict):
        spans = [
            (d.get("start_time") or d.get("start"), d.get("end_time") or d.get("end"))
            for d in hierarchy_dict[current_mahadasha].values()
            if isinstance(d, dict) and (d.get("start_time") or d.get("start")) and (d.get("end_time") or d.get("end"))
        ]
        if spans:
            mahadasha_start_date = min(s[0] for s in spans)
            mahadasha_end_date = max(s[1] for s in spans)

    res_hierarchy = hierarchy_dict if isinstance(hierarchy_dict, (dict, list)) else (output if isinstance(output, (dict, list)) else {})
    if isinstance(res_hierarchy, dict):
        if current_mahadasha:
            res_hierarchy["current_mahadasha"] = current_mahadasha
        if current_antardasha:
            res_hierarchy["current_antardasha"] = current_antardasha
        if start_date:
            res_hierarchy["start_date"] = start_date
        if end_date:
            res_hierarchy["end_date"] = end_date

    return {
        "current_mahadasha": current_mahadasha,
        "current_antardasha": current_antardasha,
        "mahadasha_start_date": mahadasha_start_date,
        "mahadasha_end_date": mahadasha_end_date,
        "start_date": start_date,
        "end_date": end_date,
        "dasha_hierarchy": res_hierarchy,
        "raw_source": "FreeAstrologyAPI"
    }


def normalize_prokerala_response(chart_svg: str) -> Dict[str, Any]:
    """
    Normalizes Prokerala SVG chart payload.
    """
    return {
        "chart_svg": chart_svg,
        "format": "svg+xml",
        "raw_source": "Prokerala"
    }
