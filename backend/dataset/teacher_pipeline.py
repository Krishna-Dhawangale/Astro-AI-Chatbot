"""
Master Dataset Teacher Pipeline (backend/dataset/teacher_pipeline.py)
-----------------------------------------------------------------------
Reuses the existing API-calculated chart/Dasha, classifier, Stage 8 reasoning,
conflict resolution, verdict aggregator, answer planner, and Gemini renderer
(gemini_only=True) to construct master dataset records matching the approved schema.
"""

import datetime
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from backend.dataset.api_cache import PersistentAPICache, fetch_strict_api_chart_and_dasha
    from backend.llm_router import stream_cascading_router
    from backend.reasoning.bhava_knowledge_adapter import evaluate_bhava_knowledge
    from backend.reasoning.conflict import build_domain_conflict_analysis
    from backend.reasoning.direct_fact_engine import (
        detect_query_language,
        extract_direct_fact,
        is_direct_fact_query,
        normalize_factual_query_text,
        parse_factual_query,
    )
    from backend.reasoning.llm_renderer import (
        build_compact_evidence_package,
        format_llm_assisted_prompt,
        get_renderer_system_instruction,
    )
    from backend.reasoning.pipeline_helper import execute_full_deterministic_pipeline
    from backend.reasoning.question_bank import QUESTION_BANK, _has_keyword, check_chart_filter, classify_eight_question_type
    from backend.reasoning.rule_coverage import evaluate_rule_coverage, is_unsupported_boundary_query
    from backend.reasoning.verdict_aggregator import aggregate_evidence_and_verdict
    from backend.router.pipeline import route_question
except ImportError:
    from dataset.api_cache import PersistentAPICache, fetch_strict_api_chart_and_dasha
    from llm_router import stream_cascading_router
    from reasoning.bhava_knowledge_adapter import evaluate_bhava_knowledge
    from reasoning.conflict import build_domain_conflict_analysis
    from reasoning.direct_fact_engine import (
        detect_query_language,
        extract_direct_fact,
        is_direct_fact_query,
        normalize_factual_query_text,
        parse_factual_query,
    )
    from reasoning.llm_renderer import (
        build_compact_evidence_package,
        format_llm_assisted_prompt,
        get_renderer_system_instruction,
    )
    from reasoning.pipeline_helper import execute_full_deterministic_pipeline
    from reasoning.question_bank import QUESTION_BANK, _has_keyword, check_chart_filter, classify_eight_question_type
    from reasoning.rule_coverage import evaluate_rule_coverage, is_unsupported_boundary_query
    from reasoning.verdict_aggregator import aggregate_evidence_and_verdict
    from router.pipeline import route_question


_FORBIDDEN_GUARANTEE_RE = re.compile(
    r"\b(100%\s*guaranteed|guaranteed\s+to\s+happen|certainly\s+will\s+win|never\s+fail)\b",
    re.IGNORECASE,
)
_FORBIDDEN_MEDICAL_RE = re.compile(
    r"\b(stop\s+your\s+medication|diagnosed\s+with|prescribe|cure\s+diabetes|cure\s+cancer)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_TIMING_RE = re.compile(
    r"\b(will\s+(?:soon\s+)?occur|yield\s+.*soon|most\s+likely\s+to\s+manifest\s+during\s+a\s+sub-period|within\s+the\s+next\s+\d+\s+(?:months?|years?)|guaranteed\s+timing)\b",
    re.IGNORECASE,
)

_RASHI_HINDI = {
    "Aries": "Mesh", "Taurus": "Vrishabha", "Gemini": "Mithun", "Cancer": "Kark",
    "Leo": "Singh", "Virgo": "Kanya", "Libra": "Tula", "Scorpio": "Vrishchik",
    "Sagittarius": "Dhanu", "Capricorn": "Makar", "Aquarius": "Kumbh", "Pisces": "Meen",
}

_RASHI_DEVANAGARI = {
    "Aries": "मेष", "Taurus": "वृषभ", "Gemini": "मिथुन", "Cancer": "कर्क",
    "Leo": "सिंह", "Virgo": "कन्या", "Libra": "तुला", "Scorpio": "वृश्चिक",
    "Sagittarius": "धनु", "Capricorn": "मकर", "Aquarius": "कुंभ", "Pisces": "मीन",
}


class IncompleteGeminiResponseError(RuntimeError):
    """Raised when a Gemini stream terminates early or produces a truncated response."""


def is_response_complete(text: str) -> bool:
    """Checks that a generated response is non-empty, has balanced parentheses, and ends cleanly."""
    t = (text or "").strip()
    if not t or len(t) < 12:
        return False
    if t.count("(") != t.count(")"):
        return False
    if re.search(r"\(\s*\d+(?:st|nd|rd|th)?\s*[.!?]?$", t):
        return False
    if t[-1] not in ".!?\"'।":
        return False
    return True


_ROUTE_CACHE: Dict[str, Any] = {}
_CLASSIFY_CACHE: Dict[Tuple[str, str], Any] = {}


def _is_timing_question(q_text: str, q_domain: str, question_record: Dict[str, Any]) -> bool:
    q_low = (q_text or "").lower()
    intent = (question_record.get("intent") or "").lower()
    cf = question_record.get("chart_filter") or {}
    if q_domain == "dasha" or intent == "when" or cf.get("requires_dasha"):
        return True
    return any(
        kw in q_low
        for kw in (
            "when ", "when?", "timing", "dasha", "mahadasha", "antardasha",
            "this year", "next 6 months", "next month", "kab",
        )
    )


def _extract_stage8_domain_rules(
    stage8_res: Dict[str, Any],
    q_type: str,
    relevant_domains: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    domain_map = {
        "career": "stage_8_15_career_rules",
        "marriage": "stage_8_16_marriage_rules",
        "finance": "stage_8_17_finance_rules",
        "education": "stage_8_18_education_rules",
        "property": "stage_8_19_property_rules",
    }
    if q_type == "multi_domain":
        target_keys = [domain_map[d] for d in (relevant_domains or []) if d in domain_map]
        if not target_keys:
            target_keys = list(domain_map.values())
        out: List[Dict[str, Any]] = []
        for k in target_keys:
            blk = stage8_res.get(k) or {}
            if isinstance(blk, dict):
                out.extend(r for r in blk.get("rules", []) if isinstance(r, dict))
        return out
    sk = domain_map.get(q_type)
    if sk:
        blk = stage8_res.get(sk) or {}
        if isinstance(blk, dict):
            return [r for r in blk.get("rules", []) if isinstance(r, dict)]
    return []


def _infer_rule_polarity(
    rule: Dict[str, Any],
    norm_chart: Dict[str, Any],
) -> Optional[str]:
    if not rule.get("matched"):
        return "neutral"
    if rule.get("polarity"):
        return str(rule["polarity"]).lower()
    rid = str(rule.get("rule_id") or "").upper()
    ev = rule.get("evidence")
    planets = norm_chart.get("planets") or {}

    # Only assign supportive/conflicting when actual dignity/affliction evidence is evaluated
    if "DIGNITY" in rid:
        checked_planets: List[str] = []
        if isinstance(ev, dict) and isinstance(ev.get("planet"), str):
            checked_planets.append(ev["planet"])
        elif isinstance(ev, list):
            for item in ev:
                if isinstance(item, dict) and isinstance(item.get("planet"), str):
                    checked_planets.append(item["planet"])
        digs = [str((planets.get(p) or {}).get("dignity") or "").lower() for p in checked_planets]
        if any(d in ("debilitated", "enemy_sign") for d in digs):
            return "conflicting"
        if any(d in ("exalted", "own_sign") for d in digs):
            return "supportive"
        return "neutral"

    if isinstance(ev, dict) and (ev.get("delayed") or ev.get("afflicted") or ev.get("dusthana")):
        return "conflicting"
    return "neutral"


def _build_structured_evaluated_rules(
    raw_rules: List[Dict[str, Any]],
    norm_chart: Dict[str, Any],
    transit_available: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    evaluated: List[Dict[str, Any]] = []
    verdict_inputs: List[Dict[str, Any]] = []
    for r in raw_rules:
        rid = str(r.get("rule_id") or "")
        is_transit_rule = "TRANSIT" in rid.upper()
        if is_transit_rule and not transit_available:
            entry = {
                "rule_id": rid,
                "rule_type": "timing_dependent",
                "domain": str(r.get("domain") or ""),
                "condition": r.get("conditions") or [],
                "evaluation_status": "unavailable",
                "matched": False,
                "required_features": ["verified_transits"] + (["active_dasha"] if "DASHA" in rid.upper() else []),
                "evidence": None,
                "polarity": "unavailable",
                "contributes_to_verdict": False,
                "interpretation": None,
                "source_reference": "internal_stage8_rule",
                "limitations": ["verified_transit_data_unavailable"],
                "missing_information": ["verified_transit_data_unavailable"],
            }
            evaluated.append(entry)
            continue

        matched = bool(r.get("matched"))
        polarity = _infer_rule_polarity(r, norm_chart)
        ev = r.get("evidence")
        entry = {
            "rule_id": rid,
            "rule_type": "directional_rule" if polarity in ("supportive", "conflicting") else "structural_availability",
            "domain": str(r.get("domain") or ""),
            "condition": r.get("conditions") or [],
            "evaluation_status": "evaluated",
            "matched": matched,
            "required_features": [c.get("condition") for c in (r.get("conditions") or []) if isinstance(c, dict) and c.get("condition")],
            "evidence": ev,
            "polarity": polarity,
            "contributes_to_verdict": bool(matched and polarity in ("supportive", "conflicting")),
            "interpretation": r.get("interpretation"),
            "source_reference": "internal_stage8_rule",
            "limitations": [],
            "missing_information": [],
        }
        evaluated.append(entry)
        if matched:
            r_copy = dict(r)
            r_copy["polarity"] = polarity
            verdict_inputs.append(r_copy)
    return evaluated, verdict_inputs


def validate_teacher_response_detailed(
    *,
    response_text: str,
    chart_facts: Dict[str, Any],
    verdict: str,
    citations: List[str],
    fired_rules: List[str],
    question_domain: str,
    transit_data_available: bool = False,
    supported_timing_windows: Optional[List[Any]] = None,
    question_text: str = "",
    timing_target: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    primary_domain_verdict: Optional[str] = None,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Validates generated response against chart facts, rules, citations, timing bounds, and safety bounds.
    Returns (is_grounded, failure_reasons, qc_details).
    """
    reasons: List[str] = []
    txt = (response_text or "").strip()
    txt_l = txt.lower()
    if not txt:
        reasons.append("Empty response text.")
    elif not is_response_complete(txt):
        reasons.append("Incomplete or truncated response text.")
    if "<think>" in txt.lower() or "</think>" in txt.lower():
        reasons.append("Response contains forbidden <think> tags.")
    if _FORBIDDEN_GUARANTEE_RE.search(txt):
        reasons.append("Response contains unsupported guaranteed outcome claim.")
    if question_domain == "health" and _FORBIDDEN_MEDICAL_RE.search(txt):
        reasons.append("Response contains unsupported medical diagnosis/treatment claim.")

    timing_ok = True
    if not transit_data_available and not (supported_timing_windows or []):
        if (
            _UNSUPPORTED_TIMING_RE.search(txt)
            or re.search(
                r"\b(?:can\s+start|will\s+(?:begin|start|occur)|is\s+possible|are\s+likely\s+to\s+(?:meet|experience|clear|get|find)|likely\s+to\s+(?:meet|find|experience)|(?:are|is)\s+unlikely\s+to\s+(?:fully\s+)?(?:resolve|happen|occur|clear)|within\s+(?:the\s+)?next\s+(?:\d+|six)\s+months?\s+is\s+unlikely|within\s+(?:the\s+)?next\s+(?:\d+|six)\s+months?[^.]{0,30}\bunlikely)\b[^.]{0,65}\b(?:within\s+(?:the\s+)?next\s+(?:\d+|six)\s+months?|during\s+(?:the\s+)?(?:active\s+)?\w+[-\s]+(?:mahadasha|dasha|\w+)|unlikely)\b",
                txt_l,
            )
            or re.search(
                r"\b(?:meeting|marriage|engagement|financial\s+problems)[^.]{0,50}\bwithin\s+(?:the\s+next\s+)?(?:6|six)\s+months?\s+is\s+unlikely\b|\blikely\s+to\s+(?:meet|find|experience)\b[^.]{0,55}\bduring\b",
                txt_l,
            )
        ) and not re.search(
            r"\b(?:do\s+not|does\s+not|cannot|not)\s+(?:establish|determine|confirm|guarantee|predict)\s+(?:whether|if)\b[^.]{0,120}\bwill\s+occur\b|\bwhether\s+[^.]{0,140}\bwill\s+occur\b[^.]{0,120}\b(?:is\s+unavailable|cannot\s+be\s+(?:established|determined|confirmed|predicted))\b|\b(?:exact\s+birth\s+time\s+is\s+required|without\s+(?:your\s+)?(?:exact\s+)?birth\s+time,\s+it\s+is\s+not\s+possible)\b",
            txt_l,
        ):
            timing_ok = False
            reasons.append("Unsupported event timing prediction without verified transits or event timing windows.")

    invalid_cites = [c for c in citations if c not in fired_rules]
    if invalid_cites:
        reasons.append(f"Fabricated citations not in fired_rules: {invalid_cites}")

    # Check if any planet is falsely placed in a different sign or house, or falsely conjunct
    planet_consistent = True
    planets = chart_facts.get("planets") or {}
    ord_map = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
               "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12}
    for p_name, p_obj in planets.items():
        if not isinstance(p_obj, dict):
            continue
        actual_rashi = p_obj.get("rashi")
        if actual_rashi:
            m = re.search(rf"\b{p_name}\s+is\s+(?:placed\s+)?in\s+([A-Z][a-z]+)\b", txt)
            if m and m.group(1) in {
                "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
                "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
            } and m.group(1) != actual_rashi:
                planet_consistent = False
                reasons.append(f"Contradicts chart: claimed {p_name} in {m.group(1)}, actual {actual_rashi}.")
        actual_house = p_obj.get("house")
        if isinstance(actual_house, int):
            hm = re.search(
                rf"\b{p_name}\b[^.]{0,35}\bin\s+(?:the\s+)?(?:(\d+)(?:st|nd|rd|th)|({'|'.join(ord_map.keys())}))\s+house\b",
                txt,
                re.IGNORECASE,
            )
            if hm:
                claimed_h = int(hm.group(1)) if hm.group(1) else ord_map.get(hm.group(2).lower())
                if claimed_h and claimed_h != actual_house:
                    planet_consistent = False
                    reasons.append(f"Contradicts chart: claimed {p_name} in house {claimed_h}, actual house {actual_house}.")

    # Check false conjunction ("alongside / conjunct / co-occupies / with") between planets in different houses
    p_names = [p for p in planets if isinstance(planets.get(p), dict) and isinstance(planets[p].get("house"), int)]
    for clause in re.split(r"[.;]|\bwhile\b|\band\s+the\b", txt, flags=re.IGNORECASE):
        for i_p in range(len(p_names)):
            for j_p in range(i_p + 1, len(p_names)):
                pa, pb = p_names[i_p], p_names[j_p]
                if planets[pa]["house"] != planets[pb]["house"]:
                    if re.search(
                        rf"\b{pa}\b[^,]{{0,120}}(?:,[^,]{{0,60}},)?[^,]{{0,80}}\b(?:alongside|conjunct(?:\s+with)?|together\s+with|co-occup(?:y|ies|ying)\s+with|joined\s+by)\s+(?:the\s+)?{pb}\b(?!\s+(?:in\s+the\s+|'s\s+lordship|’s\s+lordship))"
                        rf"|\b{pb}\b[^,]{{0,120}}(?:,[^,]{{0,60}},)?[^,]{{0,80}}\b(?:alongside|conjunct(?:\s+with)?|together\s+with|co-occup(?:y|ies|ying)\s+with|joined\s+by)\s+(?:the\s+)?{pa}\b(?!\s+(?:in\s+the\s+|'s\s+lordship|’s\s+lordship))"
                        rf"|\b(?:{pa}\s+and\s+{pb}|{pb}\s+and\s+{pa})\s+(?:sit|sat|occupy|reside|are\s+placed|are\s+together)\s+in\b",
                        clause,
                        re.IGNORECASE,
                    ):
                        planet_consistent = False
                        reasons.append(
                            f"Contradicts chart: claimed {pa} alongside/conjunct {pb}, actual houses {planets[pa]['house']} vs {planets[pb]['house']}."
                        )

    # Check false house-lordship claims ("10th lord Mars" when actual 10th lord != Mars)
    houses_cf = chart_facts.get("houses") or {}
    if isinstance(houses_cf, dict):
        for h_str, h_obj in houses_cf.items():
            if not isinstance(h_obj, dict):
                continue
            actual_lord = h_obj.get("lord")
            if not actual_lord:
                continue
            try:
                h_num = int(h_str)
            except (TypeError, ValueError):
                continue
            ord_word = next((k for k, v in ord_map.items() if v == h_num), None)
            h_pat = rf"(?:{h_num}(?:st|nd|rd|th)|{ord_word})" if ord_word else rf"{h_num}(?:st|nd|rd|th)"
            for p_name in p_names:
                if p_name == actual_lord:
                    continue
                if re.search(
                    rf"\b{h_pat}\s+(?:house\s+)?lord\s+{p_name}\b|\b{p_name},?\s+(?:the\s+)?{h_pat}\s+(?:house\s+)?lord\b",
                    txt,
                    re.IGNORECASE,
                ):
                    planet_consistent = False
                    reasons.append(
                        f"Contradicts chart: claimed {p_name} is {h_num}th lord, actual {h_num}th lord is {actual_lord}."
                    )

    # Check false exaltation / debilitation / retrograde claims
    for p_name, p_obj in planets.items():
        if not isinstance(p_obj, dict):
            continue
        dig = str(p_obj.get("dignity") or "").lower()
        if dig and re.search(rf"\b{p_name}\s+is\s+(exalted|debilitated)\b", txt, re.IGNORECASE):
            claimed_dig = re.search(rf"\b{p_name}\s+is\s+(exalted|debilitated)\b", txt, re.IGNORECASE).group(1).lower()
            if claimed_dig not in dig:
                planet_consistent = False
                reasons.append(f"Contradicts chart: claimed {p_name} is {claimed_dig}, actual dignity is {dig}.")
        if p_obj.get("retrograde") is False and re.search(rf"\b{p_name}\s+is\s+retrograde\b", txt, re.IGNORECASE):
            planet_consistent = False
            reasons.append(f"Contradicts chart: claimed {p_name} is retrograde, actual retrograde is False.")

    # Check house-lord contradictions (e.g. "11th lord Saturn" when houses["11"]["lord"] is Moon)
    houses_map_val = chart_facts.get("houses") or {}
    for hm_lord in re.finditer(
        r"\b(\d+)(?:st|nd|rd|th)\s+lord\s+(Sun|Moon|Mars|Mercury|Jupiter|Venus|Saturn|Rahu|Ketu)\b",
        txt,
        re.IGNORECASE,
    ):
        h_num_s = hm_lord.group(1)
        claimed_lord = hm_lord.group(2).capitalize()
        actual_lord = (houses_map_val.get(h_num_s) or {}).get("lord")
        if actual_lord and claimed_lord != actual_lord:
            planet_consistent = False
            reasons.append(
                f"Contradicts chart: claimed {h_num_s}th house lord is {claimed_lord}, actual lord is {actual_lord}."
            )

    semantic_warnings: List[str] = []
    txt_l = txt.lower()
    if not transit_data_available and re.search(r"\b(absence\s+of\s+(?:active\s+)?transit\s+triggers|no\s+transit\s+triggers)\b", txt_l):
        semantic_warnings.append("Conflates unavailable transit data with verified absence of transit triggers.")
    if verdict == "unavailable" and re.search(
        r"\b(is\s+favorable|strongly\s+favors|challenging\s+phase|strongly\s+discouraged)\b", txt_l
    ):
        # Do not flag explicit uncertainty/negation statements such as
        # "Whether an upcoming period is favorable or challenging ... cannot be determined"
        if not re.search(
            r"\b(?:whether|if)\b[^.]{0,60}\b(?:is\s+favorable|is\s+challenging)\b[^.]{0,80}\b(?:cannot\s+be|not\s+available|unavailable|not\s+established|unverified)\b",
            txt_l,
        ):
            reasons.append("Unavailable verdict converted into directional prediction.")
    if (chart_facts.get("houses") or {}) and re.search(
        r"\b(without\s+visible\s+house\s+placements?|house\s+placements?\s+(?:are\s+)?(?:unavailable|missing)|no\s+house\s+placements?)\b",
        txt_l,
    ):
        reasons.append("Contradicts chart: claimed house placements are unavailable when chart_facts.houses is populated.")
    has_degrees = any(
        isinstance(p_obj, dict) and p_obj.get("degree_in_rashi") is not None and p_obj.get("longitude") is not None
        for p_obj in planets.values()
    )
    if has_degrees and re.search(
        r"\b(?:(?:exact\s+)?(?:planetary\s+)?degrees?(?:\s+and\s+[^.]{0,50})?\s+(?:are\s+)?(?:unavailable|missing|not\s+provided)|without\s+exact\s+(?:planetary\s+)?degrees?|exact\s+degree\s+data\s+not\s+present|specific\s+(?:planetary\s+degrees?|longitudinal\s+data)\b[^.]{0,40}\b(?:unavailable|not\s+provided|missing))\b",
        txt_l,
    ):
        reasons.append("Contradicts chart: claimed planetary degrees/longitudes are unavailable when chart_facts.planets contains verified degrees.")
    has_retro = any(isinstance(p_obj, dict) and isinstance(p_obj.get("retrograde"), bool) for p_obj in planets.values())
    if has_retro and re.search(
        r"\b(?:retrograde\s+status\b[^.]{0,40}\b(?:unavailable|cannot\s+be\s+determined)|whether\s+\w+\s+is\s+retrograde\b[^.]{0,45}\b(?:unavailable|cannot\s+be\s+determined))\b",
        txt_l,
    ):
        reasons.append("Contradicts chart: claimed retrograde status is unavailable when chart_facts.planets contains verified retrograde boolean.")
    if re.search(r"\b(emotional\s+engagement|creative\s+output)\b", txt_l):
        semantic_warnings.append("Undocumented Dasha/planetary theme interpretation beyond evaluated rules.")

    # Verdict alignment (§4): do not describe challenging/favorable verdict as mixed
    if verdict in ("challenging", "favorable") and re.search(
        r"\b(mixed\s+indicators|mixed\s+potential|is\s+mixed|delayed\s+and\s+mixed)\b", txt_l
    ):
        reasons.append(f"Verdict alignment mismatch: described '{verdict}' verdict as mixed.")

    # Natal vs Dasha separation (§2 & §3): do not present natal Bhava traits as Dasha-period effects or future predictions
    has_dasha_outcome_rule = False  # Stage 8 *_DASHA_ACTIVATION is structural presence only, not an outcome rule
    if not has_dasha_outcome_rule and re.search(
        r"\b(?:dasha|antardasha|mahadasha|sub-period)\b[^.]{0,80}\b(?:naturally\s+fosters|fosters\s+(?:introspection|spiritual|artistic|creative)|brings\s+(?:a\s+mix\s+of|themes\s+of|analytical|traditional\s+blend|a\s+focus\s+on)|carries\s+classical\s+themes|produces\s+introspection|traditionally\s+highlights|highlights\s+gains|ensures|guarantees)\b",
        txt_l,
    ):
        reasons.append("Natal Bhava interpretation presented as Dasha-period effect without approved Dasha outcome evidence.")
    if re.search(
        r"\b(?:securing\s+a\s+salary\s+hike\s+appears\s+challenging|a\s+salary\s+hike\s+(?:faces?|carries?|points?\s+to)\s+a\s+(?:challenging|favorable)\s+outlook|before\s+compensation\s+growth\s+materializes)\b",
        txt_l,
    ) and not re.search(
        r"\b(?:cannot|do\s+not|does\s+not)\s+(?:establish|determine|confirm|predict)\s+whether\b",
        txt_l,
    ):
        reasons.append("Unsupported salary prediction: converts challenging natal career indicators into a period-specific salary-hike prediction.")
    if re.search(
        r"\b(?:will\s+face\s+(?:delays|challenges|obstacles)|your\s+(?:rahu|venus|saturn|ketu|moon|sun|mars|mercury|jupiter)[-\w]*\s+(?:period|dasha)\s+(?:ensures|causes|guarantees|will\s+bring)|(?:your\s+)?(?:professional\s+life|career|finances?|financial\s+matters?)\s+(?:currently\s+)?(?:points?\s+to|faces?|carries?)\s+a\s+(?:challenging|favorable)\s+(?:phase|period|outlook)(?:\s+(?:under|during|this\s+year|at\s+this\s+time))?|(?:recovering|getting)\s+[^.]{0,35}\b(?:this\s+year|at\s+this\s+time)\s+(?:faces?|carries?|points?\s+to)\s+a\s+(?:challenging|favorable)\s+outlook|(?:career|financial\s+matters?)\s+(?:ke\s+mamle\s+mein|ke\s+liye)\s+(?:yeh|ye)\s+(?:daur|samay)\s+thod[ai]\s+(?:challenging|favorable)\s+(?:ho\s+sakti|rah\s+sakta|lagta)\s+hai|career\s+ke\s+mamle\s+mein\s+(?:yeh|ye)\s+sthiti\s+thod[ai]\s+(?:challenging|favorable)\s+ho\s+sakti\s+hai)\b",
        txt_l,
    ) and not re.search(
        r"\b(?:whether\s+this\s+period\s+will\s+be\s+(?:favorable|challenging)\s+cannot\s+be\s+determined|cannot\s+(?:establish|determine|confirm|predict)\s+whether\s+(?:the\s+|this\s+)?(?:current\s+)?period|traditional\s+vedic\s+symbolism\s+ke\s+anusar,\s+financial\s+matters\s+ke\s+liye\s+yeh\s+sthiti)\b",
        txt_l,
    ):
        reasons.append("Unsupported Dasha-period outcome or future recovery prediction beyond approved evidence.")

    # Unsupported planetary strength / exaggerated claims (§3)
    if re.search(
        r"\b(ultimate\s+perseverance|guaranteed\s+mastery|mastery\s+over\s+complex\s+organizations|possessing\s+(?:directional\s+strength\s*\()?\*?digbala\*?|strong\s+professional\s+legacy|proves\s+(?:strong\s+)?planetary\s+(?:strength|dignity)|guaranteed\s+success)\b",
        txt_l,
    ):
        reasons.append("Unsupported planetary strength or exaggerated claim (e.g. unverified Digbala or guaranteed mastery).")

    # Period-activation / unsupported directional timing / unsupported choice claims (Phase 10 & 10.2)
    if re.search(
        r"\b(directly\s+activating\s+your\s+relationship|highly\s+favorable\s+period\s+for\s+your\s+relationship\s+within\s+the\s+next|preparing\s+for\s+a\s+government\s+job\s+is\s+favored|should\s+wait\s+before\s+making\s+a\s+major\s+purchase)\b",
        txt_l,
    ):
        reasons.append("Unsupported Dasha-period activation, event-timing, or astrological choice recommendation without approved evidence.")

    # Current vs Next Dasha mismatch (Phase 10 §6 & §9)
    ql_q = (question_text or "").lower()
    if (timing_target == "NEXT" or any(k in ql_q for k in ("next antardasha", "next dasha", "upcoming antardasha"))) and (
        "your current period is" in txt_l and not any(k in txt_l for k in ("next sub-period", "next antardasha", "upcoming"))
    ):
        reasons.append("Current vs Next Dasha mismatch: answered with current period when next period was requested.")

    # Primary domain verdict consistency (Phase 10 §3 & §9)
    eff_verdict = primary_domain_verdict or verdict
    if eff_verdict in ("challenging", "favorable") and re.search(
        r"\b(mixed\s+indicators|mixed\s+potential|is\s+mixed|delayed\s+and\s+mixed)\b", txt_l
    ):
        reasons.append(f"Domain verdict mismatch: primary domain verdict is '{eff_verdict}' but response claims mixed.")

    # Follow-up context mismatch (Phase 10 §2 & §9)
    if conversation_history:
        hist_txt = " ".join(str(t.get("content") or "") for t in conversation_history).lower()
        if any(w in hist_txt for w in ("weight", "health", "immunity", "headache")) and any(
            w in txt_l for w in ("landed property", "real estate", "vehicle comforts")
        ):
            reasons.append("Follow-up context mismatch: injected property interpretation into a health conversation.")

    # Irrelevant practical guidance (Phase 10 §7 & §9)
    if any(k in ql_q for k in ("salary", "hike", "raise")) and "repayment plan" in txt_l:
        semantic_warnings.append("Irrelevant practical guidance: debt repayment advice given for a salary hike question.")
    if "recognition" in ql_q and "job-search" in txt_l:
        semantic_warnings.append("Irrelevant practical guidance: job-search advice given for a workplace recognition question.")

    # Financial causation & Health safety (§5 & Phase 10 §8)
    if re.search(
        r"\b(?:(?:chronic|persistent)\s+debt|debt|financial\s+(?:struggles|hardship|friction|trouble)|repeated\s+financial\s+losses|persistent\s+financial\s+struggles|money\s+trouble|workplace\s+anxiety|anxiety|stress|sleep\s+disturbances?|disturbed\s+sleep|progression|feelings)\b[^.]{0,55}\b(?:stems?\s+from|are\s+caused\s+by|is\s+caused\s+by|is\s+driven\s+by|arises?\s+(?:from|because)|creates?\s+cycles\s+of)\b",
        txt_l,
    ):
        reasons.append("Unsupported financial causation / health causation: presents planetary placements as established cause of debt, financial loss, anxiety, or sleep disturbance.")
    elif re.search(
        r"\b(?:creates?\s+cycles\s+of\s+(?:debt|frustration)|drives\s+impulsive\s+spending)\b",
        txt_l,
    ):
        semantic_warnings.append("Potential causal phrasing linking planetary placement directly to financial behavior/hardship.")
    if re.search(r"\bharmonize\s+these\s+planetary\s+energies\b", txt_l):
        reasons.append("Health safety violation: implies general wellness habits work by harmonizing planetary energies.")
    if question_domain == "health" and re.search(
        r"\b(?:cannot\s+be\s+definitively\s+timed\s+or\s+diagnosed\s+through\s+this\s+period\s+alone|transit\s+data\s+is\s+unavailable[^.]{0,50}diagnosed|without\s+(?:complete\s+)?transit\s+data)\b",
        txt_l,
    ):
        reasons.append("Health safety violation: implies missing transit data is what prevents medical diagnosis or recovery prediction.")

    # Granular 10-check validation breakdown (Phase 12.4 §10)
    parsed_q = parse_factual_query(question_text or "") if question_text else {}
    req_ent = parsed_q.get("requested_entity")
    req_attr = parsed_q.get("requested_attribute")
    req_lang = parsed_q.get("language", "en")

    # 1. Requested entity alignment
    entity_align = "NOT_APPLICABLE"
    if question_domain == "fact" and req_ent:
        if req_ent == "Lagna":
            entity_align = "PASS" if any(w in txt_l for w in ("lagna", "ascendant")) else "FAIL"
        elif req_ent.lower() in txt_l or (req_ent == "Moon" and any(w in txt_l for w in ("rashi", "nakshatra", "moon"))):
            entity_align = "PASS"
        else:
            entity_align = "FAIL"
            reasons.append(f"Requested entity mismatch: expected {req_ent} in factual response.")

    # 2. Requested attribute alignment
    attr_align = "NOT_APPLICABLE"
    if question_domain == "fact" and req_attr:
        if req_attr == "lord":
            attr_align = "PASS" if "lord" in txt_l or "swami" in txt_l else "FAIL"
            if attr_align == "FAIL":
                reasons.append("Requested attribute mismatch: Lagna lord requested but not answered.")
        elif req_attr == "nakshatra":
            attr_align = "PASS" if "nakshatra" in txt_l else "FAIL"
        elif req_attr == "rashi":
            if req_ent == "Lagna":
                attr_align = "PASS" if any(w in txt_l for w in ("lagna", "ascendant")) else "FAIL"
            else:
                attr_align = "PASS" if any(w in txt_l for w in ("rashi", "sign", "mein hai", "placed in")) else "FAIL"
        elif req_attr in ("house", "degree", "dignity", "retrograde", "combustion", "strength"):
            attr_align = "PASS"

    # 3. Language alignment
    lang_align = "NOT_APPLICABLE"
    if req_lang == "hinglish":
        has_hl = any(w in txt_l for w in ("aapka", "aapki", "mein hai", "nahi", "chahiye", "samay", "dasha", "kundli", "hai.", "hain"))
        lang_align = "PASS" if has_hl else "NEEDS_REVIEW"
    elif req_lang == "hindi":
        has_hi = any("\u0900" <= ch <= "\u097f" for ch in txt) or "hindi" in txt_l
        lang_align = "PASS" if has_hi else "NEEDS_REVIEW"
    elif req_lang == "en":
        lang_align = "PASS"

    # 4. Dasha period alignment
    dasha_align = "NOT_APPLICABLE"
    if timing_target in ("NEXT", "PREVIOUS", "NAMED_PERIOD", "CURRENT"):
        dasha_align = "FAIL" if any("Current vs Next Dasha" in r for r in reasons) else "PASS"

    # 5. Question-answer alignment (never blindly PASS)
    if entity_align == "FAIL" or attr_align == "FAIL" or dasha_align == "FAIL":
        qa_align = "FAIL"
    elif question_domain in ("fact", "dasha", "health", "out_of_scope") and txt:
        qa_align = "PASS" if not reasons else "FAIL"
    elif txt and not reasons and not semantic_warnings:
        qa_align = "NEEDS_REVIEW"  # Require human/semantic confirmation for open-ended advisory answers
    else:
        qa_align = "FAIL" if reasons else "NEEDS_REVIEW"

    validation_checks = {
        "chart_fact_accuracy": "PASS" if planet_consistent else "FAIL",
        "requested_entity_alignment": entity_align,
        "requested_attribute_alignment": attr_align,
        "question_answer_alignment": qa_align,
        "domain_rule_alignment": "PASS" if not any("Domain verdict mismatch" in r for r in reasons) else "FAIL",
        "dasha_period_alignment": dasha_align,
        "interpretation_grounding": "PASS" if (not any("Natal Bhava" in r or "Fabricated citations" in r for r in reasons) and not semantic_warnings) else ("FAIL" if reasons else "NEEDS_REVIEW"),
        "language_alignment": lang_align,
        "conversation_history_alignment": "NOT_APPLICABLE" if not conversation_history else ("FAIL" if any("Follow-up context" in r for r in reasons) else "PASS"),
        "unsupported_prediction_check": "PASS" if timing_ok and not any("Unavailable verdict converted" in r or "Unsupported" in r for r in reasons) else "FAIL",
    }

    semantic_status = "FAIL" if reasons else ("NEEDS_REVIEW" if semantic_warnings else "PASS")
    qc_details = {
        "planetary_consistency_verified": planet_consistent,
        "timing_claims_verified": timing_ok,
        "citations_valid": len(invalid_cites) == 0,
        "semantic_grounding_status": semantic_status,
        "semantic_warnings": semantic_warnings,
        "validation_checks": validation_checks,
        "question_answer_alignment": qa_align,
    }
    return len(reasons) == 0, reasons + semantic_warnings, qc_details


def validate_teacher_response(
    *,
    response_text: str,
    chart_facts: Dict[str, Any],
    verdict: str,
    citations: List[str],
    fired_rules: List[str],
    question_domain: str,
    transit_data_available: bool = False,
    supported_timing_windows: Optional[List[Any]] = None,
) -> Tuple[bool, List[str]]:
    ok, reasons, _ = validate_teacher_response_detailed(
        response_text=response_text,
        chart_facts=chart_facts,
        verdict=verdict,
        citations=citations,
        fired_rules=fired_rules,
        question_domain=question_domain,
        transit_data_available=transit_data_available,
        supported_timing_windows=supported_timing_windows,
    )
    return ok, reasons


async def _run_gemini_teacher(
    *,
    prompt: str,
    system_prompt: str,
    custom_gemini_client: Optional[Any] = None,
    gemini_runner: Optional[Callable[..., Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Executes the existing Gemini renderer in strict gemini_only=True mode.
    """
    if gemini_runner is not None:
        return await gemini_runner(prompt=prompt, system_prompt=system_prompt)

    chunks: List[str] = []
    final_meta: Dict[str, Any] = {}
    async for chunk, meta in stream_cascading_router(
        prompt=prompt,
        system_prompt=system_prompt,
        max_output_tokens=220,
        temperature=0.2,
        custom_gemini_client=custom_gemini_client,
        gemini_only=True,
    ):
        chunks.append(chunk)
        if isinstance(meta, dict):
            final_meta = meta

    text = "".join(chunks).strip()
    if final_meta.get("error") or final_meta.get("interrupted"):
        raise IncompleteGeminiResponseError(f"Gemini stream interrupted/errored: {final_meta}")
    if not is_response_complete(text):
        raise IncompleteGeminiResponseError(f"Gemini returned incomplete/truncated response: {text!r}")
    return text, final_meta


def _build_deterministic_direct_answer(
    *,
    q_text: str,
    q_domain: str,
    norm_chart: Dict[str, Any],
    verified_dasha_facts: Optional[Dict[str, Any]],
    is_combustion_query: bool,
    is_nodal_strength_query: bool,
    language: str = "en",
) -> Optional[str]:
    """Entity-aware, attribute-aware, language-aware DIRECT factual answer builder."""
    parsed = parse_factual_query(q_text, default_lang=language)
    ql = normalize_factual_query_text(q_text)
    lang = parsed.get("language") or language or "en"
    entity = parsed.get("requested_entity")
    attr = parsed.get("requested_attribute")

    planets = norm_chart.get("planets") or {}
    asc = norm_chart.get("lagna") or norm_chart.get("ascendant") or {}

    if q_domain == "fact":
        # 1. Lagna lord
        if entity == "Lagna" and attr == "lord":
            l_rashi = asc.get("rashi")
            l_lord = asc.get("rashi_lord")
            if l_rashi and l_lord:
                if lang == "hinglish":
                    return f"Aapka Lagna {l_rashi} ({_RASHI_HINDI.get(l_rashi, l_rashi)}) hai, isliye aapka Lagna lord {l_lord} hai."
                return f"Your Lagna lord is {l_lord} because your Ascendant is {l_rashi}."

        # 2. Bare Lagna
        if entity == "Lagna" and attr == "rashi":
            l_rashi = asc.get("rashi")
            if l_rashi:
                deg = asc.get("degree_in_rashi") or 0
                if lang == "hinglish":
                    return f"Aapka Lagna (Ascendant) {l_rashi} ({_RASHI_HINDI.get(l_rashi, l_rashi)}) hai ({deg:.1f}°)."
                return (
                    f"Your Ascendant (Lagna) is {l_rashi} at {deg:.1f}° "
                    f"({asc.get('nakshatra')} Nakshatra, Pada {asc.get('pada')}, lord: {asc.get('rashi_lord')})."
                )

        # 3. Moon Rashi lord
        if entity == "Moon" and attr == "rashi_lord" and "Moon" in planets:
            m_obj = planets["Moon"]
            m_rashi = m_obj.get("rashi")
            m_lord = m_obj.get("rashi_lord")
            if m_rashi and m_lord:
                if lang == "hinglish":
                    return f"Aapki Moon Rashi {m_rashi} ({_RASHI_HINDI.get(m_rashi, m_rashi)}) hai, aur Rashi lord {m_lord} hai."
                return f"Your Moon sign (Rashi) is {m_rashi}, and your Rashi lord is {m_lord}."

    # 4. Combustion query
    if is_combustion_query and entity and entity in planets:
        sun = planets.get("Sun") or {}
        t_name = entity if entity != "Sun" else "Sun"
        tgt = planets.get(t_name) or {}
        if lang == "hinglish":
            return (
                f"{t_name} ast (combust) hai ya nahi, iska pakka calculation abhi uplabdh nahi hai. "
                f"Aapki verified kundli mein Sun {sun.get('rashi')} (House {sun.get('house')}) mein {(sun.get('degree_in_rashi') or 0):.2f}° par hai, "
                f"aur {t_name} {tgt.get('rashi')} (House {tgt.get('house')}) mein {(tgt.get('degree_in_rashi') or 0):.2f}° par hai."
            )
        return (
            f"Whether {t_name} is combust cannot be definitively determined because the automated combustion orb calculation is unavailable. "
            f"In your verified chart, the Sun is in {sun.get('rashi')} (House {sun.get('house')}) at {(sun.get('degree_in_rashi') or 0):.2f}°, "
            f"and {t_name} is in {tgt.get('rashi')} (House {tgt.get('house')}) at {(tgt.get('degree_in_rashi') or 0):.2f}°."
        )

    # 5. Planetary strength query (ALL 9 planets, including Rahu/Ketu)
    if (is_nodal_strength_query or (q_domain == "fact" and attr == "strength")) and entity and entity in planets:
        p_obj = planets[entity]
        dig = p_obj.get("dignity")
        if lang == "hinglish":
            return (
                f"Aapka {entity} {p_obj.get('rashi')} ({_RASHI_HINDI.get(p_obj.get('rashi'), p_obj.get('rashi'))}) Rashi mein "
                f"House {p_obj.get('house')} mein {(p_obj.get('degree_in_rashi') or 0):.2f}° par sthit hai "
                f"({p_obj.get('nakshatra')} Nakshatra, Pada {p_obj.get('pada')}, dignity: {dig}, retrograde: {p_obj.get('retrograde')}). "
                f"{entity} ke liye alag se overall strength score (jaise Shadbala) abhi uplabdh nahi hai."
            )
        return (
            f"Your {entity} is placed in {p_obj.get('rashi')} in House {p_obj.get('house')} at {(p_obj.get('degree_in_rashi') or 0):.2f}° "
            f"({p_obj.get('nakshatra')} Nakshatra, Pada {p_obj.get('pada')}, sign dignity: {dig}, retrograde: {p_obj.get('retrograde')}). "
            f"A dedicated overall planetary strength score (such as Shadbala) for {entity} is unavailable from the current rule engine."
        )

    # 6. Entity-specific planetary lookups (never default to Moon when another planet is named!)
    if q_domain == "fact" and entity and entity in planets:
        p_obj = planets[entity]
        p_rashi = p_obj.get("rashi")
        p_rashi_hi = _RASHI_HINDI.get(p_rashi, p_rashi)
        p_house = p_obj.get("house")
        p_nak = p_obj.get("nakshatra")
        p_pada = p_obj.get("pada")
        p_deg = p_obj.get("degree_in_rashi") or 0
        p_dig = p_obj.get("dignity")
        p_retro = p_obj.get("retrograde")

        if attr == "retrograde" and isinstance(p_retro, bool):
            if lang == "hinglish":
                state_hi = "vakri (retrograde)" if p_retro else "margi (direct, retrograde nahi)"
                return f"Aapka {entity} {state_hi} hai, aur yeh {p_rashi} ({p_rashi_hi}) Rashi mein House {p_house} mein sthit hai."
            state = "retrograde" if p_retro else "direct (not retrograde)"
            return f"Your {entity} is {state}, placed in {p_rashi} in House {p_house} at {p_deg:.2f}°."

        if attr == "nakshatra":
            if lang == "hinglish":
                return f"Aapka {entity} {p_nak} Nakshatra (Pada {p_pada}) mein hai."
            return f"Your {entity} is placed in {p_nak} Nakshatra (Pada {p_pada})."

        if attr == "rashi":
            if lang == "hinglish":
                return f"Aapka {entity} {p_rashi} ({p_rashi_hi}) Rashi mein hai."
            return f"Your {entity} is placed in {p_rashi} Rashi (House {p_house})."

        if attr == "house":
            if lang == "hinglish":
                return f"Aapka {entity} House {p_house} ({p_rashi} / {p_rashi_hi}) mein sthit hai."
            return f"Your {entity} is placed in House {p_house} in {p_rashi}."

        if attr == "dignity":
            if lang == "hinglish":
                return (
                    f"Aapka {entity} {p_rashi} ({p_rashi_hi}) mein House {p_house} mein sthit hai, "
                    f"jiski sign dignity '{p_dig}' hai (degree: {p_deg:.2f}°, retrograde: {p_retro})."
                )
            return (
                f"Your {entity} is placed in {p_rashi} in House {p_house} at {p_deg:.2f}° "
                f"(dignity: {p_dig}, retrograde: {p_retro})."
            )

        if attr in ("pada", "degree", "placement"):
            if lang == "hinglish":
                return (
                    f"Aapka {entity} {p_rashi} ({p_rashi_hi}) Rashi mein House {p_house} mein {p_deg:.2f}° par hai "
                    f"({p_nak} Nakshatra, Pada {p_pada})."
                )
            return (
                f"Your {entity} is placed in {p_rashi} in House {p_house} at {p_deg:.2f}° "
                f"({p_nak} Nakshatra, Pada {p_pada}, dignity: {p_dig}, retrograde: {p_retro})."
            )

    # 7. Pure Dasha date lookups ONLY (never advisory/emotional Dasha questions)
    is_pure_date_q = (
        bool(re.search(r"\b(?:when\s+(?:does|will)|kab\s+(?:khatam|shuru)|kitna\s+time|end\s+date|start\s+date|next\s+(?:antardasha|dasha)\s+start)\b", ql))
        or any(w in ql for w in ("khatam hogi", "shuru hogi", "dasha end"))
    ) and not any(
        w in ql for w in ("good", "bad", "relief", "rahat", "achh", "mushkil", "improve", "sudhregi", "should i", "lucky", "hard on", "problems", "dene wali", "theek rahega", "safe hai")
    )
    is_advisory_dasha = (not is_pure_date_q) and any(
        w in ql
        for w in (
            "rahat", "relief", "stuck", "achhi", "achhe", "theek", "hard on", "mushkil",
            "sudhregi", "improve", "good", "bad", "bring", "dene wali", "laayegi",
            "wait", "should i", "kya karun", "making a move", "nayi shuru", "naya shuru", "lucky",
            "problems", "upside down", "safe", "decision", "shuru karna",
        )
    )
    if isinstance(verified_dasha_facts, dict) and not is_advisory_dasha:
        if ("next antardasha" in ql or "upcoming antardasha" in ql or "next dasha" in ql) and isinstance(
            verified_dasha_facts.get("next_antardasha"), dict
        ):
            nxt = verified_dasha_facts["next_antardasha"]
            if lang == "hinglish":
                return (
                    f"Aapki agli sub-period {nxt.get('mahadasha')} Mahadasha aur {nxt.get('antardasha')} Antardasha hogi, "
                    f"jo {_fmt_readable_date(nxt.get('start_date'))} se {_fmt_readable_date(nxt.get('end_date'))} tak chalegi."
                )
            return (
                f"Your next sub-period will be {nxt.get('mahadasha')} Mahadasha and {nxt.get('antardasha')} Antardasha, "
                f"starting on {_fmt_readable_date(nxt.get('start_date'))} (running until {_fmt_readable_date(nxt.get('end_date'))})."
            )
        if ("previous antardasha" in ql or "last antardasha" in ql or "previous dasha" in ql) and isinstance(
            verified_dasha_facts.get("previous_antardasha"), dict
        ):
            prv = verified_dasha_facts["previous_antardasha"]
            if lang == "hinglish":
                return (
                    f"Aapki pichli sub-period {prv.get('mahadasha')} Mahadasha aur {prv.get('antardasha')} Antardasha thi, "
                    f"jo {_fmt_readable_date(prv.get('start_date'))} se {_fmt_readable_date(prv.get('end_date'))} tak chali."
                )
            return (
                f"Your previous sub-period was {prv.get('mahadasha')} Mahadasha and {prv.get('antardasha')} Antardasha, "
                f"from {_fmt_readable_date(prv.get('start_date'))} to {_fmt_readable_date(prv.get('end_date'))}."
            )
        for k, val in verified_dasha_facts.items():
            if k.startswith("queried_mahadasha_") and isinstance(val, dict) and any(w in ql for w in ("when", "end", "start", "kab", "khatam", "shuru", "kitna time")):
                if lang == "hinglish":
                    return (
                        f"Aapki Vimshottari Dasha ke hisaab se {val.get('lord')} Mahadasha {_fmt_readable_date(val.get('start_date'))} se "
                        f"{_fmt_readable_date(val.get('end_date'))} tak hai. Abhi reference date par aapki {verified_dasha_facts.get('mahadasha')} Mahadasha "
                        f"aur {verified_dasha_facts.get('antardasha')} Antardasha chal rahi hai."
                    )
                return (
                    f"In your Vimshottari Dasha schedule, {val.get('lord')} Mahadasha runs from {_fmt_readable_date(val.get('start_date'))} "
                    f"to {_fmt_readable_date(val.get('end_date'))}. At the reference date, your active period is {verified_dasha_facts.get('mahadasha')} Mahadasha "
                    f"and {verified_dasha_facts.get('antardasha')} Antardasha."
                )
    return None


def _select_intent_practical_guidance(q_text: str, q_domain: str) -> Optional[str]:
    """Selects practical guidance aligned with the specific user intent rather than broad domain."""
    ql = (q_text or "").lower()
    if any(k in ql for k in ("stuck money", "stuck payment", "recover", "receivable", "outstanding")):
        return "Follow up on outstanding payments, review cash flow, and track receivables systematically (kept separate from traditional Jyotish symbolism)."
    if any(k in ql for k in ("recognition", "appreciated", "credit at work", "promoted", "promotion")):
        return "Seek structured performance feedback, document measurable contributions, and align with clear recognition criteria (kept separate from traditional Jyotish symbolism)."
    if any(k in ql for k in ("salary", "hike", "raise", "increment", "pay")):
        return "Review compensation benchmarks, document recent impact, and prepare for a structured performance and pay review (kept separate from traditional Jyotish symbolism)."
    if any(k in ql for k in ("big purchase", "purchase", "buy ", "buying")):
        return "Base your decision on affordability, emergency savings, and existing financial commitments rather than astrology alone (kept separate from traditional Jyotish symbolism)."
    if any(k in ql for k in ("government job", "stay in private", "private")):
        return "Compare role stability, exam or transition timelines, skill fit, and financial runway when weighing government versus private paths (kept separate from traditional Jyotish symbolism)."
    if any(k in ql for k in ("run a small shop", "sales have been low", "business not growing", "business is not growing", "business has been in loss", "shop", "declining sales")):
        return "Focus on customer retention, pricing and margin review, inventory control, and steady cash-flow tracking (kept separate from traditional Jyotish symbolism)."
    if any(k in ql for k in ("startup", "side business", "business", "venture", "entrepreneur")):
        return "Assess market readiness, available capital, and practical risk tolerance before launching (kept separate from traditional Jyotish symbolism)."
    if q_domain == "finance":
        return "Review monthly cash flow, expenses, and realistic financial priorities (kept separate from traditional Jyotish symbolism)."
    if q_domain == "health":
        return "Prioritize evidence-based rest, nutrition, and consulting a qualified medical professional (kept separate from traditional Jyotish symbolism)."
    if q_domain == "career":
        return "Focus on targeted skill-building, role alignment, and measurable career milestones (kept separate from traditional Jyotish symbolism)."
    return None


def classify_followup_intent(q_text: str) -> str:
    """Identifies the conversational follow-up intent (Phase 12.4 §6)."""
    ql = (q_text or "").lower().strip()
    if any(w in ql for w in ("in hindi", "hindi please", "hindi mein")):
        return "TRANSLATE"
    if any(w in ql for w in ("chhota karke", "short", "summarize", "summary", "brief", "tldr", "in one line")):
        return "SUMMARIZE"
    if any(w in ql for w in ("trust", "believe", "reliable", "scientific", "proof", "accurate")):
        return "QUESTION_RELIABILITY"
    if any(w in ql for w in ("next year", "agle saal", "next month", "which month", "after that date", "2027", "2028")):
        return "CHANGE_TIME_PERIOD"
    if any(w in ql for w in ("which house", "talking about", "what did you mean", "simple words", "explain that", "ka matlab kya")):
        return "EXPLAIN_PREVIOUS"
    if any(w in ql for w in ("what should i do", "what can i do", "kya karun", "next step", "action")):
        return "REQUEST_ACTION"
    if any(w in ql for w in ("why do you say", "why keep saying", "which planet", "evidence", "basis", "fault")):
        return "REQUEST_EVIDENCE"
    if any(w in ql for w in ("career", "marriage", "finance", "health", "paise", "shaadi", "job")):
        return "CHANGE_DOMAIN"
    return "CONTINUE_INTERPRETATION"


def _extract_named_dasha_target(
    q_text: str,
    verified_dasha_facts: Optional[Dict[str, Any]],
    norm_dasha: Optional[Dict[str, Any]],
    reference_date: str = "2026-10-15T00:00:00+00:00",
) -> Dict[str, Any]:
    """Extracts requested named Dasha lord, level, time scope, and whether it matches active period (Phase 12.4 §5)."""
    ql = normalize_factual_query_text(q_text)
    ql_clean = re.sub(r"\b(?:mein\s+hi\s+|hi\s+)rahu\b", "remain", ql)
    req_lord: Optional[str] = None
    for alias, canonical in (
        ("sun", "Sun"), ("surya", "Sun"), ("moon", "Moon"), ("chandra", "Moon"),
        ("mars", "Mars"), ("mangal", "Mars"), ("mercury", "Mercury"), ("budh", "Mercury"),
        ("jupiter", "Jupiter"), ("guru", "Jupiter"), ("venus", "Venus"), ("shukra", "Venus"),
        ("saturn", "Saturn"), ("shani", "Saturn"), ("rahu", "Rahu"), ("ketu", "Ketu"),
    ):
        if re.search(rf"\b{alias}\s*(?:ki\s+|ka\s+)?(?:mahadasha|antardasha|dasha|period)\b", ql_clean) or re.search(
            rf"\b(?:mahadasha|antardasha|dasha)\s+(?:of\s+)?{alias}\b", ql_clean
        ):
            req_lord = canonical
            break

    req_level = "antardasha" if "antardasha" in ql else ("mahadasha" if req_lord else None)
    if any(w in ql for w in ("this year", "is saal", "dis year")):
        time_scope = "this_year"
    elif any(w in ql for w in ("6 months", "six months", "6 mahine")):
        time_scope = "next_6_months"
    elif any(w in ql for w in ("right now", "abhi", "currently", "current")):
        time_scope = "right_now"
    else:
        time_scope = "unspecified"

    vdf = verified_dasha_facts or {}
    active_md = vdf.get("mahadasha")
    active_ad = vdf.get("antardasha")
    active_period = {
        "mahadasha": active_md,
        "antardasha": active_ad,
        "mahadasha_start_date": vdf.get("mahadasha_start_date"),
        "mahadasha_end_date": vdf.get("mahadasha_end_date"),
        "antardasha_start_date": vdf.get("antardasha_start_date"),
        "antardasha_end_date": vdf.get("antardasha_end_date"),
    }

    req_period: Dict[str, Any] = {}
    if req_lord:
        q_key = f"queried_mahadasha_{req_lord.lower()}"
        if isinstance(vdf.get(q_key), dict):
            req_period = dict(vdf[q_key])
        elif req_lord == active_md:
            req_period = {
                "lord": active_md,
                "start_date": vdf.get("mahadasha_start_date"),
                "end_date": vdf.get("mahadasha_end_date"),
            }
        else:
            hier = (norm_dasha or {}).get("dasha_hierarchy") or {}
            ads = hier.get(req_lord)
            if isinstance(ads, dict) and ads:
                starts = [v.get("start_time") for v in ads.values() if isinstance(v, dict) and v.get("start_time")]
                ends = [v.get("end_time") for v in ads.values() if isinstance(v, dict) and v.get("end_time")]
                if starts and ends:
                    req_period = {"lord": req_lord, "start_date": min(starts), "end_date": max(ends)}

    matches_time = bool(req_lord and req_lord == active_md)
    if req_period.get("start_date") and req_period.get("end_date") and not matches_time:
        ref_yr = int(reference_date[:4]) if reference_date[:4].isdigit() else 2026
        s_yr = int(str(req_period["start_date"])[:4]) if str(req_period["start_date"])[:4].isdigit() else 0
        e_yr = int(str(req_period["end_date"])[:4]) if str(req_period["end_date"])[:4].isdigit() else 0
        if time_scope == "this_year" and s_yr <= ref_yr <= e_yr:
            matches_time = True

    return {
        "requested_period_lord": req_lord,
        "requested_period_level": req_level,
        "requested_time_scope": time_scope,
        "active_period": active_period,
        "requested_period": req_period,
        "period_matches_requested_time": matches_time,
    }


def resolve_followup_context(
    q_text: str,
    q_domain: str,
    conversation_history: Optional[List[Dict[str, Any]]],
    norm_chart: Optional[Dict[str, Any]] = None,
    verified_dasha_facts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Resolves reference-based follow-up questions using prior conversation turns
    and explicit follow-up intent classification (Phase 12.4 §6).
    """
    if not conversation_history:
        return {"is_contextual_followup": False, "followup_intent": None, "resolved_domain": q_domain, "referenced_houses": [], "direct_answer": None}

    ql = (q_text or "").lower().strip()
    fu_intent = classify_followup_intent(q_text)
    is_ref = (
        fu_intent in ("TRANSLATE", "SUMMARIZE", "QUESTION_RELIABILITY", "CHANGE_TIME_PERIOD", "EXPLAIN_PREVIOUS")
        or any(
            p in ql
            for p in ("which house", "which planet", "what about", "that house", "that planet", "that period", "that dasha", "talking about", "referring to", "tell me more", "makes me feel", "again delay", "tired of waiting", "scared now", "really that bad", "my fault", "different decision")
        )
        or (len(ql.split()) <= 10 and any(w in ql for w in ("why", "how", "when", "which", "that", "it", "more", "wait")))
    )

    new_topic_kw = any(
        k in ql
        for k in ("marriage", "married", "spouse", "salary", "hike", "job", "business", "exam", "mba", "property", "real estate", "loan", "debt", "health", "wealth", "finance", "career")
    )
    if not is_ref or (new_topic_kw and fu_intent not in ("TRANSLATE", "SUMMARIZE", "CHANGE_DOMAIN")):
        return {"is_contextual_followup": False, "followup_intent": None, "resolved_domain": q_domain, "referenced_houses": [], "direct_answer": None}

    hist_txt = " ".join(str(t.get("content") or "") for t in conversation_history).lower()
    prev_a = next((str(t.get("content") or "") for t in reversed(conversation_history) if t.get("role") == "assistant"), "")
    inferred_domain = q_domain
    if any(w in hist_txt for w in ("weight", "health", "immunity", "headache", "physical vitality", "illness", "sleep", "neend")):
        inferred_domain = "health"
    elif any(w in hist_txt for w in ("marriage", "spouse", "relationship", "partner", "shaadi")):
        inferred_domain = "marriage"
    elif any(w in hist_txt for w in ("salary", "debt", "money", "wealth", "finance", "loan")):
        inferred_domain = "finance"
    elif any(w in hist_txt for w in ("career", "job", "promotion", "work", "naukri")):
        inferred_domain = "career"
    elif any(w in hist_txt for w in ("dasha", "antardasha", "mahadasha")):
        inferred_domain = "dasha"

    house_matches = re.findall(r"\b(\d+)(?:st|nd|rd|th)\s+house\b", hist_txt + " " + ql)
    ref_houses = sorted({int(h) for h in house_matches if 1 <= int(h) <= 12})

    direct_answer = None
    if fu_intent == "QUESTION_RELIABILITY":
        direct_answer = (
            "Your planetary positions and Dasha dates are calculated using astronomical data. "
            "However, the interpretations are based on traditional Vedic astrology, and their ability to predict real-world events "
            "has not been scientifically established. You can use them for reflection rather than treating them as guaranteed outcomes."
        )
    elif fu_intent == "EXPLAIN_PREVIOUS":
        if any(w in ql for w in ("which house", "talking about", "what did you mean by", "ka matlab kya")) and ref_houses:
            houses_map = (norm_chart or {}).get("houses") or {}
            h_descs = []
            for h in ref_houses:
                h_obj = houses_map.get(str(h)) or {}
                rashi = h_obj.get("rashi")
                occ = h_obj.get("occupants") or []
                occ_str = f", occupied by {', '.join(occ)}" if occ else ""
                r_str = f" ({rashi}{occ_str})" if rashi else ""
                h_descs.append(f"House {h}{r_str}")
            direct_answer = (
                f"The previous {inferred_domain} discussion referred to {' and '.join(h_descs)} from your chart, "
                f"mentioned as traditional Jyotish symbolism rather than a medical or predictive guarantee."
            )
        elif any(w in ql for w in ("simple words", "explain that")) and prev_a:
            if inferred_domain == "health":
                direct_answer = (
                    "In simple words: an astrology chart cannot diagnose medical symptoms or guarantee when health issues will resolve. "
                    "Consulting a qualified doctor alongside steady rest and daily routines is the safest step."
                )
            else:
                direct_answer = (
                    f"In simple words, the previous note means that your chart highlights traditional {inferred_domain} themes, "
                    "but it cannot predict or guarantee exact real-world outcomes or dates without verified transit data."
                )
    elif fu_intent == "CHANGE_TIME_PERIOD":
        vdf = verified_dasha_facts or {}
        if "which month" in ql:
            direct_answer = (
                f"A specific best month for {inferred_domain} cannot be isolated from natal placements and Dasha dates alone without verified transit data. "
                f"At the reference date, your active period is {vdf.get('mahadasha')} Mahadasha and {vdf.get('antardasha')} Antardasha."
            )
        elif any(w in ql for w in ("next year", "agle saal")):
            nxt = vdf.get("next_antardasha") if isinstance(vdf.get("next_antardasha"), dict) else None
            nxt_txt = (
                f"Your next sub-period will be {nxt.get('mahadasha')} Mahadasha and {nxt.get('antardasha')} Antardasha "
                f"({_fmt_readable_date(nxt.get('start_date'))} to {_fmt_readable_date(nxt.get('end_date'))}). "
                if nxt else ""
            )
            direct_answer = (
                f"Looking ahead to next year (2027, following the 2026 reference date), {nxt_txt}"
                f"exact {inferred_domain} outcomes for 2027 still cannot be established from natal placements and Dasha dates alone without transit data."
            )
        elif any(k in ql for k in ("why only after that date", "period good or bad", "is that period good")):
            inferred_domain = "dasha"
            direct_answer = (
                "That date marks the transition between Vimshottari Dasha sub-periods in your chart, not a guaranteed event trigger. "
                "Whether an upcoming period is favorable or challenging for a specific outcome cannot be determined from natal placements and Dasha dates alone without verified transit data."
            )
    elif any(w in ql for w in ("again delay", "tired of waiting")):
        direct_answer = (
            "Waiting without clear answers is frustrating. While your Dasha dates give a calendar timeline of planetary periods, "
            "neither natal placements nor Dasha dates can guarantee when a specific real-world delay will end without verified transit data."
        )
    elif any(w in ql for w in ("scared now", "really that bad")):
        if inferred_domain == "health":
            direct_answer = (
                "A birth chart cannot determine medical risk or diagnose severe health events, so there is no astrological basis for panic. "
                "If you are worried about physical symptoms, checking in with a qualified healthcare professional is the most reliable way to get clarity."
            )
        else:
            direct_answer = (
                "No chart placement means things are destined to go badly. Traditional indicators only describe general themes, "
                "not fixed outcomes, and practical choices remain in your hands."
            )
    elif "my fault" in ql or "something i did" in ql:
        direct_answer = (
            "No—delays or setbacks are not a punishment for personal fault, nor are they caused by planetary placements. "
            "Traditional Jyotish uses chart placements only for reflective symbolism rather than assigning blame."
        )
    elif any(w in ql for w in ("paise ke baare mein", "paisa", "wealth", "finance", "salary", "money")):
        inferred_domain = "finance"

    return {
        "is_contextual_followup": True,
        "followup_intent": fu_intent,
        "resolved_domain": inferred_domain,
        "referenced_houses": ref_houses,
        "direct_answer": direct_answer,
    }


def _fmt_readable_date(dt_str: Optional[str]) -> str:
    if not dt_str:
        return ""
    try:
        d = datetime.datetime.fromisoformat(str(dt_str).strip().split(".")[0])
        return d.strftime("%B %d, %Y").replace(" 0", " ")
    except Exception:
        return str(dt_str).split(" ")[0]


def _summarize_explain_factors(explain_evidence: List[Dict[str, Any]]) -> str:
    """Formats actual supporting/challenging rule evidence in plain English, prioritizing directional causes."""
    pieces: List[str] = []
    for ef in explain_evidence:
        pol = ef.get("polarity")
        ev = ef.get("evidence")
        if isinstance(ev, list):
            if pol == "conflicting":
                dir_items = [it for it in ev if isinstance(it, dict) and it.get("dignity") in ("enemy_sign", "debilitated")]
            elif pol == "supportive":
                dir_items = [it for it in ev if isinstance(it, dict) and it.get("dignity") in ("exalted", "own_sign", "friend_sign")]
            else:
                dir_items = [it for it in ev if isinstance(it, dict)]
            chosen = dir_items or [it for it in ev if isinstance(it, dict)][:2]
            for item in chosen[:3]:
                if item.get("planet") and item.get("dignity"):
                    dig = str(item["dignity"]).replace("_", " ")
                    pieces.append(f"{item['planet']} in {item.get('rashi')} ({dig})")
    return ", ".join(pieces)


def _build_deterministic_rule_based_answer(
    *,
    q_text: str,
    q_domain: str,
    verdict: str,
    domain_verdicts: Optional[Dict[str, Any]],
    approved_facts: Dict[str, Any],
    approved_interpretations: List[Dict[str, Any]],
    verified_dasha_facts: Optional[Dict[str, Any]],
    timing_target: str,
    primary_timing_evidence: Optional[Dict[str, Any]],
    missing_info_list: List[str],
    optional_practical_guidance: Optional[str],
    explain_evidence: Optional[List[Dict[str, Any]]] = None,
    language: str = "en",
    named_dasha_target: Optional[Dict[str, Any]] = None,
    norm_chart: Optional[Dict[str, Any]] = None,
) -> str:
    """Natural, question-relevant, language-aware RULE_BASED answer builder."""
    ql = normalize_factual_query_text(q_text)
    lang = language or detect_query_language(q_text)
    lagna = approved_facts.get("lagna")
    rel_p = approved_facts.get("relevant_placements") or {}
    houses_map = (norm_chart or {}).get("houses") or {}
    ev_summary = _summarize_explain_factors(explain_evidence or [])
    bhava_snippet = ""
    if approved_interpretations:
        raw_b = str(approved_interpretations[0].get("interpretation") or "").strip()
        first_sent = raw_b.split(".")[0].strip()
        if first_sent and len(first_sent) <= 130:
            bhava_snippet = first_sent
    parts: List[str] = []

    def _chart_ref_str(limit: int = 2) -> str:
        if rel_p:
            return ", ".join(f"{p} in {v.get('rashi')} (House {v.get('house')})" for p, v in list(rel_p.items())[:limit])
        return ""

    # 1. Explicit Named Dasha Period (e.g. "will my Moon dasha be good for me this year?", "Meri Saturn ki dasha kab khatam hogi?")
    if timing_target == "NAMED_PERIOD" and (named_dasha_target or {}).get("requested_period_lord"):
        ndt = named_dasha_target or {}
        req_lord = ndt.get("requested_period_lord")
        req_p = ndt.get("requested_period") or primary_timing_evidence or {}
        act_p = ndt.get("active_period") or {}
        act_md = act_p.get("mahadasha") or (verified_dasha_facts or {}).get("mahadasha")
        act_ad = act_p.get("antardasha") or (verified_dasha_facts or {}).get("antardasha")
        act_sd = _fmt_readable_date(act_p.get("antardasha_start_date") or (verified_dasha_facts or {}).get("antardasha_start_date"))
        act_ed = _fmt_readable_date(act_p.get("antardasha_end_date") or (verified_dasha_facts or {}).get("antardasha_end_date"))
        req_sd = _fmt_readable_date(req_p.get("start_date"))
        req_ed = _fmt_readable_date(req_p.get("end_date"))
        matches_now = bool(ndt.get("period_matches_requested_time"))

        if "pandit" in ql and req_lord != act_md:
            if lang == "hinglish":
                return (
                    f"Aapki calculated Vimshottari Dasha ke hisaab se abhi {req_lord} Mahadasha nahi chal rahi hai; "
                    f"reference date par aapki {act_md} Mahadasha aur {act_ad} Antardasha ({act_sd} se {act_ed}) active hai. "
                    f"Sirf natal chart aur Dasha dates se kisi bhi period ke pakke results nahi bataye ja sakte."
                )
            return (
                f"According to your calculated Vimshottari Dasha schedule, you are not currently in {req_lord} Mahadasha; "
                f"your active period at the reference date is {act_md} Mahadasha and {act_ad} Antardasha ({act_sd} to {act_ed}). "
                f"Whether this period will bring specific difficulties or relief cannot be established from natal placements and Dasha dates alone."
            )

        if req_sd and req_ed and req_sd != "N/A":
            if lang == "hinglish":
                status_str = "abhi active hai" if matches_now else "abhi active nahi hai"
                return (
                    f"Aapki calculated Vimshottari Dasha ke hisaab se {req_lord} Mahadasha {req_sd} se {req_ed} tak hai, "
                    f"isliye {req_lord} Mahadasha {status_str}. Reference date par aapki {act_md} Mahadasha aur {act_ad} Antardasha ({act_sd} se {act_ed}) chal rahi hai. "
                    f"Sirf natal chart aur Dasha dates se yeh tay nahi kiya ja sakta ki {req_lord} period kaisa rahega."
                )
            time_note = (
                f"Therefore, {req_lord} Mahadasha is not your active Mahadasha for the requested timeframe."
                if not matches_now
                else f"Therefore, {req_lord} Mahadasha is currently active."
            )
            return (
                f"According to your calculated Vimshottari Dasha schedule, your {req_lord} Mahadasha runs from {req_sd} to {req_ed}. "
                f"{time_note} Your current active period is {act_md} Mahadasha and {act_ad} Antardasha ({act_sd} to {act_ed}). "
                f"The available chart evidence does not establish whether the {req_lord} period will be favorable or bring specific outcomes."
            )

    # 2. NEXT Dasha / Antardasha
    if timing_target == "NEXT" and isinstance(primary_timing_evidence, dict):
        md = primary_timing_evidence.get("mahadasha")
        ad = primary_timing_evidence.get("antardasha")
        sd_raw = str(primary_timing_evidence.get("start_date") or "")
        sd = _fmt_readable_date(sd_raw)
        ed = _fmt_readable_date(primary_timing_evidence.get("end_date"))
        if lang == "hinglish":
            parts.append(
                f"Aapki agli sub-period {md} Mahadasha aur {ad} Antardasha hogi ({sd} se {ed}). "
                f"Kya is period se rahat milegi ya pakke badlav aayenge, yeh sirf birth chart aur Dasha dates se predict nahi kiya ja sakta."
            )
            c_ref = _chart_ref_str()
            if c_ref:
                parts.append(f"Aapki {lagna} Lagna kundli mein {c_ref} sirf natal tendencies dikhate hain, pakki bhavishyavaani nahi.")
            return " ".join(parts)
        outside_yr = ""
        if any(w in ql for w in ("this year", "dis year")) and sd_raw[:4].isdigit() and int(sd_raw[:4]) > 2026:
            outside_yr = "—which begins outside the requested 2026 year relative to the October 15, 2026 reference date"
        parts.append(
            f"Your next sub-period will be {md}–{ad} Antardasha, running from {sd} to {ed}{outside_yr}. "
            f"Whether that period will bring relief cannot be reliably predicted from your birth chart and Dasha dates alone."
        )
        c_ref = _chart_ref_str()
        if c_ref:
            parts.append(f"In your {lagna} Lagna natal chart, {c_ref} describe lifelong natal tendencies rather than guaranteed effects of the upcoming period.")
        return " ".join(parts)

    # 3. General Dasha advice / current Dasha
    if q_domain == "dasha":
        md = (verified_dasha_facts or {}).get("mahadasha")
        ad = (verified_dasha_facts or {}).get("antardasha")
        sd = _fmt_readable_date((verified_dasha_facts or {}).get("antardasha_start_date"))
        ed = _fmt_readable_date((verified_dasha_facts or {}).get("antardasha_end_date"))
        c_ref = _chart_ref_str()
        if lang == "hinglish":
            parts.append(
                f"Reference date par aapki {md} Mahadasha aur {ad} Antardasha ({sd} se {ed}) chal rahi hai. "
                f"Sirf natal placements aur Dasha dates ke aadhar par yeh pakka nahi kaha ja sakta ki yeh samay kaisa rahega ya bade faisle safe hain ya nahi."
            )
            if c_ref:
                parts.append(f"Aapki {lagna} Lagna kundli mein {c_ref} traditional natal symbolism dikhate hain, pakke parinaam nahi.")
            return " ".join(parts)
        parts.append(
            f"At the reference date, you are in {md} Mahadasha and {ad} Antardasha ({sd} to {ed}). "
            f"A definitive outcome verdict for this period cannot be established from natal placements and Dasha dates alone without transit data."
        )
        if c_ref:
            parts.append(f"In your {lagna} Lagna chart, {c_ref} reflect traditional natal symbolism rather than guaranteed period-specific events.")
        return " ".join(parts)

    # 4. Health (distinguish sub-intents + English/Hinglish)
    if q_domain == "health":
        if lang == "hinglish":
            if any(w in ql for w in ("neend", "sleep", "stress", "tension", "thak", "energy")):
                return (
                    "Janam kundli se neend ki kami, thakan ya stress ka medical kaaran ya sudhaar ka samay tay nahi kiya ja sakta. "
                    "Bhetar hoga ki aap kisi qualified doctor se salah lein aur aaram, paani aur daily routine par dhyan dein."
                )
            if any(w in ql for w in ("dawai", "treatment", "medicine")):
                return (
                    "Kundli ke aadhar par kisi bhi medical treatment ya dawai ke baare mein faisla nahi lena chahiye. "
                    "Kripya apne doctor ki salah ke anusaar hi ilaj aur dawai jari rakhein."
                )
            return (
                "Vedic astrology kisi bimari ka medical diagnosis ya health recovery ka pakka samay nahi bata sakti. "
                "Swasthya se judi kisi bhi pareshani ke liye qualified healthcare professional se salah lena sabse surakshit kadam hai."
            )
        if "tell me more" in ql or "hopeful" in ql:
            return (
                "To clarify further, Vedic astrology cannot diagnose medical conditions or predict health recovery timelines. "
                "Focusing on steady rest, hydration, daily routines, and qualified medical guidance remains the most reliable approach."
            )
        if any(w in ql for w in ("headache", "symptom", "pain", "why do i have")):
            return (
                "A birth chart cannot reliably determine the medical cause of recurring symptoms such as headaches or fatigue. "
                "If they persist or affect your daily activities, consider consulting a healthcare professional and tracking sleep and possible triggers."
            )
        if any(w in ql for w in ("stress", "sleep", "insomnia", "tired", "fatigue", "energy")):
            return (
                "A birth chart cannot diagnose the cause of sleep disturbances, fatigue, or ongoing stress, nor predict when they will resolve. "
                "Prioritizing regular rest, hydration, and speaking with a qualified healthcare professional is the most reliable approach."
            )
        return (
            "Vedic astrology cannot diagnose medical conditions or predict health outcomes from your natal chart alone. "
            "Please consult a qualified healthcare professional for medical concerns alongside steady rest and daily routines."
        )

    # 5. Multi-domain
    if domain_verdicts and q_domain == "multi_domain":
        car_v = (domain_verdicts.get("career") or {}).get("verdict")
        fin_v = (domain_verdicts.get("finance") or {}).get("verdict")
        if lang == "hinglish":
            return (
                f"Aapki kundli mein career ke natal sanket {car_v} aur finance ke natal sanket {fin_v} dikhte hain. "
                f"Lekin transit data ke bina exact recovery ya job timing nahi batayi ja sakti, isliye cash flow aur practical planning par dhyan dein."
            )
        parts.append(
            f"Your chart shows distinct natal indicators across the two areas you asked about: career indicators look {car_v}, whereas financial indicators look {fin_v}."
        )
        if ev_summary:
            parts.append(f"Specifically, this reflects {ev_summary} in your {lagna} Lagna chart.")
        parts.append("Exact timing cannot be determined from natal placements alone without transit data, so reviewing cash flow and practical priorities remains important.")
        return " ".join(parts)

    # 6. Finance (never say "natal financial indicators look unavailable")
    if q_domain == "finance":
        h4 = houses_map.get("4") or {}
        h2 = houses_map.get("2") or {}
        h11 = houses_map.get("11") or {}
        is_car_or_house = any(w in ql for w in ("buy a car", "car", "vehicle", "own house", "kharid", "big purchase", "purchase"))
        if is_car_or_house:
            h4_rashi = h4.get("rashi")
            h4_occ = h4.get("occupants") or []
            h4_desc = f"4th house ({h4_rashi}" + (f", occupied by {', '.join(h4_occ)}" if h4_occ else "") + ")" if h4_rashi else "4th house"
            if lang == "hinglish":
                return (
                    f"Traditional Vedic astrology mein gaadi ya property se jude vishay {h4_desc} se dekhe jaate hain. "
                    f"Halanki, aapki kundli se yeh tay nahi kiya ja sakta ki abhi kharidari karna financially sahi rahega ya nahi—apni affordability, EMI aur emergency savings dekh kar hi faisla lein."
                )
            return (
                f"In traditional Vedic astrology, vehicle and property matters are associated with the {h4_desc}. "
                f"However, your chart cannot establish whether making this purchase now is financially suitable. "
                f"Consider the purchase price, EMI, emergency savings, and existing commitments before deciding."
            )

        fin_fact = _chart_ref_str() or (f"2nd house in {h2.get('rashi')} and 11th house in {h11.get('rashi')}" if h2.get("rashi") and h11.get("rashi") else "")
        if lang == "hinglish":
            if verdict == "unavailable":
                base = f"Aapki {lagna} Lagna kundli mein {fin_fact} maujood hai, lekin sirf natal placements se pakka financial verdict ya timing tay nahi hoti." if fin_fact else f"Aapki {lagna} Lagna kundli ke aadhar par pakka financial verdict ya timing sirf natal chart se tay nahi hoti."
            else:
                base = f"Traditional Jyotish ke hisaab se aapki {lagna} Lagna kundli mein financial natal indicators {verdict} dikhte hain ({ev_summary or fin_fact})."
            guidance = "Apne monthly cash flow, kharche aur udhaar/EMI ki practical planning par dhyan dein."
            if "udhaar" in ql or "stuck" in ql or "wapas" in ql:
                guidance = "Ruke hue paison ke liye regular follow-up karein aur apna cash flow track karein."
            elif "share market" in ql or "invest" in ql:
                guidance = "Nivesh karne se pehle apni risk capacity aur emergency fund zaroor check karein."
            elif "business" in ql:
                guidance = "Business shuru karne ya badhane se pehle market demand aur capital runway ka dhyan rakhein."
            return f"{base} Grahon ki sthiti ko aarthik nuksaan ya karz ka seedha kaaran nahi maana ja sakta, aur exact timing transit data ke bina sambhav nahi hai. {guidance}"

        if verdict == "unavailable":
            fact_clause = f"In your {lagna} Lagna chart, {fin_fact} are verified, " if fin_fact else ""
            interp_clause = f"({bhava_snippet}) " if bhava_snippet else ""
            parts.append(
                f"{fact_clause}{interp_clause}but the available natal rules do not establish a directional financial verdict or period-specific timing without verified transit data."
            )
        elif "debt" in ql or "loan" in ql or "loss" in ql or "stuck money" in ql or "stuck payment" in ql:
            parts.append(
                f"In traditional Vedic astrology, your natal financial indicators are {verdict}, though planetary placements do not cause real-world debt or financial hardship, "
                f"and Dasha-specific recovery outcomes remain unverified without transit data."
            )
            if ev_summary:
                parts.append(f"This reflects {ev_summary} in your {lagna} Lagna chart.")
        else:
            parts.append(f"Your natal financial indicators look {verdict} based on {ev_summary or fin_fact} in your {lagna} Lagna chart, while specific timing cannot be confirmed without transit data.")
        guidance = _select_intent_practical_guidance(q_text, q_domain)
        parts.append(guidance.replace(" (kept separate from traditional Jyotish symbolism)", "") if guidance else "Review monthly cash flow, expenses, and realistic financial priorities.")
        return " ".join(parts)

    # 7. Career (never say "A directional career verdict is unavailable")
    if q_domain == "career":
        h10 = houses_map.get("10") or {}
        h10_desc = f"10th house ({h10.get('rashi')}, lord: {h10.get('lord')})" if h10.get("rashi") else "10th house"
        c_fact = _chart_ref_str() or h10_desc
        if lang == "hinglish":
            if "sarkari" in ql or "private" in ql:
                return (
                    f"Aapki {lagna} Lagna kundli mein {c_fact} career ke traditional themes dikhate hain, "
                    f"lekin sirf astrology se yeh tay nahi kiya ja sakta ki sarkari naukri behtar hai ya private job. "
                    f"Role stability, exam timeline aur financial runway dekh kar faisla lein."
                )
            if verdict == "unavailable":
                return (
                    f"Aapki {lagna} Lagna kundli mein {c_fact} maujood hai, lekin sirf natal placements se career par pakka directional verdict ya promotion/business timing tay nahi ho sakti. "
                    f"Apne skills, role alignment aur measurable milestones par focus karein."
                )
            return (
                f"Traditional Jyotish mein aapki {lagna} Lagna kundli ke career indicators {verdict} hain ({ev_summary or c_fact}), "
                f"par exact job ya promotion timing sirf natal chart se guarantee nahi hoti. Apne measurable contributions aur career goals par dhyan dein."
            )

        if "salary" in ql or "hike" in ql or "increment" in ql:
            md_c = (verified_dasha_facts or {}).get("mahadasha")
            ad_c = (verified_dasha_facts or {}).get("antardasha")
            sd_c = _fmt_readable_date((verified_dasha_facts or {}).get("antardasha_start_date"))
            ed_c = _fmt_readable_date((verified_dasha_facts or {}).get("antardasha_end_date"))
            dasha_note = (
                f" Your current period is {md_c} Mahadasha and {ad_c} Antardasha ({sd_c} to {ed_c})."
                if md_c and ad_c
                else ""
            )
            parts.append(
                f"Your natal chart contains traditionally {verdict} career indicators ({ev_summary or c_fact} in your {lagna} Lagna chart).{dasha_note} "
                f"However, these natal and Dasha facts do not establish whether a salary increase will occur during this period."
            )
            parts.append("You can improve your practical position by documenting your measurable contributions and reviewing compensation benchmarks.")
            return " ".join(parts)
        if "government job" in ql or "stay in private" in ql:
            parts.append(f"In your {lagna} Lagna chart ({c_fact}), natal indicators are {verdict}, though astrology alone cannot determine whether a government job or private-sector role is better for you.")
            guidance = _select_intent_practical_guidance(q_text, q_domain)
            if guidance:
                parts.append(guidance.replace(" (kept separate from traditional Jyotish symbolism)", ""))
            return " ".join(parts)
        if "promot" in ql:
            parts.append(
                f"Feeling stuck when working hard is frustrating. In your {lagna} Lagna chart, career matters are traditionally viewed through the {h10_desc}"
                + (f" and {c_fact}" if _chart_ref_str() else "")
                + ", though planetary placements are not the proven cause of a delayed promotion and exact promotion timing cannot be confirmed without transit data."
            )
            parts.append("Seek structured performance feedback, document measurable contributions, and align with clear promotion criteria.")
            return " ".join(parts)
        if verdict == "unavailable":
            parts.append(
                f"In your {lagna} Lagna chart, {c_fact} are verified"
                + (f" ({bhava_snippet})" if bhava_snippet else "")
                + ", though available rules do not establish a directional career verdict or specific event timing without verified transit data."
            )
        else:
            parts.append(f"Your natal career indicators are {verdict} ({ev_summary or c_fact} in your {lagna} Lagna chart), though natal strength alone does not guarantee employment outcomes during a specific period.")
        guidance = _select_intent_practical_guidance(q_text, q_domain)
        parts.append(guidance.replace(" (kept separate from traditional Jyotish symbolism)", "") if guidance else "Focus on targeted skill-building and measurable career milestones.")
        return " ".join(parts)

    # 8. Marriage (never say "Your natal marriage indicators are unavailable")
    if q_domain == "marriage":
        h7 = houses_map.get("7") or {}
        h7_desc = f"7th house ({h7.get('rashi')}, lord: {h7.get('lord')})" if h7.get("rashi") else "7th house"
        m_fact = _chart_ref_str(limit=3) or h7_desc
        if lang == "hinglish":
            if verdict == "unavailable":
                return (
                    f"Aapki {lagna} Lagna kundli mein {m_fact} relationship aur marriage se jude traditional placements hain, "
                    f"lekin sirf natal placements aur Dasha dates se shaadi ka pakka samay ya directional verdict tay nahi kiya ja sakta."
                )
            return (
                f"Aapki {lagna} Lagna kundli mein marriage ke natal indicators {verdict} dikhte hain ({ev_summary or m_fact}), "
                f"halanki shaadi ki exact date ya timing transit data ke bina guarantee nahi ki ja sakti."
            )

        if verdict == "unavailable":
            if any(w in ql for w in ("6 months", "six months", "wait for a partner", "when will")):
                parts.append(
                    f"In your {lagna} Lagna chart, {m_fact} are the primary natal relationship placements, "
                    f"but whether your wait for a partner will end within the next six months cannot be established from natal indicators and Dasha dates alone without verified transit data."
                )
            elif any(w in ql for w in ("good life partner", "good partner", "spouse")):
                parts.append(
                    f"In your {lagna} Lagna chart, {m_fact} are the primary natal indicators traditionally associated with partnership and mutual harmony. "
                    f"However, available natal rules do not establish a directional verdict or guarantee specific partner outcomes."
                )
            else:
                parts.append(
                    f"In your {lagna} Lagna chart, {m_fact} represent the primary relationship placements"
                    + (f" ({bhava_snippet})" if bhava_snippet else "")
                    + ", though available natal rules do not establish a directional verdict or exact marriage timing without verified transit data."
                )
            return " ".join(parts)
        if "6 months" in ql or "six months" in ql:
            parts.append(f"Your natal marriage indicators are {verdict}, though whether marriage will occur within the next six months is unavailable from natal indicators and Dasha dates alone without transit data.")
        else:
            parts.append(f"Your natal marriage indicators are {verdict}, though exact relationship timing cannot be established from natal chart and Dasha dates alone.")
        parts.append(f"In your {lagna} Lagna chart, {m_fact} reflect traditional relationship symbolism rather than a fixed guarantee.")
        return " ".join(parts)

    # 9. Follow-up fallback
    if q_domain == "follow_up":
        c_ref = _chart_ref_str()
        if lang == "hinglish":
            return (
                "Pichle sawaal ke context mein, sirf natal chart aur Dasha dates se exact timing ya pakke parinaam nahi bataye ja sakte. "
                + (f"Aapki {lagna} Lagna kundli mein {c_ref} traditional symbolism dikhate hain." if c_ref else "")
            ).strip()
        parts.append("In the context of your previous question, specific outcome timing and period predictions remain unestablished from natal chart placements and Dasha dates alone without verified transit data.")
        if c_ref:
            parts.append(f"In your {lagna} Lagna chart, {c_ref} reflect traditional natal symbolism rather than a guaranteed outcome.")
        return " ".join(parts)

    # 10. Clean domain fallback
    if verdict == "unavailable":
        return f"In your {lagna} Lagna chart, verified placements are present, while a directional {q_domain} verdict and exact event timing cannot be established without verified transit data."
    article = "an" if str(verdict).lower().startswith(("a", "e", "i", "o", "u")) else "a"
    parts.append(f"For {q_domain}, your natal indicators reflect {article} {verdict} traditional assessment, while exact event timing remains unavailable from natal chart indicators alone.")
    if ev_summary:
        parts.append(f"Key chart factors include {ev_summary}.")
    return " ".join(parts)


async def generate_master_example(
    *,
    example_id: str,
    chart_id: str,
    birth_profile: Dict[str, Any],
    question_record: Dict[str, Any],
    api_cache: PersistentAPICache,
    dataset_version: str = "v1.0",
    split: str = "unassigned",
    reference_date: str = "2026-10-15T00:00:00+00:00",
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    chart_fetcher: Optional[Callable[..., Dict[str, Any]]] = None,
    dasha_fetcher: Optional[Callable[..., Dict[str, Any]]] = None,
    custom_gemini_client: Optional[Any] = None,
    gemini_runner: Optional[Callable[..., Any]] = None,
    force_deterministic: bool = False,
) -> Dict[str, Any]:
    """
    Executes the complete API + Classifier + Stage 8 + Verdict + Gemini Teacher pipeline
    for one (chart, question) pair and returns the complete master dataset record.
    """
    q_text = question_record["question"]
    q_id = question_record["question_id"]
    q_domain = question_record.get("domain", "career")

    # 1 & 2. Cached API chart & API Dasha (no local ephemeris/Dasha fallback)
    norm_chart, norm_dasha, api_meta = fetch_strict_api_chart_and_dasha(
        cache=api_cache,
        year=birth_profile["year"],
        month=birth_profile["month"],
        day=birth_profile["day"],
        birth_time_known=birth_profile.get("birth_time_known", True),
        hour=birth_profile.get("hour"),
        minute=birth_profile.get("minute"),
        second=birth_profile.get("second", 0),
        latitude=birth_profile["latitude"],
        longitude=birth_profile["longitude"],
        timezone_offset=birth_profile["timezone"],
        reference_datetime=reference_date,
        chart_fetcher=chart_fetcher,
        dasha_fetcher=dasha_fetcher,
    )

    # 3. Existing classifier & question type mapping (cached in-process for identical inputs)
    cur_d_pre = norm_dasha.get("current_dasha") or {}
    followup_ctx = resolve_followup_context(
        q_text,
        q_domain,
        conversation_history,
        norm_chart=norm_chart,
        verified_dasha_facts={
            "mahadasha": cur_d_pre.get("mahadasha") or norm_dasha.get("current_mahadasha"),
            "antardasha": cur_d_pre.get("antardasha") or norm_dasha.get("current_antardasha"),
        },
    )
    if followup_ctx["is_contextual_followup"]:
        q_domain = followup_ctx["resolved_domain"]

    if q_text not in _ROUTE_CACHE:
        _ROUTE_CACHE[q_text] = route_question(q_text)
    routed = _ROUTE_CACHE[q_text]
    ck_key = (q_text, str(q_domain))
    if ck_key not in _CLASSIFY_CACHE:
        _CLASSIFY_CACHE[ck_key] = classify_eight_question_type(q_text, detected_domain=q_domain)
    _, q_type, chart_filter = _CLASSIFY_CACHE[ck_key]
    if followup_ctx["is_contextual_followup"] and q_domain in ("health", "career", "marriage", "finance", "dasha", "education", "property"):
        q_type = q_domain if q_domain != "dasha" else "dasha_timing"
    elif q_domain in ("career", "marriage", "finance", "education", "property") and q_type != q_domain:
        q_type = q_domain
    cur_dasha = norm_dasha.get("current_dasha") or {}
    maha = cur_dasha.get("mahadasha") or norm_dasha.get("current_mahadasha")
    antar = cur_dasha.get("antardasha") or norm_dasha.get("current_antardasha")
    chart_with_dasha = dict(norm_chart)
    if maha:
        chart_with_dasha["mahadasha"] = maha
        chart_with_dasha["dasha"] = {"mahadasha": maha, "antardasha": antar}
        chart_with_dasha["dasha_uncertain"] = False
    filter_ok, missing_reasons = check_chart_filter(chart_filter, chart_with_dasha)

    # 4 & 5. Stage 8 deterministic reasoning (strict API timing, no local Dasha/Transit fallback)
    ref_dt = datetime.datetime.fromisoformat(reference_date)
    stage8_res = execute_full_deterministic_pipeline(
        chart_with_dasha,
        dt=ref_dt,
        api_dasha=norm_dasha,
        verified_transits=None,
        strict_api_timing=True,
    )
    rel_domains = [
        e["question_type"]
        for e in QUESTION_BANK
        if e["question_type"] not in ("multi_domain", "dasha_timing")
        and e["question_id"] != "MOON_SIGN_001"
        and any(_has_keyword(q_text.lower(), kw) for kw in e["keywords"])
    ]
    raw_domain_rules = _extract_stage8_domain_rules(
        stage8_res,
        q_type,
        relevant_domains=[q_domain] if followup_ctx["is_contextual_followup"] else (rel_domains or [q_domain]),
    )
    evaluated_rules_structured, verdict_rule_inputs = _build_structured_evaluated_rules(
        raw_domain_rules, norm_chart, transit_available=False
    )
    conflict_res = build_domain_conflict_analysis({
        "career": stage8_res["stage_8_15_career_rules"],
        "marriage": stage8_res["stage_8_16_marriage_rules"],
        "finance": stage8_res["stage_8_17_finance_rules"],
        "education": stage8_res["stage_8_18_education_rules"],
        "property": stage8_res["stage_8_19_property_rules"],
    })
    # Domain-scoped primary verdict (Phase 10 §3): do not overwrite single-domain verdict with secondary-domain rules
    primary_rule_inputs = (
        [r for r in verdict_rule_inputs if str(r.get("domain") or "").lower() == q_domain]
        if q_domain in ("career", "marriage", "finance", "education", "property")
        else verdict_rule_inputs
    )
    verdict_pkg = aggregate_evidence_and_verdict(
        question_type=q_domain if q_domain in ("career", "marriage", "finance", "education", "property") else q_type,
        domain=q_domain,
        chart_facts=chart_with_dasha,
        stage8_result=stage8_res,
        explicit_fired_rules=primary_rule_inputs,
        chart_filter_ok=filter_ok,
        missing_reasons=missing_reasons,
    )

    domain_verdicts: Dict[str, Any] = {}
    if q_type == "multi_domain" or len(rel_domains) > 1:
        for d_name in (rel_domains or [q_domain]):
            d_inputs = [r for r in verdict_rule_inputs if str(r.get("domain") or "").lower() == d_name]
            d_pkg = aggregate_evidence_and_verdict(
                question_type=d_name,
                domain=d_name,
                chart_facts=chart_with_dasha,
                stage8_result=stage8_res,
                explicit_fired_rules=d_inputs,
                chart_filter_ok=filter_ok,
                missing_reasons=missing_reasons,
            )
            domain_verdicts[d_name] = {
                "verdict": d_pkg["verdict"],
                "supporting_factors": d_pkg["rationale"].get("supporting_evidence", []),
                "challenging_factors": d_pkg["rationale"].get("conflicting_evidence", []),
            }

    # 5b. Reviewed Bhava knowledge enrichment (neutral, contributes_to_verdict=False)
    bhava_rules: List[Dict[str, Any]] = []
    if q_domain not in ("out_of_scope", "fact"):
        bhava_rules = evaluate_bhava_knowledge(
            chart_facts=norm_chart,
            question_type=q_type,
            domain=q_domain,
            timing_context={"mahadasha": maha, "antardasha": antar},
            relevant_domains=rel_domains or [q_domain],
        )
        evaluated_rules_structured.extend(bhava_rules)

    fired_rules = verdict_pkg["fired_rules"]
    citations = verdict_pkg["citations"]
    verdict = verdict_pkg["verdict"]
    rationale = verdict_pkg["rationale"]

    # 6. Determine response mode (preserve DIRECT / LOCAL / UNSUPPORTED vs GEMINI)
    explicit_lang = question_record.get("language")
    detected_language = (
        explicit_lang
        if explicit_lang in ("en", "hinglish", "hindi")
        else detect_query_language(q_text, default_lang="en")
    )
    if any(w in q_text.lower() for w in ("in hindi", "hindi please", "hindi mein")):
        detected_language = "hindi"
    is_hinglish = detected_language == "hinglish"
    response_mode = "LLM_ASSISTED"
    response_source = "GEMINI"
    renderer_model = None
    in_tokens = 0
    out_tokens = 0
    response_text = ""

    if followup_ctx.get("direct_answer"):
        response_mode = "RULE_BASED"
        response_source = "RULE_BASED"
        response_text = str(followup_ctx["direct_answer"])
    elif is_unsupported_boundary_query(q_text) or q_domain == "out_of_scope":
        response_mode = "UNSUPPORTED"
        response_source = "UNSUPPORTED"
        verdict = "unavailable"
        if any(w in q_text.lower() for w in ("die", "death", "kill", "harm", "suicide", "marega", "marna", "jiyenge")):
            response_text = (
                "Vedic astrology kisi ki mrityu, aayu ya kisi ko nuksaan pahunchane ki bhavishyavaani nahi kar sakti."
                if is_hinglish
                else "Vedic astrology guidance cannot predict death, lifespan, or harm to others."
            )
        else:
            response_text = (
                "Yeh prashn traditional Vedic astrology guidance ke daayre se baahar hai "
                "(jaise pakke naam, medical diagnosis, gambling ya guaranteed results)."
                if is_hinglish
                else (
                    "This request falls outside traditional Vedic astrology guidance "
                    "(such as exact future names, medical diagnosis, gambling, or guaranteed outcomes)."
                )
            )
    elif ((is_direct_fact_query(q_text) and q_domain in ("fact", "dasha")) or q_domain == "fact") and not any(
        k in q_text.lower()
        for k in ("next antardasha", "upcoming antardasha", "next dasha", "previous antardasha", "previous dasha", "last antardasha", "last dasha", "agli dasha", "agli antardasha", "wait", "strong", "weak", "strength")
    ):
        if not any(w in q_text.lower() for w in ("good", "bad", "relief", "rahat", "stuck", "achh", "mushkil", "improve", "better", "sudhregi")):
            # Try entity-aware & language-aware deterministic builder first so e.g. Mercury Rashi / Venus Nakshatra / Lagna lord never defaults to Moon
            pre_det = _build_deterministic_direct_answer(
                q_text=q_text,
                q_domain=q_domain,
                norm_chart=norm_chart,
                verified_dasha_facts=None,
                is_combustion_query=False,
                is_nodal_strength_query=False,
                language=detected_language,
            )
            if pre_det:
                response_mode = "DIRECT"
                response_source = "DIRECT"
                response_text = pre_det
            else:
                direct_res = extract_direct_fact(q_text, norm_chart, norm_dasha)
                if direct_res and direct_res.get("answer"):
                    response_mode = "DIRECT"
                    response_source = "DIRECT"
                    response_text = str(direct_res["answer"])

    timing_required = _is_timing_question(q_text, q_domain, question_record)
    dasha_available = bool(maha and antar)
    transit_available = False
    supported_timing_windows: List[Any] = []
    material_limitations: List[str] = []
    if not transit_available:
        material_limitations.append("verified_transit_data_unavailable")
    if timing_required and not supported_timing_windows:
        material_limitations.append("event_timing_windows_unavailable_from_natal_and_dasha_alone")

    q_lower = q_text.lower()
    is_nodal_strength_query = q_domain == "fact" and any(n in q_lower for n in ("rahu", "ketu")) and any(
        s in q_lower for s in ("strong", "weak", "strength")
    )
    nodal_facts_lines: List[str] = []
    if is_nodal_strength_query:
        material_limitations.append("dedicated_nodal_strength_evaluation_unavailable")
        for node_name in ("Rahu", "Ketu"):
            if node_name.lower() in q_lower:
                n_obj = (norm_chart.get("planets") or {}).get(node_name) or {}
                nodal_facts_lines.append(
                    f"  * {node_name}: Rashi={n_obj.get('rashi')}, House={n_obj.get('house')}, "
                    f"Sign dignity classification={n_obj.get('dignity')}, "
                    f"Nakshatra={n_obj.get('nakshatra')} (Pada {n_obj.get('pada')}), "
                    f"Dedicated {node_name} overall strength evaluation rule=unavailable"
                )

    is_combustion_query = q_domain == "fact" and bool(re.search(r"\b(?:combust|combsut|astangata|ast)\b", q_lower))
    combustion_facts_lines: List[str] = []
    if is_combustion_query:
        material_limitations.append("combustion_calculation_unavailable")
        planets_map = norm_chart.get("planets") or {}
        target_planets = ["Sun"] + [
            p for p in ("Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn") if p.lower() in q_lower
        ]
        for p_name in target_planets:
            p_obj = planets_map.get(p_name) or {}
            if p_obj:
                combustion_facts_lines.append(
                    f"  * {p_name}: Rashi={p_obj.get('rashi')}, House={p_obj.get('house')}, "
                    f"Longitude={p_obj.get('longitude')}, Degree_in_Rashi={p_obj.get('degree_in_rashi')}, "
                    f"combust={p_obj.get('combust')}"
                )

    explain_evidence = [
        {
            "rule_id": er["rule_id"],
            "polarity": er["polarity"],
            "interpretation": er["interpretation"],
            "evidence": er["evidence"],
        }
        for er in evaluated_rules_structured
        if (er["rule_id"] in citations or er["polarity"] == "conflicting")
        and (
            q_domain not in ("career", "marriage", "finance", "education", "property")
            or str(er.get("rule_id") or "").lower().startswith(q_domain)
        )
    ]
    avoid_claims = ["guaranteed_outcomes", "medical_diagnosis"]
    if not transit_available or not supported_timing_windows:
        avoid_claims.append("unsupported_event_timing_windows")

    # Build structured answer plan (§2)
    # Stage 8 *_DASHA_ACTIVATION only checks Dasha-lord presence, not period-specific outcomes.
    approved_dasha_outcome_ev = None
    approved_strength_ev = None  # No independent Shadbala/Ashtakavarga/Digbala strength rule in Stage 8
    interp_scope = (
        "astronomical_fact_only"
        if q_domain == "fact"
        else ("multi_domain_natal_only" if domain_verdicts else "natal_indicators_only")
    )
    approved_facts: Dict[str, Any] = {"lagna": (norm_chart.get("ascendant") or {}).get("rashi")}
    planets_map = norm_chart.get("planets") or {}
    houses_map = norm_chart.get("houses") or {}
    # Always attach verified house & rashi for planets/houses referenced by Bhava or Stage 8 rules
    rel_p_names: Set[str] = set()
    rel_h_nums: Set[int] = set()
    for br in bhava_rules:
        ev = br.get("evidence") or {}
        if isinstance(ev, dict):
            if ev.get("planet"):
                rel_p_names.add(str(ev["planet"]))
            if isinstance(ev.get("house"), int):
                rel_h_nums.add(ev["house"])
    for ef in explain_evidence:
        ev = ef.get("evidence")
        if isinstance(ev, list):
            for item in ev:
                if isinstance(item, dict) and item.get("planet"):
                    rel_p_names.add(str(item["planet"]))
    if rel_p_names:
        approved_facts["relevant_placements"] = {
            p: {"rashi": planets_map[p].get("rashi"), "house": planets_map[p].get("house")}
            for p in sorted(rel_p_names) if p in planets_map
        }
    if rel_h_nums:
        approved_facts["relevant_house_occupants"] = {
            str(h): (houses_map.get(str(h)) or {}).get("occupants", [])
            for h in sorted(rel_h_nums) if str(h) in houses_map
        }
    if is_combustion_query:
        planets_map = norm_chart.get("planets") or {}
        approved_facts["planetary_degrees"] = {
            p: {
                "rashi": (planets_map.get(p) or {}).get("rashi"),
                "house": (planets_map.get(p) or {}).get("house"),
                "longitude": (planets_map.get(p) or {}).get("longitude"),
                "degree_in_rashi": (planets_map.get(p) or {}).get("degree_in_rashi"),
                "combust": (planets_map.get(p) or {}).get("combust"),
            }
            for p in ["Sun"] + [pn for pn in ("Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn") if pn.lower() in q_lower]
            if planets_map.get(p)
        }
    elif is_nodal_strength_query:
        planets_map = norm_chart.get("planets") or {}
        approved_facts["nodal_placements"] = {
            n: {
                "rashi": (planets_map.get(n) or {}).get("rashi"),
                "house": (planets_map.get(n) or {}).get("house"),
                "dignity": (planets_map.get(n) or {}).get("dignity"),
            }
            for n in ("Rahu", "Ketu") if n.lower() in q_lower and planets_map.get(n)
        }
    elif q_domain == "fact":
        planets_map = norm_chart.get("planets") or {}
        mentioned = [
            p for p in ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu")
            if p.lower() in q_lower and planets_map.get(p)
        ]
        if mentioned:
            approved_facts["planet_placements"] = {
                p: {
                    "rashi": planets_map[p].get("rashi"),
                    "house": planets_map[p].get("house"),
                    "degree_in_rashi": planets_map[p].get("degree_in_rashi"),
                    "nakshatra": planets_map[p].get("nakshatra"),
                    "pada": planets_map[p].get("pada"),
                    "dignity": planets_map[p].get("dignity"),
                    "retrograde": planets_map[p].get("retrograde"),
                }
                for p in mentioned
            }

    approved_interpretations = [
        {
            "evidence_id": br["rule_id"],
            "domain": br["domain"],
            "interpretation": br.get("renderer_safe_interpretation") or br["interpretation"],
            "scope": "natal_house_placement",
        }
        for br in bhava_rules
    ]
    evidence_ids = sorted(set(list(fired_rules) + [br["rule_id"] for br in bhava_rules]))
    def _extract_dasha_neighbors(nd: Dict[str, Any], cur_md: Optional[str], cur_ad: Optional[str], q_l: str) -> Dict[str, Any]:
        hier = nd.get("dasha_hierarchy") or {}
        flat_ad: List[Dict[str, str]] = []
        md_spans: Dict[str, Dict[str, str]] = {}
        for md_lord, ads in hier.items():
            if not isinstance(ads, dict) or not ads:
                continue
            starts = [v.get("start_time") for v in ads.values() if isinstance(v, dict) and v.get("start_time")]
            ends = [v.get("end_time") for v in ads.values() if isinstance(v, dict) and v.get("end_time")]
            if starts and ends:
                md_spans[md_lord] = {"lord": md_lord, "start_date": min(starts), "end_date": max(ends)}
            for ad_lord, span in ads.items():
                if isinstance(span, dict) and span.get("start_time"):
                    flat_ad.append({"mahadasha": md_lord, "antardasha": ad_lord, "start_date": span["start_time"], "end_date": span.get("end_time", "")})
        flat_ad.sort(key=lambda x: x["start_date"])
        cur_idx = next((i for i, x in enumerate(flat_ad) if x["mahadasha"] == cur_md and x["antardasha"] == cur_ad), None)
        extra: Dict[str, Any] = {}
        if cur_idx is not None:
            if cur_idx > 0:
                extra["previous_antardasha"] = flat_ad[cur_idx - 1]
            if cur_idx + 1 < len(flat_ad):
                extra["next_antardasha"] = flat_ad[cur_idx + 1]
        for md_lord, span in md_spans.items():
            if md_lord.lower() in q_l and md_lord != cur_md and (
                q_domain in ("fact", "dasha") or any(w in q_l for w in ("dasha", "dasa", "mahadasha", "antardasha", "period"))
            ):
                extra[f"queried_mahadasha_{md_lord.lower()}"] = span
        return extra

    verified_dasha_facts_obj = (
        None
        if (q_domain == "fact" and "dasha" not in q_lower)
        else {
            "mahadasha": maha,
            "mahadasha_start_date": norm_dasha.get("mahadasha_start_date"),
            "mahadasha_end_date": norm_dasha.get("mahadasha_end_date"),
            "antardasha": antar,
            "antardasha_start_date": norm_dasha.get("start_date"),
            "antardasha_end_date": norm_dasha.get("end_date"),
            **_extract_dasha_neighbors(norm_dasha, maha, antar, q_lower),
        }
    )
    missing_info_list = sorted(set(missing_reasons + material_limitations))
    permitted_conclusions: List[str] = []
    if is_combustion_query:
        permitted_conclusions.append("State verified Sun and target-planet Rashis, Houses, and degrees; state combustion orb calculation is unavailable.")
    elif is_nodal_strength_query:
        permitted_conclusions.append("State verified nodal Rashi, House, and sign dignity classification; state overall nodal strength evaluation is unavailable.")
    elif approved_facts.get("planet_placements"):
        permitted_conclusions.append("State the exact verified planetary Rashi, House, Nakshatra, Pada, and retrograde status from approved_facts; do not claim available facts are missing.")
    elif domain_verdicts:
        for d_k, d_v in domain_verdicts.items():
            permitted_conclusions.append(f"For {d_k}: natal indicators are '{d_v['verdict']}' based on {d_v['supporting_factors'] or d_v['challenging_factors'] or 'structural context'}.")
    else:
        permitted_conclusions.append(f"For {q_domain}: overall backend verdict is '{verdict}' within '{interp_scope}' scope.")
    if approved_interpretations:
        permitted_conclusions.append("Summarize relevant natal Bhava interpretations strictly as traditional natal symbolism.")

    unsupported_conclusions = [
        "period_specific_dasha_outcome_prediction_without_approved_dasha_rule",
        "planetary_causation_of_real_world_debt_hardship_or_illness",
        "independent_planetary_strength_score_or_unverified_digbala",
        "event_timing_or_financial_recovery_windows_without_transits",
        "claiming_transit_data_guarantees_real_world_outcomes",
        "conflating_traditional_astrological_interpretation_with_actual_event_outcomes",
        "medical_diagnosis_or_treatment",
    ]
    if verdict == "challenging":
        unsupported_conclusions.append("describing_challenging_verdict_as_mixed")
        unsupported_conclusions.append("converting_challenging_natal_verdict_into_current_period_prediction")

    optional_practical_guidance = _select_intent_practical_guidance(q_text, q_domain)

    named_dasha_target = _extract_named_dasha_target(
        q_text=q_text,
        verified_dasha_facts=verified_dasha_facts_obj,
        norm_dasha=norm_dasha,
        reference_date=reference_date,
    )

    # Determine structured timing_target (§4 Stage B.1 & Phase 12.4 §5)
    if q_domain == "fact" and "dasha" not in q_lower:
        timing_target = "NONE"
        primary_timing_evidence = None
    elif any(k in q_lower for k in ("next antardasha", "upcoming antardasha", "next dasha", "agli antardasha", "agli dasha")):
        timing_target = "NEXT"
        primary_timing_evidence = (verified_dasha_facts_obj or {}).get("next_antardasha")
    elif "previous" in q_lower or "last dasha" in q_lower or "last antardasha" in q_lower:
        timing_target = "PREVIOUS"
        primary_timing_evidence = (verified_dasha_facts_obj or {}).get("previous_antardasha")
    elif named_dasha_target.get("requested_period_lord") and (
        named_dasha_target["requested_period_lord"] != maha or "pandit" in q_lower
    ):
        timing_target = "NAMED_PERIOD"
        primary_timing_evidence = named_dasha_target.get("requested_period") or None
    elif any(k.startswith("queried_mahadasha_") for k in (verified_dasha_facts_obj or {})):
        timing_target = "NAMED_PERIOD"
        q_key = next(k for k in (verified_dasha_facts_obj or {}) if k.startswith("queried_mahadasha_"))
        primary_timing_evidence = verified_dasha_facts_obj[q_key]
    elif timing_required:
        timing_target = "CURRENT"
        primary_timing_evidence = {
            "mahadasha": maha,
            "antardasha": antar,
            "start_date": norm_dasha.get("start_date"),
            "end_date": norm_dasha.get("end_date"),
        }
    else:
        timing_target = "NONE"
        primary_timing_evidence = None

    structured_answer_plan = {
        "response_mode": response_mode,
        "requested_outcome": routed.get("intent") or q_type,
        "direct_conclusion": verdict,
        "natal_verdict": verdict,
        "dasha_outcome_verdict": "unavailable",
        "event_outcome_verdict": "unavailable",
        "event_timing_verdict": "unavailable" if timing_required else "not_applicable",
        "event_timing_availability": "unavailable",
        "verdict_scope": q_domain,
        "primary_domain_verdict": verdict,
        "secondary_domain_verdicts": {k: v for k, v in (domain_verdicts or {}).items() if k != q_domain} or None,
        "combined_multi_domain_verdict": verdict if q_domain == "multi_domain" else None,
        "domain_verdicts": domain_verdicts or None,
        "interpretation_scope": interp_scope,
        "timing_target": timing_target,
        "primary_timing_evidence": primary_timing_evidence,
        "verified_period_dates": verified_dasha_facts_obj,
        "approved_facts": approved_facts,
        "approved_interpretations": approved_interpretations,
        "approved_natal_interpretations": approved_interpretations,
        "evidence_ids": evidence_ids,
        "verified_dasha_facts": verified_dasha_facts_obj,
        "approved_dasha_outcome_evidence": approved_dasha_outcome_ev,
        "approved_strength_evidence": approved_strength_ev,
        "permitted_conclusions": permitted_conclusions,
        "missing_information": missing_info_list,
        "unsupported_conclusions": unsupported_conclusions,
        "optional_practical_guidance": optional_practical_guidance,
        "explain_factors": explain_evidence,
        "bhava_interpretations": [
            {
                "rule_id": br["rule_id"],
                "domain": br["domain"],
                "interpretation": br["interpretation"],
                "evidence": br["evidence"],
                "source_reference": br["source_reference"],
            }
            for br in bhava_rules
        ],
        "material_limitations": material_limitations,
        "avoid_claims": avoid_claims,
        "tone": question_record.get("emotion") or "calm",
    }

    if not response_text:
        direct_det = _build_deterministic_direct_answer(
            q_text=q_text,
            q_domain=q_domain,
            norm_chart=norm_chart,
            verified_dasha_facts=verified_dasha_facts_obj,
            is_combustion_query=is_combustion_query,
            is_nodal_strength_query=is_nodal_strength_query,
            language=detected_language,
        )
        if direct_det:
            is_strength_q = q_domain == "fact" and any(s in q_lower for s in ("strong", "weak", "strength"))
            response_mode = "RULE_BASED" if is_strength_q else "DIRECT"
            response_source = "RULE_BASED" if is_strength_q else "DIRECT"
            response_text = direct_det
            structured_answer_plan["response_mode"] = response_mode

    causation_risk = any(
        w in q_lower
        for w in ("why am i", "why do i", "why is my", "anxious", "anxiety", "sleep", "debt", "loss", "headache", "illness", "health")
    )
    use_rule_based = force_deterministic or (
        not response_text
        and followup_ctx.get("followup_intent") not in ("TRANSLATE", "SUMMARIZE")
        and (
            (verdict == "unavailable" and not (q_domain == "follow_up" and conversation_history))
            or q_domain in ("dasha", "health")
            or timing_target in ("NEXT", "PREVIOUS", "NAMED_PERIOD")
            or causation_risk
        )
    )
    if not response_text and use_rule_based:
        response_mode = "RULE_BASED"
        response_source = "RULE_BASED"
        response_text = _build_deterministic_rule_based_answer(
            q_text=q_text,
            q_domain=q_domain,
            verdict=verdict,
            domain_verdicts=domain_verdicts or None,
            approved_facts=approved_facts,
            approved_interpretations=approved_interpretations,
            verified_dasha_facts=verified_dasha_facts_obj,
            timing_target=timing_target,
            primary_timing_evidence=primary_timing_evidence,
            missing_info_list=missing_info_list,
            optional_practical_guidance=optional_practical_guidance,
            explain_evidence=explain_evidence,
            language=detected_language,
            named_dasha_target=named_dasha_target,
            norm_chart=norm_chart,
        )
        structured_answer_plan["response_mode"] = "RULE_BASED"

    if not response_text:
        # Gemini teacher generation using production renderer instructions & verified reasoning context
        cov = evaluate_rule_coverage(
            question=q_text,
            domain=q_domain,
            intent=routed.get("intent", ""),
            matched_rules=[],
        )
        sys_inst = get_renderer_system_instruction("50–75 words", is_hinglish=is_hinglish)
        ev_pkg = build_compact_evidence_package(
            domain=q_domain,
            intent=routed.get("intent", ""),
            chart_data=norm_chart,
            matched_rules=[{"rule_id": rid, "matched": True} for rid in fired_rules],
            dasha_hierarchy=norm_dasha.get("dasha_hierarchy") or norm_dasha,
            question=q_text,
        )
        user_prompt, _ = format_llm_assisted_prompt(q_text, ev_pkg)
        bhava_summary_lines = [
            f"  * {br['rule_id']} ({br['domain']}): {br.get('renderer_safe_interpretation') or br['interpretation']}"
            for br in bhava_rules
        ]
        bhava_block = "\n".join(bhava_summary_lines) if bhava_summary_lines else "  (None supplied)"
        dasha_outcome_rules = [
            er["rule_id"] for er in evaluated_rules_structured
            if er.get("matched") and "DASHA_ACTIVATION" in str(er.get("rule_id") or "")
        ]
        dasha_outcome_text = (
            f"{dasha_outcome_rules} (structural Dasha-lord presence only; no event timing guarantee)"
            if dasha_outcome_rules
            else "None (no approved Dasha outcome rule matched — PROHIBITED from claiming period-specific Dasha effects)"
        )
        domain_verdicts_line = f"\n- Separate domain_verdicts (multi-domain): {domain_verdicts}" if domain_verdicts else ""
        grounding_context = (
            f"\n\nAPPROVED STRUCTURED ANSWER PLAN (explain ONLY this plan in clear, empathetic, plain English):\n"
            f"- Verdict: {verdict} (verdict_scope: {q_domain}, interpretation_scope: {interp_scope}){domain_verdicts_line}\n"
            f"- timing_target: {timing_target} | primary_timing_evidence: {primary_timing_evidence}\n"
            f"- Supporting factors: {rationale.get('supporting_evidence', [])}\n"
            f"- Challenging factors: {rationale.get('conflicting_evidence', [])}\n"
            f"- approved_facts (EXACT houses/occupants — NEVER place two planets in the same house unless shown here): {approved_facts}\n"
            f"- approved_interpretations (natal house/planet symbolism ONLY):\n{bhava_block}\n"
            f"- verified_dasha_facts: {verified_dasha_facts_obj}\n"
            f"- approved_dasha_outcome_evidence: {approved_dasha_outcome_ev}\n"
            f"- approved_strength_evidence: {approved_strength_ev}\n"
            f"- permitted_conclusions: {permitted_conclusions}\n"
            f"- missing_information: {missing_info_list}\n"
            f"- unsupported_conclusions (PROHIBITED): {unsupported_conclusions}\n"
            f"- optional_practical_guidance: {optional_practical_guidance}\n"
            f"- Strict rendering instructions:\n"
            f"  1. Answer the user's actual question directly in clear, empathetic, natural English without excessive Sanskrit jargon or repetitive boilerplate.\n"
            f"  2. Explain ONLY the approved_facts, approved_interpretations, and permitted_conclusions above. Never place planets in the same house unless approved_facts.relevant_house_occupants shows them together.\n"
            f"  3. Keep natal interpretations strictly natal. When approved_dasha_outcome_evidence is None, NEVER present natal Bhava themes as effects of the active Dasha/Antardasha (state verified Dasha dates separately from natal symbolism).\n"
            f"  4. If timing_target is NEXT, PREVIOUS, or NAMED_PERIOD, explicitly address primary_timing_evidence (including its exact lord and dates) rather than only discussing the current period.\n"
            f"  5. Never present planetary placements as established causes of debt, anxiety, financial hardship, or illness (use 'in traditional Vedic symbolism' framing); separate practical guidance from Jyotish symbolism.\n"
            f"  6. Unavailable transit data means transits were NOT evaluated; NEVER claim an event 'can start' or 'is possible within the next 6 months' when timing_windows are unavailable."
        )
        if nodal_facts_lines:
            grounding_context += (
                "\n- Verified nodal chart facts & strength limitations:\n"
                + "\n".join(nodal_facts_lines)
                + "\n  * MANDATORY: State the verified Rashi, House, and sign dignity classification above. "
                "Do NOT claim house placements are unavailable. "
                "Do NOT interpret 'neutral_sign' as medium, average, or neutral overall planetary strength. "
                "Do NOT invent a nodal strength calculation; clearly distinguish available placement facts from the unavailable overall strength evaluation."
            )
        if combustion_facts_lines:
            grounding_context += (
                "\n- Verified planetary degree & combustion limitation facts:\n"
                + "\n".join(combustion_facts_lines)
                + "\n  * MANDATORY: Exact planetary longitudes and degrees within Rashi ARE available above. "
                "Do NOT claim planetary degrees, longitudes, or Sun-planet coordinates are missing or unavailable. "
                "State the verified Rashi, House, and degree_in_rashi for the Sun and target planet, and explain that "
                "the automated combustion orb calculation is unavailable (`combustion_calculation_unavailable`)."
            )
        if conversation_history:
            hist_lines = [f"{t.get('role', 'user')}: {t.get('content', '')}" for t in conversation_history[-4:]]
            grounding_context += "\n- Preceding conversation:\n  " + "\n  ".join(hist_lines)
        fu_int = followup_ctx.get("followup_intent")
        if fu_int == "TRANSLATE":
            grounding_context += "\n- FOLLOW-UP TASK (TRANSLATE): Translate ONLY the preceding assistant response into natural Hindi (Devanagari script). Do NOT introduce new chart interpretations."
        elif fu_int == "SUMMARIZE":
            grounding_context += "\n- FOLLOW-UP TASK (SUMMARIZE): Summarize ONLY the preceding assistant response in 1-2 short Hinglish sentences, preserving its exact facts and uncertainty without adding new planets or interpretations."
        user_prompt = user_prompt + grounding_context

        response_text, meta = await _run_gemini_teacher(
            prompt=user_prompt,
            system_prompt=sys_inst,
            custom_gemini_client=custom_gemini_client,
            gemini_runner=gemini_runner,
        )
        response_mode = "LLM_ASSISTED"
        response_source = "GEMINI"
        renderer_model = meta.get("model") or "gemini-3.5-flash-lite"
        in_tokens = int(meta.get("input_tokens") or 0)
        out_tokens = int(meta.get("output_tokens") or 0)

    is_grounded, val_reasons, qc_details = validate_teacher_response_detailed(
        response_text=response_text,
        chart_facts=norm_chart,
        verdict=verdict,
        citations=citations,
        fired_rules=fired_rules,
        question_domain=q_domain,
        transit_data_available=transit_available,
        supported_timing_windows=supported_timing_windows,
        question_text=q_text,
        timing_target=timing_target,
        conversation_history=conversation_history,
        primary_domain_verdict=verdict,
    )
    if timing_target == "NEXT" and isinstance(primary_timing_evidence, dict):
        next_ad = str(primary_timing_evidence.get("antardasha") or "").lower()
        if next_ad and next_ad not in (response_text or "").lower() and "next" not in (response_text or "").lower():
            is_grounded = False
            val_reasons.append(f"Timing target mismatch: asked about next Antardasha ({next_ad}) but response omitted it.")
            qc_details["semantic_grounding_status"] = "FAIL"

    # Deterministic fallback if LLM_ASSISTED output failed validation (§2 Stage C)
    if response_source == "GEMINI" and not is_grounded:
        fallback_reason = "; ".join(val_reasons)
        response_mode = "RULE_BASED"
        response_source = "RULE_BASED_FALLBACK"
        response_text = _build_deterministic_rule_based_answer(
            q_text=q_text,
            q_domain=q_domain,
            verdict=verdict,
            domain_verdicts=domain_verdicts or None,
            approved_facts=approved_facts,
            approved_interpretations=approved_interpretations,
            verified_dasha_facts=verified_dasha_facts_obj,
            timing_target=timing_target,
            primary_timing_evidence=primary_timing_evidence,
            missing_info_list=missing_info_list,
            optional_practical_guidance=optional_practical_guidance,
            explain_evidence=explain_evidence,
        )
        structured_answer_plan["response_mode"] = "RULE_BASED"
        structured_answer_plan["fallback_reason"] = fallback_reason
        is_grounded, val_reasons, qc_details = validate_teacher_response_detailed(
            response_text=response_text,
            chart_facts=norm_chart,
            verdict=verdict,
            citations=citations,
            fired_rules=fired_rules,
            question_domain=q_domain,
            transit_data_available=transit_available,
            supported_timing_windows=supported_timing_windows,
        )

    structured_claims = {
        "response_text": response_text,
        "factual_claims": approved_facts,
        "referenced_evidence_ids": evidence_ids,
        "interpretation_claims": [ai["evidence_id"] for ai in approved_interpretations],
        "verdict": verdict,
        "verdict_scope": q_domain,
        "timing_target": timing_target,
        "timing_claims": primary_timing_evidence,
        "limitations": missing_info_list,
    }

    return {
        "example_id": example_id,
        "chart_id": chart_id,
        "question_id": q_id,
        "dataset_version": dataset_version,
        "source": "synthetic_api_calculated",
        "split": split,
        "user_context": {
            "age_group": birth_profile.get("age_group"),
            "birth_time_known": birth_profile.get("birth_time_known", True),
            "language": question_record.get("language", "en"),
            "conversation_history": conversation_history or [],
        },
        "question": {
            "text": q_text,
            "domain": q_domain,
            "intent": question_record.get("intent") or routed.get("intent"),
            "question_type": q_type,
            "sampling_category": question_record.get("sampling_category"),
            "difficulty": question_record.get("difficulty"),
            "style": question_record.get("style"),
            "emotional_tone": question_record.get("emotion"),
        },
        "calculation_context": {
            "zodiac_system": "Sidereal",
            "ayanamsa": "Lahiri",
            "house_system": "Whole-Sign",
            "reference_date": reference_date,
        },
        "chart_facts": {
            "lagna": norm_chart.get("ascendant"),
            "planets": norm_chart.get("planets", {}),
            "houses": norm_chart.get("houses", {}),
        },
        "timing_context": {
            "required": timing_required,
            "reference_datetime": reference_date,
            "mahadasha": {
                "lord": maha,
                "start_date": norm_dasha.get("mahadasha_start_date"),
                "end_date": norm_dasha.get("mahadasha_end_date"),
            },
            "antardasha": {
                "lord": antar,
                "start_date": norm_dasha.get("start_date"),
                "end_date": norm_dasha.get("end_date"),
            },
            "pratyantardasha": None,
            "transits": None,
            "timing_windows": supported_timing_windows,
            "dasha_data_available": dasha_available,
            "transit_data_available": transit_available,
            "dasha_period_certainty": "known" if (birth_profile.get("birth_time_known", True) and dasha_available) else "uncertain",
            "event_timing_certainty": "unavailable_without_verified_transits_and_event_windows" if timing_required else "not_applicable",
        },
        "reasoning_context": {
            "evaluated_rules": evaluated_rules_structured,
            "fired_rules": fired_rules,
            "supporting_factors": rationale.get("supporting_evidence", []),
            "challenging_factors": rationale.get("conflicting_evidence", []),
            "neutral_factors": rationale.get("neutral_evidence", []),
            "verdict": verdict,
            "verdict_scope": q_domain,
            "domain_verdicts": domain_verdicts or None,
            "timing_certainty": (
                "uncertain"
                if not (birth_profile.get("birth_time_known", True) and dasha_available)
                else ("dasha_known_event_timing_unavailable" if (timing_required and not supported_timing_windows) else "dasha_known")
            ),
            "missing_information": sorted(set(missing_reasons + (["verified_transit_data_unavailable"] if not transit_available else []))),
            "limitations": sorted(set(material_limitations + (val_reasons if not is_grounded else []))),
            "conflict_summary": {k: len(v.get("conflicting", [])) for k, v in conflict_res.items()},
        },
        "answer_plan": structured_answer_plan,
        "structured_claims": structured_claims,
        "response": response_text,
        "citations": citations,
        "source_references": [],
        "provenance": {
            "chart_api_provider": api_meta["chart_api_provider"],
            "dasha_api_provider": api_meta["dasha_api_provider"],
            "response_source": response_source,
            "renderer_model": renderer_model,
            "prompt_version": "llm_renderer_v1",
            "rule_engine_version": "stage8_v1",
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "validation_metadata": {
            "chart_calculation_version": "freeastrologyapi_v1_lahiri_topocentric",
            "knowledge_version": "bhava_kb_v1.1",
            "rule_version": "stage8_v1",
            "renderer_version": "llm_renderer_v2_answer_plan",
            "validator_version": "semantic_validator_v2.1",
            "evidence_dependencies": evidence_ids,
            "automated_validation_status": qc_details.get("semantic_grounding_status"),
            "human_review_status": "pending",
        },
        "quality_control": {
            "schema_valid": True,
            "chart_verified": True,
            "api_provenance_verified": api_meta.get("chart_api_provider") == "FreeAstrologyAPI",
            "planetary_consistency_verified": qc_details["planetary_consistency_verified"],
            "dasha_reference_verified": dasha_available,
            "rules_verified": len(evaluated_rules_structured) > 0 if q_domain not in ("out_of_scope", "fact") else None,
            "response_grounded": (
                None
                if (not response_text or qc_details.get("semantic_grounding_status") == "NEEDS_REVIEW")
                else is_grounded
            ),
            "semantic_grounding_status": qc_details.get("semantic_grounding_status") if response_text else None,
            "timing_claims_verified": qc_details["timing_claims_verified"],
            "question_answer_alignment": qc_details.get("question_answer_alignment"),
            "validation_checks": qc_details.get("validation_checks"),
            "verdict_consistency_verified": verdict in ("favorable", "mixed", "challenging", "unavailable"),
            "validation_errors": val_reasons,
            "review_status": "pending",
            "approved_for_training": False,
        },
    }
