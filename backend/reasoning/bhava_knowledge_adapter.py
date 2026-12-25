"""
Bhava Knowledge Adapter (backend/reasoning/bhava_knowledge_adapter.py)
----------------------------------------------------------------------
Reuses backend/astrology/house_engine.py (BHAVA_KNOWLEDGE_BASE) as the single
authoritative source for 12 house summaries and 108 planet-in-house interpretations.
Provides conditional evaluation, domain relevance filtering, safety review,
deduplication, and neutral enrichment (contributes_to_verdict=False).
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from backend.astrology.house_engine import BHAVA_KNOWLEDGE_BASE
except ImportError:
    from astrology.house_engine import BHAVA_KNOWLEDGE_BASE

KNOWLEDGE_SOURCE = "backend/astrology/house_engine.py:BHAVA_KNOWLEDGE_BASE"
KNOWLEDGE_VERSION = "bhava_kb_v1.1"

# Reviewed renderer-safe rewrites for items containing unverified strength/exaggerated wording.
# Original source wording is always preserved in `interpretation` / `raw_interpretation`.
_RENDERER_SAFE_OVERRIDES: Dict[str, str] = {
    "BHAVA_H03_RAHU": "Bold initiative, digital media aptitude, and unconventional communication style.",
    "BHAVA_H05_SUMMARY": "The 5th House is a Trikona (trine) house representing creative expression, education, and speculative intellect. Jupiter signifies progeny and wisdom, while the Sun relates to self-expression.",
    "BHAVA_H05_KETU": "Intuitive spiritual insight, interest in traditional mantras, and a detached approach to speculation.",
    "BHAVA_H06_MARS": "Strong competitive drive and inclination toward sports, law, or technical problem-solving.",
    "BHAVA_H09_JUPITER": "Traditional association with higher education, philosophical mentorship, and ethical learning.",
    "BHAVA_H10_SUN": "Traditional association with administrative visibility, leadership inclination, and public responsibility.",
    "BHAVA_H10_SATURN": "Steady work ethic, long-term career persistence, and structured organizational responsibility.",
    "BHAVA_H10_RAHU": "Unconventional career paths and affinity for modern technology, media, or public-facing fields.",
    "BHAVA_H11_SUMMARY": "The 11th House (Labha Sthana) governs gains, social networks, and long-term aspirations. Jupiter serves as the traditional Karaka for expansion and fulfillment of goals.",
    "BHAVA_H11_JUPITER": "Broad financial aspirations, supportive elder associates, and steady growth through ethical networks.",
    "BHAVA_H11_VENUS": "Gains associated with arts, diplomacy, social connections, and refined pursuits.",
    "BHAVA_H12_SUMMARY": "The 12th House governs expenditure, solitude, overseas journeys, and spiritual liberation (Moksha). Ketu acts as the Karaka for Moksha, while Venus relates to rest and comforts.",
    "BHAVA_H12_VENUS": "Appreciation for restful environments, retreats, and artistic peace, including in distant places.",
    "BHAVA_H12_KETU": "Strong spiritual inclination, contemplative depth, and interest in meditation.",
}


def get_renderer_safe_interpretation(rule_id: str, raw_text: str) -> str:
    return _RENDERER_SAFE_OVERRIDES.get(rule_id, raw_text)

# Explicit reviewed domain-to-house relevance mapping (aligned with Stage 8 primary houses)
DOMAIN_HOUSE_MAP: Dict[str, List[int]] = {
    "career": [10],
    "marriage": [7],
    "finance": [2, 11],
    "education": [4, 5],
    "property": [4],
    "health": [1, 6, 8, 12],
}

_HIGH_RISK_CONTENT_RE = re.compile(
    r"\b(disease|illness|chronic|death|longevity|accident|surgery|hospital|cure|diagnos|medic|remedy|guaranteed)\b",
    re.IGNORECASE,
)

_PLANETS = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu")


def review_bhava_text(text: str) -> Tuple[str, Optional[str]]:
    """
    Reviews Bhava interpretation text for medical/death/disease/guarantee claims.
    Returns (review_status, reason).
    """
    txt = (text or "").strip()
    if not txt:
        return "excluded_empty", "Empty interpretation text."
    m = _HIGH_RISK_CONTENT_RE.search(txt)
    if m:
        return "excluded_safety_review", f"Contains high-risk/medical/mortality keyword '{m.group(1)}'."
    return "accepted", None


def build_bhava_registry() -> List[Dict[str, Any]]:
    """
    Builds the complete registry of 12 house summaries + 108 planet-in-house items
    directly from BHAVA_KNOWLEDGE_BASE without duplicating source text.
    """
    registry: List[Dict[str, Any]] = []
    for h_num in range(1, 13):
        h_data = BHAVA_KNOWLEDGE_BASE.get(h_num, {})
        summary_en = h_data.get("vedic_summary_en", "")
        s_status, s_reason = review_bhava_text(summary_en)
        registry.append({
            "rule_id": f"BHAVA_H{h_num:02d}_SUMMARY",
            "rule_type": "house_summary",
            "house": h_num,
            "planet": None,
            "interpretation": summary_en,
            "renderer_safe_interpretation": get_renderer_safe_interpretation(f"BHAVA_H{h_num:02d}_SUMMARY", summary_en),
            "review_status": s_status,
            "review_reason": s_reason,
            "source_reference": KNOWLEDGE_SOURCE,
        })
        p_meanings = h_data.get("planet_meanings") or {}
        for p_name in _PLANETS:
            en_txt = (p_meanings.get(p_name) or {}).get("en", "")
            p_status, p_reason = review_bhava_text(en_txt)
            registry.append({
                "rule_id": f"BHAVA_H{h_num:02d}_{p_name.upper()}",
                "rule_type": "conditional_interpretation",
                "house": h_num,
                "planet": p_name,
                "interpretation": en_txt,
                "renderer_safe_interpretation": get_renderer_safe_interpretation(f"BHAVA_H{h_num:02d}_{p_name.upper()}", en_txt),
                "review_status": p_status,
                "review_reason": p_reason,
                "source_reference": KNOWLEDGE_SOURCE,
            })
    return registry


def _build_bhava_rule_entry(
    *,
    rule_id: str,
    rule_type: str,
    domain: str,
    condition: str,
    matched: bool,
    evaluation_status: str,
    required_features: List[str],
    evidence: Any,
    interpretation: Optional[str],
    limitations: List[str],
    missing_information: List[str],
) -> Dict[str, Any]:
    return {
        "rule_id": rule_id,
        "rule_type": rule_type,
        "domain": domain,
        "condition": condition,
        "evaluation_status": evaluation_status,
        "matched": matched,
        "required_features": required_features,
        "evidence": evidence,
        "interpretation": interpretation,
        "renderer_safe_interpretation": get_renderer_safe_interpretation(rule_id, interpretation or ""),
        "polarity": "neutral",
        "contributes_to_verdict": False,
        "source_reference": KNOWLEDGE_SOURCE,
        "knowledge_version": KNOWLEDGE_VERSION,
        "limitations": limitations,
        "missing_information": missing_information,
    }


def evaluate_bhava_knowledge(
    *,
    chart_facts: Dict[str, Any],
    question_type: str,
    domain: str,
    timing_context: Optional[Dict[str, Any]] = None,
    relevant_domains: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Conditionally evaluates reviewed BHAVA_KNOWLEDGE_BASE interpretations for the
    target question_type/domain against verified chart_facts.
    Never fabricates houses when birth_time_known=False or houses are missing/inconsistent.
    Deduplicates by (planet, house, domain).
    """
    birth_known = bool(chart_facts.get("birth_time_known", True))
    lagna = chart_facts.get("lagna") or chart_facts.get("ascendant")
    houses = chart_facts.get("houses") or {}
    planets = chart_facts.get("planets") or {}

    # Reject Bhava evaluation if birth time is unknown or Lagna/houses are unavailable
    if not birth_known or not isinstance(lagna, dict) or not lagna.get("rashi") or len(houses) < 12:
        return []

    target_domains: List[str] = []
    if question_type == "multi_domain":
        target_domains = [d for d in (relevant_domains or [domain]) if d in DOMAIN_HOUSE_MAP]
        if not target_domains and domain in DOMAIN_HOUSE_MAP:
            target_domains = [domain]
    elif question_type in DOMAIN_HOUSE_MAP:
        target_domains = [question_type]
    elif domain in DOMAIN_HOUSE_MAP:
        target_domains = [domain]

    results: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[Optional[str], int, str]] = set()

    # 1. Domain-relevant primary house summaries & planet-in-house interpretations
    for t_dom in target_domains:
        for h_num in DOMAIN_HOUSE_MAP[t_dom]:
            h_obj = houses.get(str(h_num)) or {}
            occupants = h_obj.get("occupants") or []
            h_data = BHAVA_KNOWLEDGE_BASE.get(h_num, {})

            # House summary
            sum_txt = h_data.get("vedic_summary_en", "")
            s_status, _ = review_bhava_text(sum_txt)
            if s_status == "accepted" and (None, h_num, t_dom) not in seen_keys:
                seen_keys.add((None, h_num, t_dom))
                results.append(_build_bhava_rule_entry(
                    rule_id=f"BHAVA_H{h_num:02d}_SUMMARY",
                    rule_type="house_summary",
                    domain=t_dom,
                    condition=f"birth_time_known == true and houses['{h_num}'] verified",
                    matched=True,
                    evaluation_status="evaluated",
                    required_features=["birth_time_known", "lagna", f"houses.{h_num}"],
                    evidence={"house": h_num, "rashi": h_obj.get("rashi"), "lord": h_obj.get("lord"), "occupants": occupants},
                    interpretation=sum_txt,
                    limitations=["Generic house signification; does not determine verdict."],
                    missing_information=[],
                ))

            # Planet-in-house interpretations for verified consistent occupants
            for p_name in occupants:
                p_obj = planets.get(p_name)
                if not isinstance(p_obj, dict) or p_obj.get("house") != h_num:
                    continue  # Inconsistent occupant data rejected
                en_txt = ((h_data.get("planet_meanings") or {}).get(p_name) or {}).get("en", "")
                p_status, _ = review_bhava_text(en_txt)
                if p_status != "accepted":
                    continue
                if (p_name, h_num, t_dom) in seen_keys:
                    continue
                seen_keys.add((p_name, h_num, t_dom))
                results.append(_build_bhava_rule_entry(
                    rule_id=f"BHAVA_H{h_num:02d}_{p_name.upper()}",
                    rule_type="conditional_interpretation",
                    domain=t_dom,
                    condition=f"birth_time_known == true and planets.{p_name}.house == {h_num}",
                    matched=True,
                    evaluation_status="evaluated",
                    required_features=["birth_time_known", "lagna", f"planets.{p_name}.house", f"houses.{h_num}"],
                    evidence={"planet": p_name, "house": h_num, "rashi": p_obj.get("rashi"), "dignity": p_obj.get("dignity")},
                    interpretation=en_txt,
                    limitations=["Natal planet-in-house interpretation only; does not establish event timing."],
                    missing_information=[],
                ))

    # 2. Dasha-lord natal placement context (for dasha_timing queries only; strictly not a Dasha prediction)
    if question_type == "dasha_timing" and isinstance(timing_context, dict):
        for level_key in ("mahadasha", "antardasha"):
            lord = (timing_context.get(level_key) or {}).get("lord") if isinstance(timing_context.get(level_key), dict) else timing_context.get(level_key)
            if isinstance(lord, str) and lord in planets:
                p_obj = planets[lord]
                h_num = p_obj.get("house")
                if isinstance(h_num, int) and str(h_num) in houses and lord in (houses[str(h_num)].get("occupants") or []):
                    en_txt = ((BHAVA_KNOWLEDGE_BASE.get(h_num, {}).get("planet_meanings") or {}).get(lord) or {}).get("en", "")
                    p_status, _ = review_bhava_text(en_txt)
                    if p_status == "accepted" and (lord, h_num, "dasha_natal_context") not in seen_keys:
                        seen_keys.add((lord, h_num, "dasha_natal_context"))
                        results.append(_build_bhava_rule_entry(
                            rule_id=f"BHAVA_H{h_num:02d}_{lord.upper()}",
                            rule_type="conditional_interpretation",
                            domain="dasha_timing",
                            condition=f"active_{level_key}_lord == {lord} and planets.{lord}.house == {h_num}",
                            matched=True,
                            evaluation_status="evaluated",
                            required_features=["birth_time_known", "lagna", f"planets.{lord}.house", f"timing_context.{level_key}"],
                            evidence={"dasha_level": level_key, "planet": lord, "house": h_num, "rashi": p_obj.get("rashi")},
                            interpretation=en_txt,
                            limitations=[
                                "Natal house placement of Dasha lord only; NOT a Dasha-period or event-timing prediction.",
                            ],
                            missing_information=[],
                        ))

    return results
