"""
Eight-Category Question Bank & Rule-Specific Chart Filter (backend/reasoning/question_bank.py)
-----------------------------------------------------------------------------------------------
Maps user queries to the 8 agreed question_type categories and domain classification,
assigns question_id, and evaluates rule-specific chart_filter conditions.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

_ASTRO_HOUSE_RE = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth)\s+house\b",
    re.IGNORECASE,
)


def _has_keyword(q_low: str, kw: str) -> bool:
    """Word-boundary keyword check; avoids matching 'car' inside 'career'/'scared' or astrological 'N-th house' as property."""
    text = _ASTRO_HOUSE_RE.sub(" ", q_low) if kw == "house" else q_low
    return re.search(rf"\b{re.escape(kw.lower())}\b", text) is not None


EIGHT_QUESTION_CATEGORIES: Tuple[str, ...] = (
    "career",
    "marriage",
    "finance",
    "education",
    "property",
    "health",
    "multi_domain",
    "dasha_timing",
)


QUESTION_BANK: List[Dict[str, Any]] = [
    {
        "question_id": "QB_CAR_001",
        "question_type": "career",
        "domain": "career",
        "keywords": ["job", "career", "promotion", "switch", "startup", "business", "profession", "naukri", "appraisal"],
        "chart_filter": {
            "requires_birth_time": True,
            "requires_reliable_moon_sign": False,
            "requires_reliable_moon_longitude": False,
            "requires_reliable_dasha": False,
            "required_facts": ["10th_house", "10th_lord"],
        },
        "synthetic_test_questions": [
            "Will I get a job switch this year?",
            "Should I continue my job or start a business?",
        ],
    },
    {
        "question_id": "QB_MAR_001",
        "question_type": "marriage",
        "domain": "marriage",
        "keywords": ["marriage", "married", "shaadi", "vivah", "spouse", "partner", "relationship", "love marriage"],
        "chart_filter": {
            "requires_birth_time": True,
            "requires_reliable_moon_sign": False,
            "requires_reliable_moon_longitude": False,
            "requires_reliable_dasha": False,
            "required_facts": ["7th_house", "7th_lord"],
        },
        "synthetic_test_questions": [
            "When will I get married?",
            "Meri shaadi kab hogi?",
        ],
    },
    {
        "question_id": "QB_FIN_001",
        "question_type": "finance",
        "domain": "finance",
        "keywords": ["finance", "finances", "financial", "money", "wealth", "income", "salary", "cash", "debt", "investment", "paise"],
        "chart_filter": {
            "requires_birth_time": True,
            "requires_reliable_moon_sign": False,
            "requires_reliable_moon_longitude": False,
            "requires_reliable_dasha": False,
            "required_facts": ["2nd_house", "11th_house"],
        },
        "synthetic_test_questions": [
            "How will my financial situation be?",
        ],
    },
    {
        "question_id": "QB_EDU_001",
        "question_type": "education",
        "domain": "education",
        "keywords": ["education", "study", "studies", "exam", "college", "degree", "academic", "padhai"],
        "chart_filter": {
            "requires_birth_time": True,
            "requires_reliable_moon_sign": False,
            "requires_reliable_moon_longitude": False,
            "requires_reliable_dasha": False,
            "required_facts": ["4th_house", "5th_house"],
        },
        "synthetic_test_questions": [
            "How does my chart support higher education?",
        ],
    },
    {
        "question_id": "QB_PRP_001",
        "question_type": "property",
        "domain": "property",
        "keywords": ["property", "house", "home", "real estate", "land", "vehicle", "car", "flat", "ghar", "makan"],
        "chart_filter": {
            "requires_birth_time": True,
            "requires_reliable_moon_sign": False,
            "requires_reliable_moon_longitude": False,
            "requires_reliable_dasha": False,
            "required_facts": ["4th_house", "4th_lord"],
        },
        "synthetic_test_questions": [
            "Will I buy a house or property soon?",
        ],
    },
    {
        "question_id": "QB_HLT_001",
        "question_type": "health",
        "domain": "health",
        "keywords": ["health", "wellness", "sleep", "stress", "mental peace", "fatigue", "vitality", "energy", "sehat"],
        "chart_filter": {
            "requires_birth_time": True,
            "requires_reliable_moon_sign": True,
            "requires_reliable_moon_longitude": False,
            "requires_reliable_dasha": False,
            "required_facts": ["ascendant", "6th_house", "moon"],
        },
        "synthetic_test_questions": [
            "What does my chart indicate about stress and mental peace?",
        ],
    },
    {
        "question_id": "DASHA_001",
        "question_type": "dasha_timing",
        "domain": "dasha_timing",
        "keywords": ["mahadasha", "antardasha", "dasha", "pratyantardasha", "period", "timing"],
        "chart_filter": {
            "requires_birth_time": False,
            "requires_reliable_moon_longitude": True,
            "requires_reliable_dasha": True,
            "required_facts": ["dasha"],
        },
        "synthetic_test_questions": [
            "What does my current Mahadasha indicate?",
        ],
    },
    {
        "question_id": "MOON_SIGN_001",
        "question_type": "health",
        "domain": "astrology_fact",
        "keywords": ["moon sign", "chandra rashi", "meri rashi"],
        "chart_filter": {
            "requires_birth_time": False,
            "requires_reliable_moon_sign": True,
            "requires_reliable_moon_longitude": False,
            "requires_reliable_dasha": False,
            "required_facts": ["moon"],
        },
        "synthetic_test_questions": [
            "What is my Moon sign?",
        ],
    },
    {
        "question_id": "QB_MUL_001",
        "question_type": "multi_domain",
        "domain": "multi_domain",
        "keywords": ["work-life balance", "both", "saath-saath", "along with"],
        "chart_filter": {
            "requires_birth_time": True,
            "requires_reliable_moon_sign": False,
            "requires_reliable_moon_longitude": False,
            "requires_reliable_dasha": True,
            "required_facts": ["10th_house", "7th_house", "dasha"],
        },
        "synthetic_test_questions": [
            "How will my current Dasha affect both my career and marriage?",
        ],
    },
]


def classify_eight_question_type(
    user_question: str,
    detected_domain: Optional[str] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Maps user_question (and optional upstream detected_domain) to one of the
    8 canonical categories:
      career, marriage, finance, education, property, health, multi_domain, dasha_timing.
    Returns (question_id, question_type, chart_filter_with_domain).
    """
    q_low = (user_question or "").lower().strip()
    dom = (detected_domain or "").lower().strip()

    # Specific Moon-sign lookup rule-specific filter
    moon_entry = next(e for e in QUESTION_BANK if e["question_id"] == "MOON_SIGN_001")
    if any(kw in q_low for kw in moon_entry["keywords"]) and not any(
        w in q_low for w in ["house", "dasha", "marriage", "career", "job"]
    ):
        cf = dict(moon_entry["chart_filter"])
        cf["domain"] = moon_entry["domain"]
        return moon_entry["question_id"], moon_entry["question_type"], cf

    # Multi-domain detection if >= 2 distinct life domains appear in the query (word-boundary matched)
    matched_domains = []
    for entry in QUESTION_BANK:
        qt = entry["question_type"]
        if qt in ("multi_domain", "dasha_timing") or entry["question_id"] == "MOON_SIGN_001":
            continue
        if any(_has_keyword(q_low, kw) for kw in entry["keywords"]):
            matched_domains.append(qt)

    if len(set(matched_domains)) >= 2 or dom == "multi_domain":
        mul_entry = next(e for e in QUESTION_BANK if e["question_type"] == "multi_domain")
        cf = dict(mul_entry["chart_filter"])
        cf["domain"] = mul_entry["domain"]
        return mul_entry["question_id"], "multi_domain", cf

    # Direct single-domain match
    if len(matched_domains) == 1:
        qt = matched_domains[0]
        entry = next(e for e in QUESTION_BANK if e["question_type"] == qt)
        cf = dict(entry["chart_filter"])
        cf["domain"] = entry["domain"]
        return entry["question_id"], qt, cf

    # Dasha timing match
    if any(kw in q_low for kw in ["dasha", "mahadasha", "antardasha", "pratyantardasha"]) or dom in ("dasha", "dasha_timing"):
        das_entry = next(e for e in QUESTION_BANK if e["question_type"] == "dasha_timing")
        cf = dict(das_entry["chart_filter"])
        cf["domain"] = das_entry["domain"]
        return das_entry["question_id"], "dasha_timing", cf

    # Upstream domain fallback
    if dom in EIGHT_QUESTION_CATEGORIES:
        entry = next(e for e in QUESTION_BANK if e["question_type"] == dom)
        cf = dict(entry["chart_filter"])
        cf["domain"] = entry["domain"]
        return entry["question_id"], dom, cf

    das_entry = next(e for e in QUESTION_BANK if e["question_type"] == "dasha_timing")
    cf = dict(das_entry["chart_filter"])
    cf["domain"] = das_entry["domain"]
    return das_entry["question_id"], "dasha_timing", cf


def check_chart_filter(chart_filter: Dict[str, Any], chart_facts: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Evaluates rule-specific chart_filter requirements against chart_facts.
    Avoids blocking all questions with one global birth_time_known check.
    """
    missing: List[str] = []

    if chart_filter.get("requires_birth_time", False) and not chart_facts.get("birth_time_known", True):
        missing.append("birth_time_known=false")

    if chart_filter.get("requires_reliable_moon_sign", False) and chart_facts.get("moon_sign_uncertain", False):
        missing.append("moon_sign_uncertain=true")

    if chart_filter.get("requires_reliable_moon_longitude", False):
        if chart_facts.get("nakshatra_uncertain", False) or chart_facts.get("moon_sign_uncertain", False):
            missing.append("moon_longitude_uncertain=true")

    if chart_filter.get("requires_reliable_dasha", False):
        if chart_facts.get("dasha_uncertain", False) or not (chart_facts.get("dasha") or chart_facts.get("mahadasha")):
            missing.append("dasha_uncertain_or_missing=true")

    return len(missing) == 0, missing
