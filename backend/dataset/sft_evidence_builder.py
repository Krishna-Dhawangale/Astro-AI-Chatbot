"""Shared evidence serializer for Qwen3-8B SFT export and production inference."""

import re
from typing import Any, Dict, List, Set

SFT_SYSTEM_INSTRUCTION = (
    "You are an evidence-grounded Vedic astrology assistant. Answer the user's question using only supplied "
    "chart facts and approved traditional astrological evidence. Distinguish calculated facts from traditional "
    "interpretations. Do not invent planetary placements, house positions, Dasha periods or dates. Do not "
    "guarantee future events or present astrology as a scientifically validated prediction method. Explain "
    "missing information and uncertainty when relevant. Preserve conversation context and respond naturally in "
    "the user's language."
)

PLANETS = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu")
ORD_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
}
DOMAIN_HOUSES = {
    "career": {1, 6, 10, 11},
    "marriage": {1, 2, 5, 7, 8, 12},
    "finance": {1, 2, 5, 9, 11},
    "education": {4, 5, 9},
    "property": {4, 11, 12},
    "health": {1, 6, 8, 12},
    "dasha": {1, 7, 10, 11},
    "follow_up": {1, 2, 7, 10, 11},
}


def normalize_language_code(lang: Any) -> str:
    s = str(lang or "en").strip().lower()
    if s in ("hindi", "hi"):
        return "hi"
    if s == "hinglish":
        return "hinglish"
    return "en"


def _extract_mentions(text: str) -> Dict[str, Set[Any]]:
    tl = (text or "").lower()
    planets = {p for p in PLANETS if re.search(rf"\b{p.lower()}\b", tl)}
    houses: Set[int] = set()
    for m in re.finditer(r"\b(?:house\s+(\d{1,2})|(\d{1,2})(?:st|nd|rd|th)\s+house)\b", tl):
        h = int(m.group(1) or m.group(2))
        if 1 <= h <= 12:
            houses.add(h)
    for w, h in ORD_WORDS.items():
        if re.search(rf"\b{w}\s+(?:house|lord)\b", tl):
            houses.add(h)
    return {"planets": planets, "houses": houses}


def build_sft_user_prompt(rec: Dict[str, Any]) -> str:
    """Build leakage-free, relevant-only evidence + user question prompt for SFT and inference."""
    q_obj = rec.get("question") or {}
    q_text = q_obj.get("text") or ""
    dom = q_obj.get("domain") or "other"
    lang = normalize_language_code(q_obj.get("language"))
    cf = rec.get("chart_facts") or {}
    tc = rec.get("timing_context") or {}
    rc = rec.get("reasoning_context") or {}
    ap = rec.get("answer_plan") or {}
    uc = rec.get("user_context") or {}
    hist = uc.get("conversation_history") or []

    bt_known = bool(cf.get("birth_time_known", True))
    ref_date = (
        rec.get("reference_date")
        or (rec.get("calculation_context") or {}).get("reference_date")
        or tc.get("reference_datetime")
        or "2026-10-15T00:00:00+00:00"
    )

    lines: List[str] = [
        f"Domain: {dom} | Language: {lang} | Birth Time Known: {bt_known} | Reference Date: {ref_date}"
    ]

    if not bt_known:
        lines.append(
            "Chart Status: Incomplete (birth time unknown). Unavailable: ascendant, houses, house_lordships, "
            "planetary_houses, moon_rashi_stability, nakshatra_stability, mahadasha, antardasha."
        )
    else:
        asc = cf.get("ascendant") or cf.get("lagna") or {}
        if asc.get("rashi"):
            lines.append(f"Ascendant (Lagna): {asc.get('rashi')} (Lord: {asc.get('rashi_lord')})")

        hist_text = " ".join(str(t.get("content") or "") for t in hist)
        ev_text = str(ap.get("approved_facts") or "") + " " + " ".join(
            str(x)
            for x in (
                (rc.get("supporting_factors") or [])
                + (rc.get("challenging_factors") or [])
                + (rc.get("neutral_factors") or [])
            )
        )
        mentions = _extract_mentions(q_text + " " + hist_text + " " + ev_text)
        rel_houses = set(DOMAIN_HOUSES.get(dom, {1, 7, 10})) | mentions["houses"]
        rel_planets = set(mentions["planets"])

        houses_cf = cf.get("houses") or {}
        planets_cf = cf.get("planets") or {}
        house_lines: List[str] = []
        for h in sorted(rel_houses):
            ho = houses_cf.get(str(h)) or houses_cf.get(h)
            if isinstance(ho, dict):
                lord = ho.get("lord")
                if lord:
                    rel_planets.add(lord)
                occ = ho.get("occupants") or []
                for op in occ:
                    rel_planets.add(op)
                house_lines.append(f"H{h} ({ho.get('rashi')}, lord: {lord}, occupants: {occ or 'empty'})")
        if house_lines:
            lines.append("Relevant Houses: " + "; ".join(house_lines))

        md = tc.get("mahadasha") or {}
        ad = tc.get("antardasha") or {}
        if md.get("lord"):
            rel_planets.add(md["lord"])
        if ad.get("lord"):
            rel_planets.add(ad["lord"])

        p_lines: List[str] = []
        for pn in sorted(rel_planets):
            po = planets_cf.get(pn)
            if isinstance(po, dict):
                pada = po.get("pada") or po.get("nakshatra_pada")
                p_lines.append(
                    f"{pn}: {po.get('rashi')} H{po.get('house')} (dignity: {po.get('dignity')}, "
                    f"nakshatra: {po.get('nakshatra')} Pada {pada}, retrograde: {po.get('retrograde')})"
                )
        if p_lines:
            lines.append("Relevant Planets: " + "; ".join(p_lines))

        if md.get("lord") and ad.get("lord"):
            lines.append(
                f"Active Dasha: {md['lord']} Mahadasha ({md.get('start_date')} to {md.get('end_date')}), "
                f"{ad['lord']} Antardasha ({ad.get('start_date')} to {ad.get('end_date')})"
            )

        vdf = ap.get("verified_dasha_facts") or {}
        if vdf.get("next_antardasha"):
            na = vdf["next_antardasha"]
            lines.append(
                f"Next Antardasha: {na.get('mahadasha')}-{na.get('antardasha')} ({na.get('start_date')} to {na.get('end_date')})"
            )
        if vdf.get("previous_antardasha"):
            pa = vdf["previous_antardasha"]
            lines.append(
                f"Previous Antardasha: {pa.get('mahadasha')}-{pa.get('antardasha')} ({pa.get('start_date')} to {pa.get('end_date')})"
            )

        # Fired rules & approved Bhava interpretations (no target answer_plan leakage)
        fired = rc.get("fired_rules") or []
        if fired:
            lines.append("Fired Rules: " + ", ".join(fired))
        bhava = ap.get("bhava_interpretations") or ap.get("approved_interpretations") or []
        if bhava:
            b_strs = [f"{b.get('rule_id') or b.get('evidence_id')}: {b.get('interpretation')}" for b in bhava[:6] if isinstance(b, dict)]
            if b_strs:
                lines.append("Approved Traditional Evidence: " + " | ".join(b_strs))

    lines.append("Limitations: transit_data_available=False; period-specific event outcomes cannot be guaranteed.")
    lines.append(f"User Question: {q_text}")
    return "\n".join(lines)


def build_sft_messages(rec: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build Qwen-compatible chat messages with chronological follow-up turns."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": SFT_SYSTEM_INSTRUCTION}]
    hist = (rec.get("user_context") or {}).get("conversation_history") or []
    for turn in hist:
        role = turn.get("role")
        content = str(turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": build_sft_user_prompt(rec)})
    messages.append({"role": "assistant", "content": str(rec.get("response") or "").strip()})
    return messages
