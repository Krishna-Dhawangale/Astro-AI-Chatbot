"""
Evidence-Based Verdict & Citation Aggregator (backend/reasoning/verdict_aggregator.py)
--------------------------------------------------------------------------------------
Reuses evidence produced by stage8_pipeline.py, conflict.py, existing domain rule
modules, and Dasha/Transit calculations without inventing synthetic rules or
replacing existing reasoning logic.

Distinction enforced:
  - fired_rules: all rules that matched.
  - citations: only the rules that actually support the generated response.
  - rationale: structured explanation of supporting, conflicting, and insufficient evidence.
  - domain: domain classification label.
"""

from typing import Any, Dict, List, Optional

try:
    from backend.reasoning.conflict import classify_rule_evidence
except ImportError:
    from reasoning.conflict import classify_rule_evidence


_STAGE8_DOMAIN_KEY_MAP = {
    "career": "stage_8_15_career_rules",
    "marriage": "stage_8_16_marriage_rules",
    "finance": "stage_8_17_finance_rules",
    "education": "stage_8_18_education_rules",
    "property": "stage_8_19_property_rules",
}


def extract_fired_rules_from_stage8(
    stage8_result: Optional[Dict[str, Any]],
    question_type: str,
) -> List[Dict[str, Any]]:
    """
    Collects matched rule dicts from Stage 8 outputs for the target question_type.
    """
    if not isinstance(stage8_result, dict):
        return []

    collected: List[Dict[str, Any]] = []
    if question_type == "multi_domain":
        for key in _STAGE8_DOMAIN_KEY_MAP.values():
            block = stage8_result.get(key) or {}
            for r in block.get("rules", []) if isinstance(block, dict) else []:
                if isinstance(r, dict) and r.get("matched"):
                    collected.append(r)
        return collected

    stage_key = _STAGE8_DOMAIN_KEY_MAP.get(question_type)
    if stage_key:
        block = stage8_result.get(stage_key) or {}
        for r in block.get("rules", []) if isinstance(block, dict) else []:
            if isinstance(r, dict) and r.get("matched"):
                collected.append(r)
    return collected


def aggregate_evidence_and_verdict(
    *,
    question_type: str,
    domain: Optional[str] = None,
    chart_facts: Dict[str, Any],
    stage8_result: Optional[Dict[str, Any]] = None,
    explicit_fired_rules: Optional[List[Dict[str, Any]]] = None,
    response_supported_rule_ids: Optional[List[str]] = None,
    chart_filter_ok: bool = True,
    missing_reasons: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Normalizes and interprets evidence from Stage 8, conflict.py, and Dasha/Transit
    without inventing rules or counting positive vs negative rules.

    Distinguishes:
      - unavailable: required information is missing, unreliable, or insufficient.
      - mixed: sufficient evidence exists with meaningful supporting and conflicting indicators.
      - favorable: sufficient evidence exists and supportive indicators align without dominant conflict.
      - challenging: sufficient evidence exists and explicit restrictive/conflicting indicators dominate.
    """
    resolved_domain = domain or question_type
    reasons_missing = list(missing_reasons or [])

    # 1. Rule-specific chart filter gate
    if not chart_filter_ok:
        return {
            "domain": resolved_domain,
            "fired_rules": [],
            "citations": [],
            "verdict": "unavailable",
            "rationale": {
                "domain": resolved_domain,
                "question_type": question_type,
                "insufficient_evidence": True,
                "missing_evidence": reasons_missing,
                "supporting_evidence": [],
                "conflicting_evidence": [],
                "verdict_basis": "Required chart information is missing or unreliable for this question.",
            },
        }

    matched_rules = (
        list(explicit_fired_rules)
        if explicit_fired_rules is not None
        else extract_fired_rules_from_stage8(stage8_result, question_type)
    )

    fired_ids: List[str] = []
    supporting_ids: List[str] = []
    conflicting_ids: List[str] = []
    neutral_ids: List[str] = []

    for r in matched_rules:
        rid = r.get("rule_id")
        if not rid:
            continue
        if rid not in fired_ids:
            fired_ids.append(rid)

        # Reuse conflict.py classification plus explicit restrictive/delay evidence flags
        base_cls = classify_rule_evidence(r)
        raw_pol = r.get("polarity") or r.get("classification")
        polarity = str(raw_pol).lower() if raw_pol is not None else ""
        raw_ev = r.get("evidence")
        ev = raw_ev if isinstance(raw_ev, dict) else {}
        is_conflicting = bool(
            base_cls == "conflicting"
            or polarity in ("conflicting", "challenging", "restrictive", "delayed")
            or ev.get("delayed")
            or ev.get("afflicted")
            or ev.get("dusthana")
        )
        if is_conflicting:
            conflicting_ids.append(rid)
        elif polarity == "neutral":
            neutral_ids.append(rid)
        elif polarity == "supportive" or (raw_pol is None and base_cls == "supportive"):
            supporting_ids.append(rid)
        else:
            neutral_ids.append(rid)

    # 2. Insufficient-evidence check (never turn insufficient evidence into 'challenging')
    dasha_timing_facts_ok = (
        question_type == "dasha_timing"
        and not chart_facts.get("dasha_uncertain", False)
        and bool(chart_facts.get("dasha") or chart_facts.get("mahadasha"))
    )
    if not fired_ids and not dasha_timing_facts_ok:
        return {
            "domain": resolved_domain,
            "fired_rules": [],
            "citations": [],
            "verdict": "unavailable",
            "rationale": {
                "domain": resolved_domain,
                "question_type": question_type,
                "insufficient_evidence": True,
                "missing_evidence": reasons_missing or ["no_supporting_stage8_rules_fired"],
                "supporting_evidence": [],
                "conflicting_evidence": [],
                "neutral_evidence": [],
                "verdict_basis": "Insufficient verified rule/chart evidence to produce a reliable verdict.",
            },
        }

    # 3. Citations: ONLY rules that actually support the generated response
    if response_supported_rule_ids is not None:
        citations = [rid for rid in response_supported_rule_ids if rid in fired_ids]
    else:
        citations = list(supporting_ids)

    # 4. Evidence-based verdict (no simple positive/negative counting; neutral rules do not imply favorable)
    if not supporting_ids and not conflicting_ids:
        verdict = "unavailable"
        if dasha_timing_facts_ok and not fired_ids:
            basis = "Dasha facts are reliable, but no directional supportive or conflicting Stage 8 rule fired."
        else:
            basis = "Only neutral structural-availability rules matched without directional supportive or challenging polarity."
    elif conflicting_ids and supporting_ids:
        verdict = "mixed"
        basis = (
            f"Sufficient evidence exists with both supporting ({supporting_ids}) "
            f"and conflicting/delay indicators ({conflicting_ids})."
        )
    elif conflicting_ids and not supporting_ids:
        verdict = "challenging"
        basis = f"Explicit restrictive/conflicting evidence dominates ({conflicting_ids}) without mitigating support."
    else:
        has_timing = any("DASHA" in rid or "TRANSIT" in rid for rid in supporting_ids)
        has_structural = any("LORD" in rid or "KARAKA" in rid or "HOUSE" in rid for rid in supporting_ids)
        if has_structural and (has_timing or question_type != "multi_domain"):
            verdict = "favorable"
            basis = f"Sufficient structural and/or timing evidence aligns favorably ({supporting_ids})."
        elif len(supporting_ids) == 1 and question_type == "multi_domain":
            verdict = "unavailable"
            basis = "Insufficient cross-domain evidence for multi_domain synthesis."
        else:
            verdict = "favorable" if supporting_ids else "unavailable"
            basis = (
                f"Supporting evidence aligns ({supporting_ids})."
                if supporting_ids
                else "Insufficient evidence."
            )

    return {
        "domain": resolved_domain,
        "fired_rules": fired_ids,
        "citations": citations,
        "verdict": verdict,
        "rationale": {
            "domain": resolved_domain,
            "question_type": question_type,
            "insufficient_evidence": verdict == "unavailable",
            "supporting_evidence": supporting_ids,
            "conflicting_evidence": conflicting_ids,
            "neutral_evidence": neutral_ids,
            "verdict_basis": basis,
        },
    }
