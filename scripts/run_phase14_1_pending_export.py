"""Phase 14.1: Read-only compact evidence-complete extraction for the 259 pending review records."""

import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT = Path(__file__).resolve().parent.parent
MASTER_IN = ROOT / "dataset" / "phase13_3" / "cumulative_master_dataset_4000_qualified_v1.jsonl"
MANIFEST_IN = ROOT / "dataset" / "phase13_3" / "final_training_qualification_manifest.jsonl"
PRIO_IN = ROOT / "dataset" / "phase13_3" / "prioritized_human_review_queue.jsonl"
SUMMARY_IN = ROOT / "dataset" / "phase13_3" / "final_training_qualification_summary.json"

OUT_DIR = ROOT / "dataset" / "phase14" / "pending_review_export"
COMPACT_OUT = OUT_DIR / "pending_review_259_compact.jsonl"
SUMMARY_OUT = OUT_DIR / "pending_review_summary.json"
VAL_OUT = OUT_DIR / "pending_review_export_validation.json"
ZIP_OUT = OUT_DIR / "pending_review_export_bundle.zip"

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
    "follow_up": {1, 7, 10, 11},
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(p: Path, rows: List[Dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_mentioned_planets_and_houses(text: str) -> Dict[str, Any]:
    tl = (text or "").lower()
    m_planets = {p for p in PLANETS if re.search(rf"\b{p.lower()}\b", tl)}
    m_houses: Set[int] = set()
    for m in re.finditer(r"\b(?:house\s+(\d{1,2})|(\d{1,2})(?:st|nd|rd|th)\s+house)\b", tl):
        h = int(m.group(1) or m.group(2))
        if 1 <= h <= 12:
            m_houses.add(h)
    for w, h in ORD_WORDS.items():
        if re.search(rf"\b{w}\s+(?:house|lord)\b", tl):
            m_houses.add(h)
    return {"planets": m_planets, "houses": m_houses}


def _classify_primary_concern(rec: Dict[str, Any], man: Dict[str, Any], prio: Dict[str, Any]) -> str:
    bt_known = bool((rec.get("chart_facts") or {}).get("birth_time_known", True))
    src = (rec.get("provenance") or {}).get("response_source") or ""
    dom = (rec.get("question") or {}).get("domain") or ""
    reason = (man.get("reason") or prio.get("unresolved_concern") or "").lower()
    qc = rec.get("quality_control") or {}
    if qc.get("semantic_grounding_status") != "PASS":
        return "Possible validator false positive" if not qc.get("validation_errors") else "Unsupported event prediction"
    if not bt_known:
        return "Unknown-birth-time limitation"
    if dom == "follow_up" or "follow-up" in reason:
        return "Follow-up inconsistency"
    if src == "RULE_BASED_FALLBACK" or "generic" in reason:
        return "Generic or repetitive response"
    if "unavailable" in reason or "neutral" in reason or not (rec.get("reasoning_context") or {}).get("fired_rules"):
        return "Insufficient reasoning evidence"
    return "Question-answer mismatch"


def _build_compact_record(
    rec: Dict[str, Any],
    man: Dict[str, Any],
    prio: Dict[str, Any],
) -> Dict[str, Any]:
    q_obj = rec.get("question") or {}
    uc = rec.get("user_context") or {}
    cf = rec.get("chart_facts") or {}
    tc = rec.get("timing_context") or {}
    rc = rec.get("reasoning_context") or {}
    ap = rec.get("answer_plan") or {}
    qc = rec.get("quality_control") or {}
    prov = rec.get("provenance") or {}

    bt_known = bool(cf.get("birth_time_known", True))
    dom = q_obj.get("domain") or ""
    resp = rec.get("response") or ""
    q_text = q_obj.get("text") or ""

    # Determine all relevant planets & houses (from question + response + domain + rules)
    mentioned = _extract_mentioned_planets_and_houses(q_text + " " + resp)
    rel_houses: Set[int] = set(DOMAIN_HOUSES.get(dom, {1, 7, 10})) | mentioned["houses"]
    rel_planets: Set[str] = set(mentioned["planets"])

    planets_cf = cf.get("planets") or {}
    houses_cf = cf.get("houses") or {}

    # Include house lords for relevant houses and planets occupying relevant houses
    rel_house_details: Dict[str, Any] = {}
    if bt_known and isinstance(houses_cf, dict):
        for h_num in sorted(rel_houses):
            h_obj = houses_cf.get(str(h_num)) or houses_cf.get(h_num)
            if isinstance(h_obj, dict):
                lord = h_obj.get("lord")
                if lord:
                    rel_planets.add(lord)
                occ = h_obj.get("occupants") or []
                for op in occ:
                    rel_planets.add(op)
                rel_house_details[str(h_num)] = {
                    "rashi": h_obj.get("rashi"),
                    "lord": lord,
                    "lord_house": (planets_cf.get(lord) or {}).get("house") if lord in planets_cf else None,
                    "occupants": occ,
                }

    # Include active Mahadasha/Antardasha lords in relevant planets
    md = tc.get("mahadasha") or {}
    ad = tc.get("antardasha") or {}
    if md.get("lord"):
        rel_planets.add(md["lord"])
    if ad.get("lord"):
        rel_planets.add(ad["lord"])

    rel_planet_details: Dict[str, Any] = {}
    if bt_known and isinstance(planets_cf, dict):
        for p_name in sorted(rel_planets):
            p_obj = planets_cf.get(p_name)
            if isinstance(p_obj, dict):
                rel_planet_details[p_name] = {
                    "rashi": p_obj.get("rashi"),
                    "house": p_obj.get("house"),
                    "dignity": p_obj.get("dignity"),
                    "nakshatra": p_obj.get("nakshatra"),
                    "pada": p_obj.get("pada") or p_obj.get("nakshatra_pada"),
                    "retrograde": p_obj.get("retrograde"),
                    "house_lordships": p_obj.get("house_lordships"),
                }

    # Conjunctions among relevant planets
    conjunctions: Dict[str, List[str]] = {}
    if bt_known and isinstance(planets_cf, dict):
        by_h: Dict[int, List[str]] = defaultdict(list)
        for pn, po in planets_cf.items():
            if isinstance(po, dict) and isinstance(po.get("house"), int):
                by_h[po["house"]].append(pn)
        for h_num, plist in sorted(by_h.items()):
            if len(plist) > 1 and (h_num in rel_houses or any(p in rel_planets for p in plist)):
                conjunctions[f"House_{h_num}"] = sorted(plist)

    asc_obj = cf.get("ascendant") or cf.get("lagna") or {}

    # Reasoning evidence
    eval_rules = rc.get("evaluated_rules") or []
    fired_ids = rc.get("fired_rules") or []
    supp_rules = [r.get("rule_id") for r in eval_rules if isinstance(r, dict) and r.get("matched") and str(r.get("polarity") or "").lower() == "supportive"]
    chal_rules = [r.get("rule_id") for r in eval_rules if isinstance(r, dict) and r.get("matched") and str(r.get("polarity") or "").lower() in ("conflicting", "challenging", "restrictive", "delayed")]
    neut_rules = [r.get("rule_id") for r in eval_rules if isinstance(r, dict) and r.get("matched") and r.get("rule_id") not in supp_rules and r.get("rule_id") not in chal_rules]

    bhava_kb = ap.get("bhava_interpretations") or ap.get("approved_interpretations") or []
    concern = _classify_primary_concern(rec, man, prio)

    return {
        "identification_and_context": {
            "example_id": rec["example_id"],
            "chart_id": rec["chart_id"],
            "question_id": rec["question_id"],
            "domain": dom,
            "question_type": q_obj.get("question_type") or rc.get("question_type") or dom,
            "intent": q_obj.get("intent") or ap.get("requested_outcome"),
            "difficulty": q_obj.get("difficulty") or man.get("risk_tier"),
            "language": q_obj.get("language"),
            "birth_time_known": bt_known,
            "user_question": q_text,
            "conversation_history": uc.get("conversation_history") or [],
        },
        "relevant_chart_evidence": {
            "ascendant": asc_obj.get("rashi") if bt_known else None,
            "ascendant_lord": asc_obj.get("rashi_lord") if bt_known else None,
            "relevant_planets": rel_planet_details if bt_known else "unavailable_unknown_birth_time",
            "relevant_houses": rel_house_details if bt_known else "unavailable_unknown_birth_time",
            "relevant_conjunctions": conjunctions if bt_known else "unavailable_unknown_birth_time",
        },
        "timing_evidence": {
            "reference_date": rec.get("reference_date"),
            "current_mahadasha": md if bt_known else None,
            "current_antardasha": ad if bt_known else None,
            "named_period_requested": ap.get("primary_timing_evidence"),
            "previous_or_next_dasha": {
                "previous_antardasha": (ap.get("verified_dasha_facts") or {}).get("previous_antardasha"),
                "next_antardasha": (ap.get("verified_dasha_facts") or {}).get("next_antardasha"),
            } if bt_known else None,
            "transit_available": False,
            "event_timing_availability": ap.get("event_timing_availability") or "unavailable",
            "missing_calculation_info": ap.get("missing_information") or rc.get("missing_information") or [],
        },
        "reasoning_evidence": {
            "evaluated_relevant_rules": [
                {
                    "rule_id": r.get("rule_id"),
                    "matched": r.get("matched"),
                    "polarity": r.get("polarity"),
                    "condition": r.get("condition"),
                    "evidence": r.get("evidence"),
                }
                for r in eval_rules if isinstance(r, dict)
            ],
            "fired_rule_ids": fired_ids,
            "supporting_rules": supp_rules,
            "challenging_rules": chal_rules,
            "neutral_rules": neut_rules,
            "relevant_approved_bhava_knowledge": bhava_kb,
            "natal_verdict": ap.get("natal_verdict") or rc.get("verdict") or "unavailable",
            "dasha_outcome_verdict": ap.get("dasha_outcome_verdict") or "unavailable",
            "event_timing_verdict": ap.get("event_timing_verdict") or "unavailable",
            "known_limitations": ap.get("material_limitations") or [],
        },
        "response_and_qualification": {
            "response": resp,
            "response_source": prov.get("response_source"),
            "qualification_status": man.get("qualification_decision"),
            "qualification_reason": man.get("reason"),
            "risk_tier": man.get("risk_tier"),
            "review_method": man.get("review_method_used"),
            "semantic_validation_status": qc.get("semantic_grounding_status"),
            "alignment_validation_status": qc.get("question_answer_alignment"),
            "validation_checks": qc.get("validation_checks"),
            "validation_errors": qc.get("validation_errors") or [],
            "primary_unresolved_concern": concern,
            "specific_unresolved_concern": prio.get("unresolved_concern") or man.get("reason"),
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pre_sha = _sha256(MASTER_IN)

    master_rows = _load_jsonl(MASTER_IN)
    manifest_rows = _load_jsonl(MANIFEST_IN)
    prio_rows = _load_jsonl(PRIO_IN)
    qual_summary = json.loads(SUMMARY_IN.read_text(encoding="utf-8"))

    by_eid = {r["example_id"]: r for r in master_rows}
    man_by_eid = {m["example_id"]: m for m in manifest_rows}
    prio_by_eid = {p["example_id"]: p for p in prio_rows}

    pending_man = [m for m in manifest_rows if m.get("qualification_decision") == "REQUIRES_HUMAN_REVIEW"]
    eligible_cnt = sum(1 for m in manifest_rows if m.get("qualification_decision") == "ELIGIBLE_CANDIDATE")

    assert len(master_rows) == 4000, f"Expected 4000 master rows, got {len(master_rows)}"
    assert len(pending_man) == 259, f"Expected 259 pending in manifest, got {len(pending_man)}"
    assert len(prio_rows) == 259, f"Expected 259 in prio queue, got {len(prio_rows)}"
    assert all(m["example_id"] in by_eid for m in pending_man), "Missing example_id in master!"

    compact_rows: List[Dict[str, Any]] = []
    for m in pending_man:
        eid = m["example_id"]
        compact_rows.append(_build_compact_record(by_eid[eid], m, prio_by_eid.get(eid, {})))

    # Prioritize higher-risk / fallback / follow-up records into earlier batches
    priority_order = {
        "Unsupported event prediction": 0,
        "Possible factual error": 1,
        "Possible validator false positive": 2,
        "Follow-up inconsistency": 3,
        "Generic or repetitive response": 4,
        "Unknown-birth-time limitation": 5,
        "Insufficient reasoning evidence": 6,
        "Question-answer mismatch": 7,
    }
    compact_rows.sort(
        key=lambda x: (
            priority_order.get(x["response_and_qualification"]["primary_unresolved_concern"], 9),
            x["identification_and_context"]["example_id"],
        )
    )

    _write_jsonl(COMPACT_OUT, compact_rows)

    # Split into 6 non-overlapping batches: 50, 50, 50, 50, 50, 9
    batch_sizes = [50, 50, 50, 50, 50, 9]
    batch_files: List[Path] = []
    offset = 0
    seen_batch_eids: Set[str] = set()
    for idx, sz in enumerate(batch_sizes, start=1):
        sl = compact_rows[offset:offset + sz]
        offset += sz
        bp = OUT_DIR / f"pending_review_batch_{idx:02d}.jsonl"
        _write_jsonl(bp, sl)
        batch_files.append(bp)
        for item in sl:
            seen_batch_eids.add(item["identification_and_context"]["example_id"])

    # Build summary
    summary = {
        "total_pending_records": len(compact_rows),
        "unique_chart_count": len({x["identification_and_context"]["chart_id"] for x in compact_rows}),
        "domain_distribution": dict(Counter(x["identification_and_context"]["domain"] for x in compact_rows)),
        "language_distribution": dict(Counter(x["identification_and_context"]["language"] for x in compact_rows)),
        "question_type_distribution": dict(Counter(x["identification_and_context"]["question_type"] for x in compact_rows)),
        "birth_time_distribution": dict(Counter("known_time" if x["identification_and_context"]["birth_time_known"] else "unknown_time" for x in compact_rows)),
        "response_source_distribution": dict(Counter(x["response_and_qualification"]["response_source"] for x in compact_rows)),
        "risk_tier_distribution": dict(Counter(x["response_and_qualification"]["risk_tier"] for x in compact_rows)),
        "qualification_reason_distribution": dict(Counter(x["response_and_qualification"]["qualification_reason"] for x in compact_rows)),
        "primary_unresolved_concern_distribution": dict(Counter(x["response_and_qualification"]["primary_unresolved_concern"] for x in compact_rows)),
        "missing_evidence_count": sum(1 for x in compact_rows if not x["reasoning_evidence"]["fired_rule_ids"]),
        "followup_record_count": sum(1 for x in compact_rows if x["identification_and_context"]["domain"] == "follow_up"),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Create ZIP bundle
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in [COMPACT_OUT, SUMMARY_OUT] + batch_files:
            zf.write(fn, arcname=fn.name)

    post_sha = _sha256(MASTER_IN)
    exported_eids = [x["identification_and_context"]["example_id"] for x in compact_rows]
    validation = {
        "master_dataset_record_count": len(master_rows),
        "master_dataset_sha256_before": pre_sha,
        "master_dataset_sha256_after": post_sha,
        "master_dataset_sha256_unchanged": (pre_sha == post_sha),
        "eligible_candidate_count": eligible_cnt,
        "pending_record_count": len(pending_man),
        "exported_pending_records": len(compact_rows),
        "missing_example_ids": 0,
        "duplicate_exported_example_ids": len(exported_eids) - len(set(exported_eids)),
        "batch_overlap": len(compact_rows) - len(seen_batch_eids),
        "original_responses_modified": 0,
        "qualification_decisions_modified": 0,
        "human_approvals_assigned": 0,
        "chart_api_calls": 0,
        "dasha_api_calls": 0,
        "gemini_api_calls": 0,
        "zip_bundle": str(ZIP_OUT),
        "zip_size_bytes": ZIP_OUT.stat().st_size,
    }
    VAL_OUT.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "validation": validation}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
