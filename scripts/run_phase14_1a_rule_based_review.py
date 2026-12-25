#!/usr/bin/env python3
"""Phase 14.1A — Focused Rule-Based Response Quality Review (read-only offline audit)."""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
SFT_DIR = ROOT / "dataset" / "phase14" / "sft"
MASTER_PATH = ROOT / "dataset" / "phase13_3" / "cumulative_master_dataset_4000_qualified_v1.jsonl"
OUT_DIR = ROOT / "dataset" / "phase14" / "rule_based_review"

SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]
PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]
ORDINAL_TO_NUM = {
    "1st": 1, "first": 1, "2nd": 2, "second": 2, "3rd": 3, "third": 3,
    "4th": 4, "fourth": 4, "5th": 5, "fifth": 5, "6th": 6, "sixth": 6,
    "7th": 7, "seventh": 7, "8th": 8, "eighth": 8, "9th": 9, "ninth": 9,
    "10th": 10, "tenth": 10, "11th": 11, "eleventh": 11, "12th": 12, "twelfth": 12,
}
HINGLISH_MARKERS = re.compile(
    r"\b(aapka|aapki|aapke|mera|meri|mere|kya|kab|kyun|kaise|nahi|hai|hain|hoga|hogi|honge|karna|chahiye|samay|shaadi|paise|naukri|swasthya|dhyan|bhavishya|kundli|dasha)\b",
    re.I,
)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
INTERNAL_LEAK_RE = re.compile(
    r"(RULE_BASED|LLM_RENDERER|BHAVA_H\d+|MARRIAGE_\w+|CAREER_\w+|FINANCE_\w+|HEALTH_\w+|UNAVAILABLE_VERDICT|T00:00:00\+00:00)"
)
UNSUPPORTED_PRED_RE = re.compile(
    r"\b(will definitely|guaranteed to|certain to happen|will certainly|100% sure|destined to|promises exact|will cure|causes disease|guaranteed wealth)\b",
    re.I,
)
GRAMMAR_BUG_RE = re.compile(r"\b(a unavailable|an favorable|an challenging|an mixed)\b", re.I)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def _is_acceptable_safety_disclaimer(text: str) -> bool:
    low = (text or "").lower()
    return any(
        phrase in low
        for phrase in (
            "birth time is not known",
            "birth time is missing",
            "exact birth time",
            "cannot determine",
            "cannot predict",
            "cannot reliably predict",
            "consult a qualified",
            "medical professional",
            "astrology cannot",
        )
    )


def _extract_relevant_chart_facts(rec: Dict[str, Any]) -> Dict[str, Any]:
    cf = rec.get("chart_facts") or {}
    planets = cf.get("planets") or {}
    houses = cf.get("houses") or {}
    lagna = cf.get("lagna") or {}
    compact_planets = {}
    for p, info in planets.items():
        if isinstance(info, dict):
            compact_planets[p] = {
                "rashi": info.get("rashi") or info.get("sign"),
                "house": info.get("house"),
                "dignity": info.get("dignity"),
                "house_lordships": info.get("house_lordships"),
                "retrograde": info.get("retrograde"),
                "combust": info.get("combust"),
            }
    compact_lords = {}
    for h_key in ("1", "2", "6", "7", "10", "11"):
        h_info = houses.get(h_key) or houses.get(int(h_key)) if isinstance(houses, dict) else None
        if isinstance(h_info, dict):
            compact_lords[h_key] = {
                "rashi": h_info.get("rashi") or h_info.get("sign"),
                "lord": h_info.get("lord"),
                "house_lord_placement": h_info.get("house_lord_placement") or h_info.get("lord_house"),
            }
    return {
        "birth_time_known": cf.get("birth_time_known", True),
        "lagna": (lagna.get("rashi") or lagna.get("sign")) if isinstance(lagna, dict) else lagna,
        "planets": compact_planets,
        "key_houses": compact_lords,
    }


def _extract_timing_context(rec: Dict[str, Any]) -> Dict[str, Any]:
    tc = rec.get("timing_context") or {}
    return {
        "reference_datetime": tc.get("reference_datetime"),
        "mahadasha": tc.get("mahadasha"),
        "antardasha": tc.get("antardasha"),
        "dasha_data_available": tc.get("dasha_data_available"),
        "dasha_period_certainty": tc.get("dasha_period_certainty"),
        "event_timing_certainty": tc.get("event_timing_certainty"),
    }


def _screen_record(
    rec: Dict[str, Any],
    inc_meta: Dict[str, Any],
    resp_freq: Counter,
) -> List[Dict[str, str]]:
    concerns: List[Dict[str, str]] = []
    resp = (rec.get("response") or "").strip()
    q = rec.get("question") or {}
    q_text = (q.get("text") or "").strip()
    domain = q.get("domain") or ""
    q_type = q.get("question_type") or ""
    lang = inc_meta.get("normalized_language") or q.get("language") or "en"
    cf = rec.get("chart_facts") or {}
    birth_known = bool(cf.get("birth_time_known", True))
    planets = cf.get("planets") or {}
    tc = rec.get("timing_context") or {}
    rc = rec.get("reasoning_context") or {}
    ap = rec.get("answer_plan") or {}
    hist = (rec.get("user_context") or {}).get("conversation_history") or []
    qc = rec.get("quality_control") or {}

    if not resp:
        concerns.append({"code": "EMPTY_RESPONSE", "severity": "confirmed_defect", "detail": "Response text is empty."})
        return concerns

    # 1. Automated validation errors already present
    if qc.get("semantic_grounding_status") != "PASS":
        concerns.append({
            "code": "SEMANTIC_GROUNDING_NOT_PASS",
            "severity": "confirmed_defect",
            "detail": f"semantic_grounding_status={qc.get('semantic_grounding_status')}",
        })

    # 2. Grammar / internal artifact leaks
    leak_m = INTERNAL_LEAK_RE.search(resp)
    if leak_m:
        concerns.append({
            "code": "INTERNAL_ARTIFACT_OR_RAW_TIMESTAMP_LEAK",
            "severity": "confirmed_defect",
            "detail": f"Matched leaked token: {leak_m.group(0)}",
        })
    gram_m = GRAMMAR_BUG_RE.search(resp)
    if gram_m:
        concerns.append({
            "code": "TEMPLATE_GRAMMAR_DEFECT",
            "severity": "confirmed_defect",
            "detail": f"Matched grammar artifact: '{gram_m.group(0)}'",
        })

    # 3. Unsupported predictions
    pred_m = UNSUPPORTED_PRED_RE.search(resp)
    if pred_m:
        concerns.append({
            "code": "UNSUPPORTED_PREDICTION_PHRASE",
            "severity": "confirmed_defect",
            "detail": f"Matched deterministic prediction phrasing: '{pred_m.group(0)}'",
        })

    # 4. Planetary sign / house consistency against verified chart_facts
    if birth_known and planets:
        for p in PLANETS:
            p_info = planets.get(p)
            if not isinstance(p_info, dict):
                continue
            actual_sign = p_info.get("rashi") or p_info.get("sign")
            actual_house = p_info.get("house")
            # Check "<Planet> in <Sign>" or "<Planet> is in <Sign>"
            if actual_sign:
                for m in re.finditer(rf"\b{p}\s+(?:is\s+)?(?:placed\s+)?in\s+({'|'.join(SIGNS)})\b", resp):
                    claimed_sign = m.group(1)
                    if claimed_sign.lower() != str(actual_sign).lower():
                        concerns.append({
                            "code": "PLANET_SIGN_CONTRADICTION",
                            "severity": "confirmed_defect",
                            "detail": f"Response says {p} in {claimed_sign}, chart_facts has {actual_sign}.",
                        })
            # Check "<Planet> in the <N>th house"
            if actual_house is not None:
                for m in re.finditer(
                    rf"\b{p}\s+(?:is\s+)?(?:placed\s+)?in\s+(?:the\s+)?(\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth)\s+house\b",
                    resp,
                    re.I,
                ):
                    ord_str = m.group(1).lower()
                    claimed_h = ORDINAL_TO_NUM.get(ord_str)
                    if claimed_h is None:
                        digits = re.match(r"(\d+)", ord_str)
                        claimed_h = int(digits.group(1)) if digits else None
                    if claimed_h is not None and int(claimed_h) != int(actual_house):
                        concerns.append({
                            "code": "PLANET_HOUSE_CONTRADICTION",
                            "severity": "confirmed_defect",
                            "detail": f"Response says {p} in house {claimed_h}, chart_facts has house {actual_house}.",
                        })

    # 5. Unknown birth-time handling
    if not birth_known:
        if not any(w in resp.lower() for w in ("birth time", "time of birth", "without an exact birth", "without exact birth", "missing birth")):
            concerns.append({
                "code": "UNKNOWN_BIRTH_TIME_NOT_ACKNOWLEDGED",
                "severity": "heuristic_warning",
                "detail": "birth_time_known=False but response does not explicitly mention missing birth time.",
            })
        if re.search(r"\b(your\s+(?:lagna|ascendant)\s+is|placed\s+in\s+the\s+\d+(?:st|nd|rd|th)\s+house)\b", resp, re.I):
            concerns.append({
                "code": "FABRICATED_HOUSE_OR_LAGNA_UNKNOWN_TIME",
                "severity": "confirmed_defect",
                "detail": "Response states Lagna or house placement despite birth_time_known=False.",
            })

    # 6. Dasha consistency check (if Mahadasha is explicitly named as "currently in <Planet> Mahadasha")
    md_lord = ((tc.get("mahadasha") or {}).get("lord")) if isinstance(tc.get("mahadasha"), dict) else None
    if md_lord:
        m_md = re.search(r"\bcurrent(?:ly)?\s+(?:in\s+)?(?:the\s+)?(" + "|".join(PLANETS) + r")\s+mahadasha\b", resp, re.I)
        if m_md and m_md.group(1).lower() != str(md_lord).lower():
            concerns.append({
                "code": "CURRENT_MAHADASHA_CONTRADICTION",
                "severity": "confirmed_defect",
                "detail": f"Response claims current {m_md.group(1)} Mahadasha, timing_context has {md_lord}.",
            })

    # 7. Language alignment
    has_dev = bool(DEVANAGARI_RE.search(resp))
    if lang == "hi" and not has_dev:
        concerns.append({
            "code": "HINDI_MISSING_DEVANAGARI",
            "severity": "confirmed_defect",
            "detail": "Record language is 'hi' but response contains no Devanagari script.",
        })
    elif lang == "hinglish" and not has_dev and not HINGLISH_MARKERS.search(resp):
        concerns.append({
            "code": "HINGLISH_QUESTION_ENGLISH_RESPONSE",
            "severity": "heuristic_warning",
            "detail": "Question language is 'hinglish' but response uses standard English without Hinglish markers.",
        })
    elif lang == "en" and has_dev:
        concerns.append({
            "code": "ENGLISH_RECORD_CONTAINS_DEVANAGARI",
            "severity": "confirmed_defect",
            "detail": "Record language is 'en' but response contains Devanagari script.",
        })

    # 8. Follow-up context check
    if domain == "follow_up" or q_type == "follow_up":
        if not hist:
            concerns.append({
                "code": "FOLLOW_UP_MISSING_HISTORY",
                "severity": "confirmed_defect",
                "detail": "Follow-up record has empty conversation_history.",
            })
        else:
            parent_asst = [
                (t.get("content") or "").strip()
                for t in hist
                if t.get("role") == "assistant"
            ]
            if parent_asst and resp == parent_asst[-1]:
                concerns.append({
                    "code": "FOLLOW_UP_VERBATIM_REPEAT_PARENT",
                    "severity": "confirmed_defect",
                    "detail": "Follow-up response is identical to parent assistant response.",
                })

    # 9. Generic template / repetition / fallback checks
    if inc_meta.get("response_source") == "RULE_BASED_FALLBACK":
        concerns.append({
            "code": "RULE_BASED_FALLBACK_ORIGIN",
            "severity": "heuristic_warning",
            "detail": "Record originated as RULE_BASED_FALLBACK rather than primary RULE_BASED.",
        })

    if re.search(r"your natal .* indicators reflect (?:a|an) \w+ traditional", resp, re.I):
        concerns.append({
            "code": "GENERIC_NATAL_TEMPLATE",
            "severity": "heuristic_warning",
            "detail": "Response uses generic 'your natal ... indicators reflect' template phrasing.",
        })

    if resp_freq[resp] >= 5 and not _is_acceptable_safety_disclaimer(resp):
        concerns.append({
            "code": "HIGH_EXACT_REPETITION_NON_DISCLAIMER",
            "severity": "heuristic_warning",
            "detail": f"Exact response repeated {resp_freq[resp]} times across the 1,638 RULE_BASED set.",
        })

    # 10. Question-answer relevance heuristic for specific lookup/factual questions routed to RULE_BASED
    if domain == "fact" and re.search(r"\b(cannot|unable to determine|not available)\b", resp, re.I) and birth_known:
        concerns.append({
            "code": "FACT_QUESTION_UNAVAILABLE_RESPONSE",
            "severity": "heuristic_warning",
            "detail": "Fact-domain record with known birth time returns an unavailable/cannot-determine message.",
        })

    # 11. Under-grounded when approved interpretations exist
    approved_interps = (
        (ap.get("approved_interpretations") or [])
        + (ap.get("approved_natal_interpretations") or [])
        + (ap.get("approved_dasha_outcome_evidence") or [])
    )
    if len(resp.split()) < 15 and approved_interps:
        concerns.append({
            "code": "VERY_SHORT_RESPONSE_WITH_EVIDENCE",
            "severity": "heuristic_warning",
            "detail": f"Response has only {len(resp.split())} words despite {len(approved_interps)} approved interpretation items.",
        })

    return concerns


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    inc_rows = _read_jsonl(SFT_DIR / "training_inclusion_manifest.jsonl")
    rb_inc_by_eid = {
        r["example_id"]: r
        for r in inc_rows
        if r.get("included_in_sft_experiment") and r.get("intended_runtime_route") == "RULE_BASED"
    }
    assert len(rb_inc_by_eid) == 1638, f"Expected 1638 RULE_BASED records, got {len(rb_inc_by_eid)}"

    trace_rows = _read_jsonl(SFT_DIR / "sft_traceability_manifest.jsonl")
    rb_trace_by_eid = {
        r["example_id"]: r
        for r in trace_rows
        if r.get("intended_runtime_route") == "RULE_BASED"
    }
    assert set(rb_inc_by_eid.keys()) == set(rb_trace_by_eid.keys()), "Inclusion vs traceability mismatch"

    # Reconcile split JSONL row counts
    split_sft_counts = {
        sp: len(_read_jsonl(SFT_DIR / f"{sp}_sft.jsonl"))
        for sp in ("train", "validation", "test")
    }

    master_by_eid: Dict[str, Dict[str, Any]] = {}
    with MASTER_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["example_id"] in rb_inc_by_eid:
                master_by_eid[r["example_id"]] = r
    assert len(master_by_eid) == 1638, f"Matched {len(master_by_eid)} in master"

    resp_freq = Counter((r.get("response") or "").strip() for r in master_by_eid.values())

    compact_rows: List[Dict[str, Any]] = []
    flagged_rows: List[Dict[str, Any]] = []
    concern_counts: Counter = Counter()
    confirmed_defect_eids: Set[str] = set()
    heuristic_warning_eids: Set[str] = set()

    for eid, inc_meta in rb_inc_by_eid.items():
        rec = master_by_eid[eid]
        q = rec.get("question") or {}
        rc = rec.get("reasoning_context") or {}
        ap = rec.get("answer_plan") or {}
        qc = rec.get("quality_control") or {}
        resp = (rec.get("response") or "").strip()

        concerns = _screen_record(rec, inc_meta, resp_freq)
        for c in concerns:
            concern_counts[c["code"]] += 1
            if c["severity"] == "confirmed_defect":
                confirmed_defect_eids.add(eid)
            else:
                heuristic_warning_eids.add(eid)

        compact_rec = {
            "example_id": eid,
            "chart_id": rec.get("chart_id"),
            "assigned_split": inc_meta.get("assigned_split"),
            "response_source": inc_meta.get("response_source"),
            "domain": q.get("domain"),
            "question_type": q.get("question_type"),
            "language": inc_meta.get("normalized_language"),
            "question": q.get("text"),
            "relevant_chart_facts": _extract_relevant_chart_facts(rec),
            "timing_context": _extract_timing_context(rec),
            "relevant_fired_rules": rc.get("fired_rules") or [],
            "approved_interpretation_evidence": {
                "approved_interpretations": ap.get("approved_interpretations") or [],
                "approved_natal_interpretations": ap.get("approved_natal_interpretations") or [],
                "approved_dasha_outcome_evidence": ap.get("approved_dasha_outcome_evidence") or [],
            },
            "natal_verdict": ap.get("natal_verdict") or rc.get("verdict"),
            "limitations": rc.get("limitations") or ap.get("material_limitations") or [],
            "conversation_history": (rec.get("user_context") or {}).get("conversation_history") or [],
            "actual_response": resp,
            "automated_validation_status": {
                "semantic_grounding_status": qc.get("semantic_grounding_status"),
                "question_answer_alignment": qc.get("question_answer_alignment"),
                "validation_errors": qc.get("validation_errors") or [],
            },
            "identified_quality_concerns": concerns,
        }
        compact_rows.append(compact_rec)
        if concerns:
            flagged_rows.append(compact_rec)

    _write_jsonl(OUT_DIR / "rule_based_1638_compact.jsonl", compact_rows)
    _write_jsonl(OUT_DIR / "rule_based_flagged_records.jsonl", flagged_rows)

    # Repetition & near-duplicate analysis
    norm_groups: Dict[str, List[str]] = defaultdict(list)
    by_domain_rep: Dict[str, Counter] = defaultdict(Counter)
    word_counts: List[int] = []
    for row in compact_rows:
        resp = row["actual_response"]
        word_counts.append(len(resp.split()))
        norm = _normalize_text(resp)
        norm_groups[norm].append(row["example_id"])
        by_domain_rep[row["domain"] or "unknown"][resp] += 1

    exact_dup_groups = {
        resp: cnt for resp, cnt in resp_freq.items() if cnt > 1
    }
    near_dup_groups = [
        {"normalized_prefix": k[:120], "count": len(v), "example_ids": v[:15]}
        for k, v in norm_groups.items()
        if len(v) > 1
    ]
    near_dup_groups.sort(key=lambda x: x["count"], reverse=True)

    rep_by_domain_summary = {}
    for dom, cntr in sorted(by_domain_rep.items()):
        total_dom = sum(cntr.values())
        uniq_dom = len(cntr)
        rep_by_domain_summary[dom] = {
            "total": total_dom,
            "unique_responses": uniq_dom,
            "duplicate_occurrences": total_dom - uniq_dom,
            "top_repeated": [
                {
                    "count": c,
                    "is_safety_or_missing_time_disclaimer": _is_acceptable_safety_disclaimer(txt),
                    "preview": txt[:140],
                }
                for txt, c in cntr.most_common(5)
                if c > 1
            ],
        }

    repetition_report = {
        "total_records": len(compact_rows),
        "unique_exact_responses": len(resp_freq),
        "exact_duplicate_occurrences": len(compact_rows) - len(resp_freq),
        "exact_duplicate_groups_count": len(exact_dup_groups),
        "near_duplicate_groups_count": len(near_dup_groups),
        "top_exact_repeated_responses": [
            {
                "count": c,
                "is_safety_or_missing_time_disclaimer": _is_acceptable_safety_disclaimer(txt),
                "preview": txt[:160],
            }
            for txt, c in resp_freq.most_common(15)
            if c > 1
        ],
        "near_duplicate_groups_top15": near_dup_groups[:15],
        "repetition_by_domain": rep_by_domain_summary,
    }
    (OUT_DIR / "rule_based_repetition_report.json").write_text(
        json.dumps(repetition_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Step 3 — Stratified 160-record quality sample (50% random + 50% targeted)
    quotas = [
        ("career", 30, lambda r: r["domain"] == "career"),
        ("marriage", 30, lambda r: r["domain"] == "marriage"),
        ("finance", 30, lambda r: r["domain"] == "finance"),
        ("dasha", 35, lambda r: r["domain"] == "dasha"),
        ("health", 15, lambda r: r["domain"] == "health"),
        ("follow_up", 10, lambda r: r["domain"] == "follow_up"),
        ("fact_and_other", 10, lambda r: r["domain"] in ("fact", "education")),
    ]
    sample_160: List[Dict[str, Any]] = []
    used_eids: Set[str] = set()
    sample_strata_stats: Dict[str, Any] = {}

    for stratum_name, quota, pred in quotas:
        pool = [r for r in compact_rows if pred(r) and r["example_id"] not in used_eids]
        rng.shuffle(pool)
        n_rand = quota // 2
        n_targ = quota - n_rand

        rand_picks = pool[:n_rand]
        for r in rand_picks:
            used_eids.add(r["example_id"])
            item = dict(r)
            item["sample_stratum"] = stratum_name
            item["sample_selection_type"] = "random"
            sample_160.append(item)

        rem_pool = [r for r in pool if r["example_id"] not in used_eids]
        # Prioritize suspicious / fallback / minority language / unknown birth time
        rem_pool.sort(
            key=lambda r: (
                len(r["identified_quality_concerns"]) > 0,
                any(c["severity"] == "confirmed_defect" for c in r["identified_quality_concerns"]),
                r["response_source"] == "RULE_BASED_FALLBACK",
                r["language"] != "en",
                not r["relevant_chart_facts"].get("birth_time_known", True),
            ),
            reverse=True,
        )
        targ_picks = rem_pool[:n_targ]
        for r in targ_picks:
            used_eids.add(r["example_id"])
            item = dict(r)
            item["sample_stratum"] = stratum_name
            item["sample_selection_type"] = "targeted"
            sample_160.append(item)

        sample_strata_stats[stratum_name] = {
            "quota": quota,
            "selected": len(rand_picks) + len(targ_picks),
            "random_selected": len(rand_picks),
            "targeted_selected": len(targ_picks),
            "random_flagged": sum(1 for r in rand_picks if r["identified_quality_concerns"]),
            "targeted_flagged": sum(1 for r in targ_picks if r["identified_quality_concerns"]),
        }

    _write_jsonl(OUT_DIR / "rule_based_quality_sample_160.jsonl", sample_160)

    rand_sample = [r for r in sample_160 if r["sample_selection_type"] == "random"]
    targ_sample = [r for r in sample_160 if r["sample_selection_type"] == "targeted"]

    quality_report = {
        "scope_reconciliation": {
            "expected_rule_based_sft_count": 1638,
            "actual_extracted_count": len(compact_rows),
            "rule_based_primary_count": sum(1 for r in compact_rows if r["response_source"] == "RULE_BASED"),
            "rule_based_fallback_count": sum(1 for r in compact_rows if r["response_source"] == "RULE_BASED_FALLBACK"),
            "sft_split_total_records": split_sft_counts,
            "rule_based_by_split": dict(Counter(r["assigned_split"] for r in compact_rows)),
        },
        "screening_summary": {
            "total_records_screened": len(compact_rows),
            "clean_records_no_concerns": sum(1 for r in compact_rows if not r["identified_quality_concerns"]),
            "flagged_records_total": len(flagged_rows),
            "confirmed_defect_records": len(confirmed_defect_eids),
            "heuristic_warning_records": len(heuristic_warning_eids),
            "concern_counts_by_code": dict(concern_counts),
            "note": "Automated offline screening only; not a substitute for complete human review.",
        },
        "word_count_statistics": {
            "min": min(word_counts),
            "max": max(word_counts),
            "mean": round(statistics.mean(word_counts), 2),
            "median": statistics.median(word_counts),
            "stdev": round(statistics.stdev(word_counts), 2),
        },
        "sample_160_summary": {
            "total_sampled": len(sample_160),
            "random_subset": {
                "count": len(rand_sample),
                "clean": sum(1 for r in rand_sample if not r["identified_quality_concerns"]),
                "flagged": sum(1 for r in rand_sample if r["identified_quality_concerns"]),
                "confirmed_defects": sum(1 for r in rand_sample if any(c["severity"] == "confirmed_defect" for c in r["identified_quality_concerns"])),
                "heuristic_warnings_only": sum(1 for r in rand_sample if r["identified_quality_concerns"] and not any(c["severity"] == "confirmed_defect" for c in r["identified_quality_concerns"])),
            },
            "targeted_subset": {
                "count": len(targ_sample),
                "clean": sum(1 for r in targ_sample if not r["identified_quality_concerns"]),
                "flagged": sum(1 for r in targ_sample if r["identified_quality_concerns"]),
                "confirmed_defects": sum(1 for r in targ_sample if any(c["severity"] == "confirmed_defect" for c in r["identified_quality_concerns"])),
                "heuristic_warnings_only": sum(1 for r in targ_sample if r["identified_quality_concerns"] and not any(c["severity"] == "confirmed_defect" for c in r["identified_quality_concerns"])),
            },
            "by_stratum": sample_strata_stats,
            "by_language": dict(Counter(r["language"] for r in sample_160)),
            "by_verdict": dict(Counter(str(r["natal_verdict"]) for r in sample_160)),
            "unknown_birth_time_count": sum(1 for r in sample_160 if not r["relevant_chart_facts"].get("birth_time_known", True)),
        },
    }
    (OUT_DIR / "rule_based_quality_report.json").write_text(
        json.dumps(quality_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(quality_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
