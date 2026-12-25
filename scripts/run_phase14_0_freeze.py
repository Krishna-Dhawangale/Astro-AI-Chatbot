"""Phase 14.0: Final Training Dataset Freeze and Quarantine Resolution (0 API calls)."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

from backend.dataset.teacher_pipeline import validate_teacher_response_detailed

ROOT = Path(__file__).resolve().parent.parent
MASTER_IN = ROOT / "dataset" / "phase13_3" / "cumulative_master_dataset_4000_qualified_v1.jsonl"
ELIGIBLE_IN = ROOT / "dataset" / "phase13_3" / "training_eligible_candidates.jsonl"
PRIO_IN = ROOT / "dataset" / "phase13_3" / "prioritized_human_review_queue.jsonl"
MANIFEST_IN = ROOT / "dataset" / "phase13_3" / "final_training_qualification_manifest.jsonl"
PENDING_COMPACT_IN = ROOT / "dataset" / "phase14" / "pending_review_export" / "pending_review_259_compact.jsonl"

OUT_DIR = ROOT / "dataset" / "phase14" / "freeze"
CANDIDATES_OUT = OUT_DIR / "training_candidates_v1.jsonl"
QUARANTINE_OUT = OUT_DIR / "quarantine_remaining.jsonl"
MANIFEST_OUT = OUT_DIR / "final_training_manifest.jsonl"
SPLIT_PLAN_OUT = OUT_DIR / "phase14_split_plan.json"
FREEZE_REPORT_OUT = OUT_DIR / "final_freeze_report.json"

THIRTEEN_CANDIDATES = [
    "B2_EX_1050", "B2_EX_1389", "B3_EX_1794", "B3_EX_2403", "B4_EX_2803",
    "B4_EX_3217", "B4_EX_3273", "B5_EX_3635", "P50_EX_0231", "P50_EX_0238",
    "B2_EX_0832", "B3_EX_1776", "B3_EX_2064",
]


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


def _verify_candidate(rec: Dict[str, Any]) -> Dict[str, Any]:
    eid = rec["example_id"]
    q_obj = rec.get("question") or {}
    q_text = q_obj.get("text") or ""
    dom = q_obj.get("domain") or ""
    lang = q_obj.get("language") or "en"
    resp = rec.get("response") or ""
    resp_l = resp.lower()
    src = (rec.get("provenance") or {}).get("response_source") or ""
    cf = rec.get("chart_facts") or {}
    tc = rec.get("timing_context") or {}
    ap = rec.get("answer_plan") or {}
    rc = rec.get("reasoning_context") or {}
    hist = (rec.get("user_context") or {}).get("conversation_history") or []
    ref_date = (
        rec.get("reference_date")
        or (rec.get("calculation_context") or {}).get("reference_date")
        or tc.get("reference_datetime")
    )

    is_g, reasons, qcd = validate_teacher_response_detailed(
        response_text=resp,
        chart_facts=cf,
        verdict=rc.get("verdict") or "unavailable",
        citations=rec.get("citations") or [],
        fired_rules=rc.get("fired_rules") or [],
        question_domain=dom,
        transit_data_available=False,
        supported_timing_windows=[],
        question_text=q_text,
        timing_target=ap.get("timing_target"),
        conversation_history=hist,
        primary_domain_verdict=rc.get("verdict"),
    )

    checks: Dict[str, Any] = {
        "reference_date": ref_date,
        "response_source": src,
        "domain": dom,
        "language": lang,
        "semantic_grounding_status": qcd["semantic_grounding_status"],
        "validation_errors": reasons,
    }

    passed = bool(is_g and not reasons and qcd["semantic_grounding_status"] == "PASS" and ref_date)

    if src == "DIRECT":
        next_ad = (ap.get("verified_dasha_facts") or {}).get("next_antardasha") or {}
        md_lord = next_ad.get("mahadasha") or (tc.get("mahadasha") or {}).get("lord")
        ad_lord = next_ad.get("antardasha")
        checks["next_antardasha_facts"] = next_ad
        if ad_lord and ad_lord.lower() not in resp_l:
            passed = False
            checks["direct_check_error"] = f"Expected next antardasha lord {ad_lord} in response."
        if md_lord and md_lord.lower() not in resp_l:
            passed = False
            checks["direct_check_error"] = f"Expected mahadasha lord {md_lord} in response."
    elif dom == "follow_up":
        checks["has_parent_history"] = len(hist) >= 2
        if not hist:
            passed = False
            checks["followup_check_error"] = "Missing parent conversation_history."
        if any(w in q_text.lower() for w in ("hindi", "urdu", "hinglish")) and "hindi" in q_text.lower():
            has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in resp)
            checks["has_devanagari_hindi"] = has_devanagari
            if not has_devanagari:
                passed = False

    return {"example_id": eid, "promoted": passed, "checks": checks}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pre_sha = _sha256(MASTER_IN)

    master_rows = _load_jsonl(MASTER_IN)
    eligible_rows = _load_jsonl(ELIGIBLE_IN)
    prio_rows = _load_jsonl(PRIO_IN)
    manifest_rows = _load_jsonl(MANIFEST_IN)
    pending_compact = {x["identification_and_context"]["example_id"]: x for x in _load_jsonl(PENDING_COMPACT_IN)}

    by_eid = {r["example_id"]: r for r in master_rows}
    prio_by_eid = {p["example_id"]: p for p in prio_rows}
    eligible_eids = {r["example_id"] for r in eligible_rows}

    # Verify the 13 recovery candidates
    recovery_results: List[Dict[str, Any]] = []
    promoted_eids: Set[str] = set()
    for eid in THIRTEEN_CANDIDATES:
        assert eid in by_eid, f"Candidate {eid} missing from master!"
        res = _verify_candidate(by_eid[eid])
        recovery_results.append(res)
        if res["promoted"]:
            promoted_eids.add(eid)

    final_eligible_eids = eligible_eids | promoted_eids
    candidates_v1 = [r for r in master_rows if r["example_id"] in final_eligible_eids]
    quarantine_rows: List[Dict[str, Any]] = []
    for p in prio_rows:
        eid = p["example_id"]
        if eid in promoted_eids:
            continue
        rec = by_eid[eid]
        comp = pending_compact.get(eid, {})
        quarantine_rows.append({
            **rec,
            "quarantine_metadata": {
                "qualification_status": "REQUIRES_HUMAN_REVIEW",
                "risk_tier": p.get("risk_tier"),
                "unresolved_concern": p.get("unresolved_concern"),
                "primary_unresolved_concern": (comp.get("response_and_qualification") or {}).get("primary_unresolved_concern"),
            },
        })

    # Build final_training_manifest.jsonl (4,000 entries)
    final_manifest: List[Dict[str, Any]] = []
    for m in manifest_rows:
        eid = m["example_id"]
        m_copy = dict(m)
        if eid in promoted_eids:
            m_copy["qualification_decision"] = "ELIGIBLE_CANDIDATE"
            m_copy["reason"] = "Promoted in Phase 14.0 after verified DIRECT/follow-up revalidation."
            m_copy["promoted_in_phase14_0"] = True
        m_copy["approved_for_training"] = False
        final_manifest.append(m_copy)

    _write_jsonl(CANDIDATES_OUT, candidates_v1)
    _write_jsonl(QUARANTINE_OUT, quarantine_rows)
    _write_jsonl(MANIFEST_OUT, final_manifest)

    # Metadata & snapshot invariants
    all_ref_dates = Counter(
        r.get("reference_date")
        or (r.get("calculation_context") or {}).get("reference_date")
        or (r.get("timing_context") or {}).get("reference_datetime")
        for r in master_rows
    )
    all_langs = Counter((r.get("question") or {}).get("language") for r in master_rows)
    c_eids = [r["example_id"] for r in candidates_v1]
    q_eids = [r["example_id"] for r in quarantine_rows]

    # Prepare stratified 80/10/10 chart-level split plan (NOT executed)
    charts_by_id: Dict[str, Dict[str, Any]] = {}
    for r in master_rows:
        cid = r["chart_id"]
        if cid not in charts_by_id:
            cf = r.get("chart_facts") or {}
            tc = r.get("timing_context") or {}
            charts_by_id[cid] = {
                "chart_id": cid,
                "birth_time_known": bool(cf.get("birth_time_known", True)),
                "lagna": (cf.get("lagna") or cf.get("ascendant") or {}).get("rashi"),
                "mahadasha": (tc.get("mahadasha") or {}).get("lord"),
            }

    known_cids = sorted(cid for cid, v in charts_by_id.items() if v["birth_time_known"])
    unknown_cids = sorted(cid for cid, v in charts_by_id.items() if not v["birth_time_known"])
    rng = random.Random(1400)
    rng.shuffle(known_cids)
    rng.shuffle(unknown_cids)

    train_cids = set(known_cids[:376] + unknown_cids[:24])
    val_cids = set(known_cids[376:423] + unknown_cids[24:27])
    test_cids = set(known_cids[423:] + unknown_cids[27:])

    train_qids = {r["question_id"] for r in candidates_v1 if r["chart_id"] in train_cids}
    val_qids = {r["question_id"] for r in candidates_v1 if r["chart_id"] in val_cids}
    test_qids = {r["question_id"] for r in candidates_v1 if r["chart_id"] in test_cids}

    split_plan = {
        "executed": False,
        "split_ratios": "80/10/10 chart-level",
        "profiles": {
            "train": {"total": len(train_cids), "known_time": 376, "unknown_time": 24},
            "validation": {"total": len(val_cids), "known_time": 47, "unknown_time": 3},
            "test": {"total": len(test_cids), "known_time": 47, "unknown_time": 3},
        },
        "eligible_record_counts_by_split": {
            "train": sum(1 for r in candidates_v1 if r["chart_id"] in train_cids),
            "validation": sum(1 for r in candidates_v1 if r["chart_id"] in val_cids),
            "test": sum(1 for r in candidates_v1 if r["chart_id"] in test_cids),
        },
        "question_id_overlap": {
            "train_unique_qids": len(train_qids),
            "val_unique_qids": len(val_qids),
            "test_unique_qids": len(test_qids),
            "train_val_overlap": len(train_qids & val_qids),
            "train_test_overlap": len(train_qids & test_qids),
        },
        "unseen_question_eval_plan": "Hold out ~50 unseen question paraphrases/templates in a dedicated evaluation set to measure generalization beyond question_bank_1510.",
    }
    SPLIT_PLAN_OUT.write_text(json.dumps(split_plan, indent=2), encoding="utf-8")

    post_sha = _sha256(MASTER_IN)
    freeze_report = {
        "phase": "14.0_FREEZE_COMPLETE",
        "api_calls": {"chart": 0, "dasha": 0, "gemini": 0},
        "master_dataset_sha256_before": pre_sha,
        "master_dataset_sha256_after": post_sha,
        "master_dataset_unchanged": (pre_sha == post_sha),
        "master_record_count": len(master_rows),
        "reference_date_distribution": dict(all_ref_dates),
        "language_metadata_distribution": dict(all_langs),
        "thirteen_candidates_verification": recovery_results,
        "promoted_count": len(promoted_eids),
        "training_candidates_v1_count": len(candidates_v1),
        "quarantine_remaining_count": len(quarantine_rows),
        "duplicate_candidate_ids": len(c_eids) - len(set(c_eids)),
        "duplicate_quarantine_ids": len(q_eids) - len(set(q_eids)),
        "overlap_candidates_quarantine": len(set(c_eids) & set(q_eids)),
        "approved_for_training_count": 0,
        "split_plan": split_plan,
    }
    FREEZE_REPORT_OUT.write_text(json.dumps(freeze_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(freeze_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
