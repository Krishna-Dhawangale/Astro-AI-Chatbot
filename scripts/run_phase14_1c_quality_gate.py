#!/usr/bin/env python3
"""Final Targeted SFT Quality Gate -> dataset/phase14/sft_v3/ (zero-API, deterministic)."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from backend.dataset.sft_evidence_builder import build_sft_messages, build_sft_user_prompt

ROOT = Path(__file__).resolve().parent.parent
MASTER_PATH = ROOT / "dataset" / "phase13_3" / "cumulative_master_dataset_4000_qualified_v1.jsonl"
SFT_V2_DIR = ROOT / "dataset" / "phase14" / "sft_v2"
SFT_V3_DIR = ROOT / "dataset" / "phase14" / "sft_v3"
REVIEW_DIR = ROOT / "dataset" / "phase14" / "rule_based_review"

SIGNS = (
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
)
PLANETS = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu")
TRANSIT_IMPLY_RE = re.compile(
    r"(without (?:verified )?transit data|transit data is required to confirm|cannot be confirmed without (?:verified )?transit)",
    re.I,
)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fix_travel_dasha(rec: Dict[str, Any], cur_resp: str, lang: str) -> Optional[str]:
    q_text = ((rec.get("question") or {}).get("text") or "").lower()
    if "travel" not in q_text and "yatra" not in q_text:
        return None
    wrong_en = (
        " Practically, avoid impulsive commitments or unverified financial risks during this period, "
        "as Dasha dates alone do not prescribe specific things to avoid or guarantee outcomes."
    )
    wrong_hi = (
        " Is period mein bina soche-samjhe bade financial risk ya jaldbaazi ke faislon se bachna aur steady routine "
        "rakhna behtar rahega; astrology kisi khaas cheez ko avoid karne ki pakki guarantee nahi deti."
    )
    travel_en = (
        " Astrology cannot confirm whether travel should be avoided during this period; "
        "base travel decisions on practical safety, budget, health, and scheduling."
    )
    travel_hi = (
        " Sirf Dasha dates ke aadhar par yeh tay nahi kiya ja sakta ki is period mein travel avoid karna chahiye ya nahi; "
        "yatra ka faisla practical safety, budget aur schedule dekh kar lein."
    )
    if wrong_en in cur_resp:
        return cur_resp.replace(wrong_en, travel_en)
    if wrong_hi in cur_resp:
        return cur_resp.replace(wrong_hi, travel_hi)
    return None


def _fix_followup_gate(eid: str, rec: Dict[str, Any]) -> Optional[str]:
    cf = rec.get("chart_facts") or {}
    tc = rec.get("timing_context") or {}
    md = tc.get("mahadasha") or {}
    ad = tc.get("antardasha") or {}
    lagna_r = (cf.get("lagna") or {}).get("rashi") if isinstance(cf.get("lagna"), dict) else None

    if eid == "B1_EX_0408":
        return (
            "Nahi — challenging ya uncertain reading ka matlab yeh bilkul nahi hai ki aage sab kuch kharab hi rahega. "
            "Sirf natal placements se future ka pakka 'haan' ya 'na' nahi nikalta, isliye steady financial planning aur practical steps par focus karein."
        )
    if eid == "B1_EX_0432":
        return (
            "Iska seedha 'haan' ya 'na' mein jawab dena possible nahi hai, kyunki traditional Jyotish ke natal indicators sirf general themes dikhate hain, "
            "kisi event ki pakki guarantee nahi dete. Apne career decision ke liye real-world preparation aur options ko dekhein."
        )
    if eid == "B1_EX_0448":
        return (
            "Pichhla jawab Saturn ke ast (combust) hone ke calculation ke baare mein tha, kisi Dasha period ko achha ya bura batane ke liye nahi. "
            "Waise bhi sirf ek placement ya period ko poori tarah achha ya bura label nahi kiya ja sakta — practical preparation sabse zaroori hai."
        )
    if eid == "B1_EX_0560":
        return (
            "Yeh sun kar low feel hona samajh aata hai, lekin astrology ki boundary ka matlab yeh nahi hai ki kuch galat ya bura hone wala hai. "
            "Aisi cheezon ke liye kisi chart prediction par depend hone ke bajay apni wellbeing aur trusted logon se baat karne par dhyan dein."
        )
    if eid == "B2_EX_0912":
        return (
            "Seedhe shabdon mein: traditional Jyotish mein 12th house Venus ki wajah se match selection mein kuch friction aur extra selectiveness dikhaya gaya hai. "
            "Yeh sirf symbolic interpretation hai — koi pakka nateeja fix nahi hai."
        )
    if eid == "B2_EX_0920":
        return (
            f"I gave that answer because Vedic astrology cannot diagnose medical conditions or physical symptoms from a birth chart — "
            f"even with verified placements in your {lagna_r or 'natal'} chart, health questions require a qualified medical professional."
        )
    if eid == "B2_EX_1008":
        if md.get("lord") and ad.get("lord"):
            return (
                f"Seedhe shabdon mein: abhi aap {md.get('lord')} Mahadasha ({md.get('start_date')} se {md.get('end_date')}) "
                f"aur {ad.get('lord')} Antardasha ({ad.get('start_date')} se {ad.get('end_date')}) mein hain. "
                f"Sirf in Dasha dates se kisi event ka pakka nateeja confirm nahi hota, isliye practical planning ke saath aage badhein."
            )
    if eid == "B2_EX_1072":
        return (
            "Khushi hai ki aapko clarity mili. Health ke maamle mein bas itna dhyan rakhein ki astrology medical diagnosis ya recovery timeline nahi batati — "
            "kisi bhi symptom ke liye doctor ki salah aur regular rest sabse zaroori hai."
        )
    return None


def _check_response_supported_by_prompt(resp: str, prompt: str) -> List[str]:
    issues: List[str] = []
    pl = prompt.lower()
    for s in SIGNS:
        if re.search(rf"\b{s}\b", resp) and s.lower() not in pl:
            issues.append(f"sign_not_in_prompt:{s}")
    for p in PLANETS:
        if re.search(rf"\b{p}\b", resp) and p.lower() not in pl:
            issues.append(f"planet_not_in_prompt:{p}")
    return issues


def main() -> None:
    SFT_V3_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    master_by_eid = {r["example_id"]: r for r in _read_jsonl(MASTER_PATH)}
    v2_inc = _read_jsonl(SFT_V2_DIR / "training_inclusion_manifest.jsonl")
    ba_v2 = {r["example_id"]: r for r in _read_jsonl(REVIEW_DIR / "rule_based_before_after.jsonl")}

    # Start from v2 responses
    cur_resp_by_eid: Dict[str, str] = {}
    for r in v2_inc:
        eid = r["example_id"]
        if not r.get("included_in_sft_experiment"):
            continue
        if eid in ba_v2 and ba_v2[eid].get("after_response") is not None:
            cur_resp_by_eid[eid] = ba_v2[eid]["after_response"]
        else:
            cur_resp_by_eid[eid] = (master_by_eid[eid].get("response") or "").strip()

    side_biz_eids = {
        "PILOT_EX_0036", "B2_EX_0838", "B2_EX_0889", "B2_EX_1176",
        "B2_EX_1395", "B2_EX_1452", "B3_EX_2578", "B4_EX_2993",
    }
    followup_gate_eids = {
        "B1_EX_0408", "B1_EX_0432", "B1_EX_0448", "B1_EX_0560",
        "B2_EX_0912", "B2_EX_0920", "B2_EX_1008", "B2_EX_1072",
    }

    gate_changes: List[Dict[str, Any]] = []
    gate_counts: Counter = Counter()

    for r in v2_inc:
        eid = r["example_id"]
        if eid not in cur_resp_by_eid:
            continue
        mrec = master_by_eid[eid]
        lang = r.get("normalized_language") or "en"
        before = cur_resp_by_eid[eid]
        after = before
        reason = None

        # 1. Fix 24 travel Dasha corrections
        tr_fix = _fix_travel_dasha(mrec, before, lang)
        if tr_fix and tr_fix != before:
            after = tr_fix
            reason = "travel_dasha_intent_fix"

        # 2. Restore 8 side-business startup records to original "before launching" advice
        if eid in side_biz_eids:
            orig_master = (mrec.get("response") or "").strip()
            if orig_master != before:
                after = orig_master
                reason = "side_business_startup_restored"

        # 3. Fix 8 remaining follow-up concerns
        if eid in followup_gate_eids:
            fu_fix = _fix_followup_gate(eid, mrec)
            if fu_fix and fu_fix != before:
                after = fu_fix
                reason = "followup_gate_intent_fix"

        if reason and after != before:
            cur_resp_by_eid[eid] = after
            gate_counts[reason] += 1
            gate_changes.append({
                "example_id": eid,
                "assigned_split": r["assigned_split"],
                "reason": reason,
                "question": (mrec.get("question") or {}).get("text"),
                "before_response": before,
                "after_response": after,
            })

    # Verify newly introduced chart claims against model-visible prompt + check parent history sync + transit wording
    evidence_support_failures: List[Dict[str, Any]] = []
    parent_sync_updates = 0
    transit_imply_flags: List[str] = []

    # Map original master response -> final response per chart_id for parent sync check
    orig_to_new_by_cid: Dict[str, Dict[str, str]] = defaultdict(dict)
    for eid, new_resp in cur_resp_by_eid.items():
        mrec = master_by_eid[eid]
        orig_resp = (mrec.get("response") or "").strip()
        if new_resp != orig_resp:
            orig_to_new_by_cid[mrec["chart_id"]][orig_resp] = new_resp

    sft_v3_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    v3_trace: List[Dict[str, Any]] = []

    for r in v2_inc:
        eid = r["example_id"]
        if not r.get("included_in_sft_experiment"):
            continue
        mrec = json.loads(json.dumps(master_by_eid[eid]))
        mrec["response"] = cur_resp_by_eid[eid]

        # Synchronize dependent conversation_history if parent response was updated
        hist = (mrec.get("user_context") or {}).get("conversation_history") or []
        cid = mrec["chart_id"]
        for turn in hist:
            if turn.get("role") == "assistant":
                tc_txt = (turn.get("content") or "").strip()
                if tc_txt in orig_to_new_by_cid.get(cid, {}):
                    turn["content"] = orig_to_new_by_cid[cid][tc_txt]
                    parent_sync_updates += 1

        prompt = build_sft_user_prompt(mrec)
        if eid in cur_resp_by_eid and (eid in ba_v2 or eid in {c["example_id"] for c in gate_changes}):
            supp_issues = _check_response_supported_by_prompt(mrec["response"], prompt)
            if supp_issues:
                evidence_support_failures.append({"example_id": eid, "issues": supp_issues})

        if TRANSIT_IMPLY_RE.search(mrec["response"]):
            transit_imply_flags.append(eid)

        sp = r["assigned_split"]
        sft_v3_by_split[sp].append({"messages": build_sft_messages(mrec)})
        v3_trace.append({
            "example_id": eid,
            "chart_id": cid,
            "question_id": r["question_id"],
            "split": sp,
            "domain": (mrec.get("question") or {}).get("domain"),
            "language": r["normalized_language"],
            "response_source": r["response_source"],
            "intended_runtime_route": r["intended_runtime_route"],
            "birth_time_known": bool((mrec.get("chart_facts") or {}).get("birth_time_known", True)),
        })

    for sp in ("train", "validation", "test"):
        _write_jsonl(SFT_V3_DIR / f"{sp}_sft.jsonl", sft_v3_by_split[sp])
    _write_jsonl(SFT_V3_DIR / "training_inclusion_manifest.jsonl", v2_inc)
    _write_jsonl(SFT_V3_DIR / "sft_traceability_manifest.jsonl", v3_trace)
    _write_jsonl(REVIEW_DIR / "final_quality_gate_before_after.jsonl", gate_changes)

    frozen_eval = {
        "frozen_validation_file": str(SFT_V3_DIR / "validation_sft.jsonl"),
        "frozen_validation_sha256": _sha256(SFT_V3_DIR / "validation_sft.jsonl"),
        "frozen_validation_count": len(sft_v3_by_split["validation"]),
        "frozen_test_file": str(SFT_V3_DIR / "test_sft.jsonl"),
        "frozen_test_sha256": _sha256(SFT_V3_DIR / "test_sft.jsonl"),
        "frozen_test_count": len(sft_v3_by_split["test"]),
        "note": "Validation and test partitions are frozen before model benchmarking; do not use test results for model selection.",
    }
    (SFT_V3_DIR / "frozen_eval_manifest.json").write_text(
        json.dumps(frozen_eval, indent=2), encoding="utf-8"
    )

    gate_report = {
        "sft_v3_dir": str(SFT_V3_DIR),
        "gate_changes_total": len(gate_changes),
        "gate_changes_by_reason": dict(gate_counts),
        "evidence_support_failures": evidence_support_failures,
        "parent_history_sync_updates": parent_sync_updates,
        "transit_implication_flagged_count": len(transit_imply_flags),
        "transit_implication_sample_ids": transit_imply_flags[:20],
        "sft_v3_counts": {sp: len(sft_v3_by_split[sp]) for sp in sft_v3_by_split},
        "sft_v3_total": sum(len(sft_v3_by_split[sp]) for sp in sft_v3_by_split),
        "frozen_eval_manifest": frozen_eval,
    }
    (REVIEW_DIR / "final_quality_gate_report.json").write_text(
        json.dumps(gate_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(gate_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
