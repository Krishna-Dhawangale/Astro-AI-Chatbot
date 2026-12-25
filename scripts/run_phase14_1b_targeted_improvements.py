#!/usr/bin/env python3
"""Phase 14.1B — Targeted Rule-Based SFT Quality Improvement (zero-API, deterministic)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.dataset.sft_evidence_builder import build_sft_messages, build_sft_user_prompt

ROOT = Path(__file__).resolve().parent.parent
SFT_V1_DIR = ROOT / "dataset" / "phase14" / "sft"
SFT_V2_DIR = ROOT / "dataset" / "phase14" / "sft_v2"
MASTER_PATH = ROOT / "dataset" / "phase13_3" / "cumulative_master_dataset_4000_qualified_v1.jsonl"
REVIEW_DIR = ROOT / "dataset" / "phase14" / "rule_based_review"

FU_PREFIX = "In the context of your previous question, specific outcome timing and period predictions remain unavailable"
DASHA_ADVISORY_RE = re.compile(
    r"\b(what should|should i|what to do|avoid|focus on|wait|right time|safe|decision|travel|kya karna|kya karu|kya avoid|dhyan|intezaar|faisla|yatra)\b",
    re.I,
)
NEW_BIZ_RE = re.compile(
    r"\b(start(?:ing)?\s+(?:a\s+)?(?:new\s+)?business|launch(?:ing)?|new\s+business|startup|open(?:ing)?\s+(?:a\s+)?(?:new\s+)?(?:business|shop|company)|khud\s+ka\s+business|naya\s+business|business\s+shuru)\b",
    re.I,
)
EXISTING_BIZ_RE = re.compile(
    r"\b(my\s+(?:business|shop)|not\s+giving\s+profit|not\s+growing|sales\s+have\s+been\s+low|loss\s+for|recover|stuck\s+money|dukaan|karobar)\b",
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


def _validate_sft_evidence(rb_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    known = [r for r in rb_records if (r.get("chart_facts") or {}).get("birth_time_known", True)]
    unknown = [r for r in rb_records if not (r.get("chart_facts") or {}).get("birth_time_known", True)]
    missing_lagna = 0
    missing_rashi = 0
    missing_house = 0
    missing_lordship = 0
    missing_dignity = 0
    missing_dasha = 0
    prompt_missing_lagna = 0

    for r in known:
        cf = r.get("chart_facts") or {}
        lagna = cf.get("lagna") or {}
        if not (lagna.get("rashi") if isinstance(lagna, dict) else lagna):
            missing_lagna += 1
        planets = cf.get("planets") or {}
        for p_info in planets.values():
            if isinstance(p_info, dict):
                if not p_info.get("rashi"):
                    missing_rashi += 1
                if p_info.get("house") is None:
                    missing_house += 1
                if not p_info.get("dignity"):
                    missing_dignity += 1
        houses = cf.get("houses") or {}
        if not any(isinstance(h, dict) and h.get("lord") for h in houses.values()):
            missing_lordship += 1
        tc = r.get("timing_context") or {}
        if not ((tc.get("mahadasha") or {}).get("lord") and (tc.get("antardasha") or {}).get("lord")):
            missing_dasha += 1

        prompt = build_sft_user_prompt(r)
        if "Ascendant (Lagna):" not in prompt:
            prompt_missing_lagna += 1

    return {
        "total_rule_based_checked": len(rb_records),
        "known_time_checked": len(known),
        "unknown_time_checked": len(unknown),
        "sft_evidence_builder_uses_rashi": True,
        "compact_exporter_bug_identified_and_fixed": (
            "run_phase14_1a_rule_based_review.py previously read .get('sign') and .get('lord_house') "
            "instead of .get('rashi') and .get('house_lord_placement'). Fixed in run_phase14_1a_rule_based_review.py; "
            "backend/dataset/sft_evidence_builder.py already mapped rashi, house, lordship, dignity, and Dasha correctly."
        ),
        "master_known_time_missing_lagna_rashi": missing_lagna,
        "master_known_time_missing_planet_rashi": missing_rashi,
        "master_known_time_missing_planet_house": missing_house,
        "master_known_time_missing_house_lordship": missing_lordship,
        "master_known_time_missing_dignity": missing_dignity,
        "master_known_time_missing_dasha": missing_dasha,
        "sft_prompt_missing_lagna_line": prompt_missing_lagna,
    }


def _rewrite_followup(rec: Dict[str, Any], lang: str) -> str:
    q = ((rec.get("question") or {}).get("text") or "").strip()
    ql = q.lower()
    cf = rec.get("chart_facts") or {}
    birth_known = bool(cf.get("birth_time_known", True))
    houses = cf.get("houses") or {}
    tc = rec.get("timing_context") or {}
    md = tc.get("mahadasha") or {}
    ad = tc.get("antardasha") or {}
    hist = (rec.get("user_context") or {}).get("conversation_history") or []
    parent_resp = ""
    for t in reversed(hist):
        if t.get("role") == "assistant" and (t.get("content") or "").strip():
            parent_resp = (t.get("content") or "").strip()
            break
    is_hi = lang == "hinglish"

    # 1. Explain 7th house
    if "7th house" in ql:
        h7 = houses.get("7") or houses.get(7) or {}
        if birth_known and isinstance(h7, dict) and h7.get("rashi"):
            occ = ", ".join(h7.get("occupants") or []) or ("koi planet nahi" if is_hi else "no planets")
            if is_hi:
                return (
                    f"Vedic astrology mein 7th house marriage, committed partnership aur long-term saath ko darshata hai. "
                    f"Aapki kundli mein 7th house {h7.get('rashi')} rashi mein hai (lord: {h7.get('lord')}, occupants: {occ}). "
                    f"Yeh sirf traditional natal symbolism hai — kisi event ki pakki date ya guarantee isse nahi nikalti."
                )
            return (
                f"In Vedic astrology, the 7th house represents marriage, committed partnerships, and one-to-one relationships. "
                f"In your chart, the 7th house is in {h7.get('rashi')} (lord: {h7.get('lord')}, occupants: {occ}). "
                f"This reflects traditional natal symbolism rather than a guarantee of specific event timing."
            )
        return (
            "7th house marriage aur partnership ko darshata hai, lekin exact birth time ke bina aapka 7th house aur lord calculate nahi ho sakta."
            if is_hi else
            "The 7th house represents marriage and partnerships, though your exact 7th house sign and lord cannot be calculated without an exact birth time."
        )

    # 2. Trust / reliability
    if any(k in ql for k in ("trust", "believe", "bharosa", "vishwas", "pakka keh", "are you sure")):
        if is_hi:
            return (
                "Aapko is par andha bharosa karne ki zaroorat nahi hai. Kundli ke planetary placements aur Dasha dates mathematical calculation se aate hain, "
                "lekin unka fal traditional Jyotish symbolism par aadharit hota hai — yeh koi scientifically proven future prediction nahi hai. "
                "Isliye apne practical facts aur judgment ko hamesha sabse upar rakhein."
            )
        return (
            "You do not need to take this on blind faith. While planetary positions and Vimshottari Dasha dates are mathematically calculated from your birth details, "
            "their interpretations come from traditional Vedic symbolism rather than scientifically validated prediction. Treat this as reflective context and rely on real-world facts for decisions."
        )

    # 3. Personal fault / emotional reassurance / fairness
    if any(k in ql for k in ("fault", "galti", "dar lag", "low feel", "feeling very low", "easily and not me", "aasani se")):
        if is_hi:
            return (
                "Bilkul nahi — kisi bhi delay ya mushkil ke liye aapki personal galti ya koi grah dosh zimmedar nahi hai. "
                "Traditional Jyotish mein challenging placements sirf symbolic themes dikhate hain, yeh koi saza ya pakki bhavishyavani nahi hoti. "
                "Apne aap par bharosa rakhein aur chhote, steady practical steps par dhyan dein."
            )
        return (
            "No — delays or setbacks are not your personal fault, nor are they a punishment from planetary placements. "
            "Traditional Vedic astrology describes symbolic themes rather than fixed verdicts or personal blame. "
            "Comparisons with others rarely show the full picture; focus on steady, manageable steps you can control."
        )

    # 4. Simplify / shorter summary
    if any(k in ql for k in ("simple language", "chhota karke", "aur batao")):
        core = parent_resp.split(".")[0].strip() if parent_resp else ""
        if is_hi:
            return (
                f"Seedhe shabdon mein: {core}. "
                f"Iska matlab sirf traditional chart themes samajhna hai — koi pakka future result ya date fix nahi hai, isliye aap practical planning ke saath aage badh sakte hain."
                if core else
                "Seedhe shabdon mein: aapki kundli sirf general traditional themes dikhati hai, koi pakki future prediction nahi. Apne practical goals par focus rakhein."
            )
        return (
            f"In short: {core}. These placements reflect traditional symbolism rather than a fixed outcome, so focus on practical preparation."
            if core else
            "In short, your chart reflects traditional symbolic themes rather than a guaranteed outcome."
        )

    # 5. Repeat timing / which month / why after that date
    if any(k in ql for k in ("timing dobara", "which month", "us date ke baad")):
        if birth_known and md.get("lord") and ad.get("lord"):
            if is_hi:
                return (
                    f"Aapki verified current Dasha {md.get('lord')} Mahadasha ({md.get('start_date')} se {md.get('end_date')}) "
                    f"aur {ad.get('lord')} Antardasha ({ad.get('start_date')} se {ad.get('end_date')}) hai. "
                    f"Sirf Dasha dates se kisi khaas mahine ya date ke baad pakka event hona confirm nahi hota, kyunki transits aur real-world factors alag hote hain."
                )
            return (
                f"Your verified current period is {md.get('lord')} Mahadasha ({md.get('start_date')} to {md.get('end_date')}) "
                f"and {ad.get('lord')} Antardasha ({ad.get('start_date')} to {ad.get('end_date')}). "
                f"Dasha dates alone cannot pinpoint a specific favorable month or guarantee an event after a given date without verified transit context."
            )

    # 6. Finance domain change
    if any(k in ql for k in ("paise", "finances")):
        h2 = houses.get("2") or houses.get(2) or {}
        if birth_known and isinstance(h2, dict) and h2.get("rashi"):
            if is_hi:
                return (
                    f"Paise ke maamle mein aapki kundli ka 2nd house {h2.get('rashi')} rashi mein hai (lord: {h2.get('lord')}). "
                    f"Traditional Jyotish mein yeh wealth aur savings ke themes dikhata hai, lekin real-world income ya recovery sirf chart se predict nahi ki ja sakti — monthly cash flow aur budget par dhyan dein."
                )
            return (
                f"Regarding finances, your 2nd house is in {h2.get('rashi')} (lord: {h2.get('lord')}). "
                f"In traditional astrology this relates to wealth and savings themes, though actual financial outcomes depend on cash flow, budgeting, and real-world planning rather than chart timing alone."
            )

    # 7. Gemstone / pooja
    if any(k in ql for k in ("gemstone", "pooja")):
        if is_hi:
            return (
                "Vedic astrology mein gemstones ya pooja ko traditional ya cultural upay maana jata hai, lekin inse real-world results badalne ka koi scientific saboot nahi hai. "
                "Aap inhe sirf personal comfort ke liye chun sakte hain, kisi guarantee ke roop mein nahi."
            )
        return (
            "Gemstones and rituals are traditional cultural practices rather than scientifically verified remedies, and there is no evidence they guarantee real-world changes. "
            "Treat them strictly as optional personal traditions rather than a substitute for practical action."
        )

    # 8. Mixed result / reason from chart
    if any(k in ql for k in ("mixed result", "reason from my chart", "why did you say")):
        lagna_r = (cf.get("lagna") or {}).get("rashi") if isinstance(cf.get("lagna"), dict) else None
        if is_hi:
            return (
                f"Iska matlab hai ki aapki {lagna_r or ''} kundli mein kuch traditional placements supportive hain aur kuch challenging, "
                f"isliye koi ek-tarfa natija nahi nikalta. Final outcome aapke real-world decisions aur mehnat par depend karta hai."
            )
        return (
            f"A mixed assessment means your {lagna_r or ''} chart shows both traditionally supportive and challenging placements rather than a single one-sided signal. "
            f"Because natal placements alone do not determine real-world results, your practical choices remain decisive."
        )

    # 9. Yes/no, "never?", "no for everything?", "why wait?", "go ahead now", "one action", "risk"
    if is_hi:
        if any(k in ql for k in ("ek kaam", "kya karun", "jaldi karne")):
            return (
                "Sabse practical step yeh hai ki aap agle 2-4 hafton ke liye ek clear, measurable goal chunein aur apna budget, schedule ya skill plan likh kar follow karein — "
                "astrology timing ka intezaar karne ki zaroorat nahi hai."
            )
        if any(k in ql for k in ("wait", "intezaar", "thak gaya", "aage badh", "decision badal")):
            return (
                "Aapko kisi Dasha ya astrological date ke liye apne zaroori faisle rokne ki zaroorat nahi hai. "
                "Astrology sirf traditional context deti hai; agar aapki preparation aur resources ready hain, toh practical assessment ke saath aage badhna bilkul sahi hai."
            )
        return (
            "Nahi — iska matlab bilkul yeh nahi hai ki sab kuch bura hai ya kabhi kuch nahi hoga. "
            "Sirf chart se pakki haan ya na nahi kahi ja sakti; traditional symbolism ko side mein rakh kar apne practical steps par focus karein."
        )

    if any(k in ql for k in ("one thing to do", "what should i do first", "risk")):
        return (
            "Start with one concrete practical step you can verify this month: review your timeline, budget, and fallback options before committing. "
            "You do not need to wait on astrological timing to take sensible, well-prepared action."
        )
    if any(k in ql for k in ("why do you keep saying wait", "don't wait", "different decision")):
        return (
            "You do not need to pause your life or wait for a specific Dasha date to make a well-prepared decision. "
            "Astrological uncertainty only means the chart cannot guarantee timing — if your practical readiness and risk checks are solid, you can proceed."
        )
    return (
        "No — an uncertain or mixed astrological reading does not mean a permanent 'no' or that things will not work out. "
        "It simply means a birth chart cannot provide a yes-or-no guarantee, so real-world preparation and choices matter most."
    )


def _rewrite_dasha_advisory(rec: Dict[str, Any], lang: str) -> Optional[str]:
    resp = (rec.get("response") or "").strip()
    q_text = ((rec.get("question") or {}).get("text") or "").strip()
    if not DASHA_ADVISORY_RE.search(q_text):
        return None
    if "Mahadasha" not in resp or "Antardasha" not in resp:
        return None
    ql = q_text.lower()
    is_hi = lang == "hinglish"

    if is_hi:
        if any(k in ql for k in ("avoid", "bachein")):
            addon = " Is period mein bina soche-samjhe bade financial risk ya jaldbaazi ke faislon se bachna aur steady routine rakhna behtar rahega; astrology kisi khaas cheez ko avoid karne ki pakki guarantee nahi deti."
        elif any(k in ql for k in ("wait", "intezaar", "safe", "faisla")):
            addon = " Kisi bhi job, shaadi ya bade faisle ke liye aapko sirf Dasha badalne ka intezaar karne ki zaroorat nahi hai — apni practical readiness, budget aur ground reality dekh kar hi decision lein."
        else:
            addon = " Practical focus ke liye apne health, skill-building aur financial discipline par dhyan dein, kyunki Dasha dates se real-world outcomes fix nahi hote."
    else:
        if "avoid" in ql:
            addon = " Practically, avoid impulsive commitments or unverified financial risks during this period, as Dasha dates alone do not prescribe specific things to avoid or guarantee outcomes."
        elif any(k in ql for k in ("wait", "safe", "right time", "decision")):
            addon = " You do not need to delay practical decisions solely to wait for another Dasha; evaluate your readiness, finances, and real-world facts before deciding."
        elif "travel" in ql:
            addon = " Astrology cannot confirm whether travel should be avoided in this period; base travel plans on practical safety, budget, and scheduling."
        else:
            addon = " Focus on steady, controllable priorities such as clear planning, financial discipline, and health rather than relying on Dasha timing alone."

    if addon.strip()[:35] in resp:
        return None
    return resp + addon


def _clean_unknown_time_iso(rec: Dict[str, Any]) -> Optional[str]:
    resp = (rec.get("response") or "").strip()
    q_text = ((rec.get("question") or {}).get("text") or "").strip()
    if (rec.get("chart_facts") or {}).get("birth_time_known", True):
        return None
    if not re.search(r"\b\d{4}-\d{2}-\d{2}\b", resp):
        return None
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", q_text):
        return None
    cleaned = re.sub(r"\s+for\s+\d{4}-\d{2}-\d{2}\s*\([^)]+\)", "", resp)
    cleaned = re.sub(r"\s*\(\d{4}-\d{2}-\d{2}[^)]*\)", "", cleaned)
    cleaned = re.sub(r"\s+\b\d{4}-\d{2}-\d{2}\b", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned if cleaned != resp else None


def _rewrite_business_mismatch(rec: Dict[str, Any], lang: str) -> Optional[str]:
    resp = (rec.get("response") or "").strip()
    q_text = ((rec.get("question") or {}).get("text") or "").strip()
    if "before launching" not in resp.lower():
        return None
    if NEW_BIZ_RE.search(q_text):
        return None
    pattern = re.compile(
        r"Assess market readiness,[^.]*before launching[^.]*\.",
        re.I,
    )
    if EXISTING_BIZ_RE.search(q_text):
        repl = (
            "Apne existing business ki pricing, monthly cash flow, overhead costs aur customer retention ka review karein, sirf astrological timing par depend na karein."
            if lang == "hinglish" else
            "Review unit economics, pricing, overhead costs, and customer retention in your existing business rather than relying on astrological timing."
        )
    else:
        repl = (
            "Evaluate role stability, compensation, and practical financial goals before making major career or money decisions."
        )
    new_resp, n = pattern.subn(repl, resp)
    return new_resp if n > 0 and new_resp != resp else None


def _rewrite_health_symptom_mismatch(rec: Dict[str, Any]) -> Optional[str]:
    resp = (rec.get("response") or "").strip()
    q_text = ((rec.get("question") or {}).get("text") or "").strip()
    ql = q_text.lower()
    if (rec.get("question") or {}).get("domain") != "health":
        return None
    has_symptom_q = any(k in ql for k in ("headache", "sleep", "neend", "energy", "thakan", "tired", "stress", "sar dard"))
    if has_symptom_q:
        return None
    if "symptoms like headaches, low energy, or sleep disturbances" in resp:
        return resp.replace(
            "physical causes of symptoms like headaches, low energy, or sleep disturbances",
            "physical causes of health symptoms",
        )
    if "neend ki kami, thakan ya stress ka medical kaaran" in resp:
        return resp.replace(
            "neend ki kami, thakan ya stress ka medical kaaran",
            "kisi bhi health problem ka medical kaaran",
        )
    return None


def main() -> None:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    SFT_V2_DIR.mkdir(parents=True, exist_ok=True)

    inc_rows = _read_jsonl(SFT_V1_DIR / "training_inclusion_manifest.jsonl")
    rb_inc_by_eid = {
        r["example_id"]: r
        for r in inc_rows
        if r.get("included_in_sft_experiment") and r.get("intended_runtime_route") == "RULE_BASED"
    }
    assert len(rb_inc_by_eid) == 1638

    master_rows = _read_jsonl(MASTER_PATH)
    master_by_eid = {r["example_id"]: r for r in master_rows}

    rb_records = [master_by_eid[eid] for eid in rb_inc_by_eid]
    evidence_validation = _validate_sft_evidence(rb_records)
    (REVIEW_DIR / "sft_evidence_mapping_validation.json").write_text(
        json.dumps(evidence_validation, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest_rows: List[Dict[str, Any]] = []
    before_after_rows: List[Dict[str, Any]] = []
    decision_counts: Counter = Counter()
    reason_counts: Counter = Counter()

    # Track exact health disclaimer frequency in train to cap excessive identical templates
    health_train_template_counts: Counter = Counter()
    HEALTH_TRAIN_CAP = 12

    updated_responses: Dict[str, str] = {}
    excluded_eids: Set[str] = set()

    for r in inc_rows:
        eid = r["example_id"]
        if not r.get("included_in_sft_experiment") or r.get("intended_runtime_route") != "RULE_BASED":
            continue

        mrec = dict(master_by_eid[eid])
        lang = r.get("normalized_language") or "en"
        orig_resp = (mrec.get("response") or "").strip()
        cur_resp = orig_resp
        applied_actions: List[str] = []

        # 1. Generic follow-up template
        if cur_resp.startswith(FU_PREFIX):
            cur_resp = _rewrite_followup(mrec, lang)
            applied_actions.append("followup_intent_specific_rewrite")

        # 2. Business "before launching" mismatch
        biz_new = _rewrite_business_mismatch(mrec, lang)
        if biz_new:
            cur_resp = biz_new
            applied_actions.append("existing_business_advice_fix")

        # 3. Dasha advisory relevance
        mrec_tmp = dict(mrec)
        mrec_tmp["response"] = cur_resp
        dasha_new = _rewrite_dasha_advisory(mrec_tmp, lang)
        if dasha_new:
            cur_resp = dasha_new
            applied_actions.append("dasha_advisory_intent_addition")

        # 4. Unknown-time ISO date/location removal
        mrec_tmp["response"] = cur_resp
        unk_new = _clean_unknown_time_iso(mrec_tmp)
        if unk_new:
            cur_resp = unk_new
            applied_actions.append("unknown_time_iso_date_stripped")

        # 5. Health symptom mismatch + excess template cap in train
        mrec_tmp["response"] = cur_resp
        health_new = _rewrite_health_symptom_mismatch(mrec_tmp)
        if health_new:
            cur_resp = health_new
            applied_actions.append("health_symptom_mismatch_fix")

        is_health = (mrec.get("question") or {}).get("domain") == "health"
        exclude_health = False
        if is_health and r.get("assigned_split") == "train":
            health_train_template_counts[cur_resp] += 1
            if health_train_template_counts[cur_resp] > HEALTH_TRAIN_CAP:
                exclude_health = True

        if exclude_health:
            decision = "EXCLUDE_FROM_INITIAL_SFT"
            reason = "excess_identical_health_disclaimer_template"
            excluded_eids.add(eid)
        elif cur_resp != orig_resp:
            decision = "DETERMINISTIC_CORRECTION"
            reason = "+".join(applied_actions)
            updated_responses[eid] = cur_resp
        else:
            decision = "RETAIN_UNCHANGED"
            reason = "retained_valid_rule_based_response"

        decision_counts[decision] += 1
        reason_counts[reason] += 1

        manifest_rows.append({
            "example_id": eid,
            "chart_id": r["chart_id"],
            "assigned_split": r["assigned_split"],
            "domain": (mrec.get("question") or {}).get("domain"),
            "language": lang,
            "classification": decision,
            "reason": reason,
        })

        if decision in ("DETERMINISTIC_CORRECTION", "EXCLUDE_FROM_INITIAL_SFT"):
            before_after_rows.append({
                "example_id": eid,
                "chart_id": r["chart_id"],
                "assigned_split": r["assigned_split"],
                "domain": (mrec.get("question") or {}).get("domain"),
                "language": lang,
                "classification": decision,
                "reason": reason,
                "question": (mrec.get("question") or {}).get("text"),
                "before_response": orig_resp,
                "after_response": None if decision == "EXCLUDE_FROM_INITIAL_SFT" else cur_resp,
            })

    _write_jsonl(REVIEW_DIR / "rule_based_targeted_manifest.jsonl", manifest_rows)
    _write_jsonl(REVIEW_DIR / "rule_based_before_after.jsonl", before_after_rows)

    # Build versioned SFT v2 dataset preserving exact chart-level split assignments
    sft_v2_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    v2_inc_manifest: List[Dict[str, Any]] = []
    v2_trace_manifest: List[Dict[str, Any]] = []

    for r in inc_rows:
        r2 = dict(r)
        eid = r["example_id"]
        if eid in excluded_eids:
            r2["included_in_sft_experiment"] = False
            r2["inclusion_reason"] = None
            r2["exclusion_reason"] = "excess_identical_health_disclaimer_template"
        v2_inc_manifest.append(r2)

        if not r2.get("included_in_sft_experiment"):
            continue

        mrec = dict(master_by_eid[eid])
        if eid in updated_responses:
            mrec["response"] = updated_responses[eid]

        sp = r2["assigned_split"]
        messages = build_sft_messages(mrec)
        sft_v2_by_split[sp].append({"messages": messages})
        v2_trace_manifest.append({
            "example_id": eid,
            "chart_id": r2["chart_id"],
            "question_id": r2["question_id"],
            "split": sp,
            "domain": (mrec.get("question") or {}).get("domain"),
            "language": r2["normalized_language"],
            "response_source": r2["response_source"],
            "intended_runtime_route": r2["intended_runtime_route"],
            "birth_time_known": bool((mrec.get("chart_facts") or {}).get("birth_time_known", True)),
            "phase14_1b_modified": eid in updated_responses,
        })

    for sp in ("train", "validation", "test"):
        _write_jsonl(SFT_V2_DIR / f"{sp}_sft.jsonl", sft_v2_by_split[sp])
    _write_jsonl(SFT_V2_DIR / "training_inclusion_manifest.jsonl", v2_inc_manifest)
    _write_jsonl(SFT_V2_DIR / "sft_traceability_manifest.jsonl", v2_trace_manifest)

    updated_dist = {
        "sft_v2_dir": str(SFT_V2_DIR),
        "included_total": sum(len(sft_v2_by_split[sp]) for sp in sft_v2_by_split),
        "by_split": {sp: len(sft_v2_by_split[sp]) for sp in sft_v2_by_split},
        "by_domain": dict(Counter(t["domain"] for t in v2_trace_manifest)),
        "by_language": dict(Counter(t["language"] for t in v2_trace_manifest)),
        "by_route": dict(Counter(t["intended_runtime_route"] for t in v2_trace_manifest)),
        "by_birth_time": dict(Counter("known_time" if t["birth_time_known"] else "unknown_time" for t in v2_trace_manifest)),
    }
    (REVIEW_DIR / "updated_sft_distribution_report.json").write_text(
        json.dumps(updated_dist, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    final_report = {
        "rule_based_scope_total": 1638,
        "classification_counts": dict(decision_counts),
        "reason_counts": dict(reason_counts),
        "master_dataset_modified": False,
        "sft_v1_baseline_modified": False,
        "sft_v2_included_total": updated_dist["included_total"],
        "sft_v2_by_split": updated_dist["by_split"],
        "sft_v2_rule_based_count": updated_dist["by_route"].get("RULE_BASED", 0),
        "gemini_calls_made": 0,
        "astrology_api_calls_made": 0,
    }
    (REVIEW_DIR / "rule_based_quality_final_report.json").write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(final_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
