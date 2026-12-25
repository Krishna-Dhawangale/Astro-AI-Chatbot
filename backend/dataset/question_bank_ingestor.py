"""
Question Bank Ingestor & Validator (backend/dataset/question_bank_ingestor.py)
------------------------------------------------------------------------------
Ingests the user-supplied Q0001-Q1500 CSV without modifying or replacing questions,
classifies/validates each row using the existing router/classifier, parses
chart_filter metadata, and flags duplicates or unsupported rows.
"""

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from backend.reasoning.question_bank import classify_eight_question_type
    from backend.router.pipeline import route_question
except ImportError:
    from reasoning.question_bank import classify_eight_question_type
    from router.pipeline import route_question


def parse_chart_filter_str(raw_filter: str, note: str = "") -> Dict[str, Any]:
    """Parses CSV chart_filter (e.g. 'dasha_planet=Saturn', 'planet=Mars') and note."""
    f_str = (raw_filter or "").strip()
    n_str = (note or "").strip()
    parsed: Dict[str, Any] = {
        "raw": f_str,
        "required_dasha_planet": None,
        "required_planet": None,
        "requires_birth_time": True,
        "requires_dasha": False,
        "requires_follow_up": "multi-turn" in n_str.lower(),
        "out_of_scope_reason": n_str if n_str.lower().startswith("out_of_scope") else None,
    }
    if f_str.startswith("dasha_planet="):
        parsed["required_dasha_planet"] = f_str.split("=", 1)[1].strip()
        parsed["requires_dasha"] = True
    elif f_str.startswith("planet="):
        parsed["required_planet"] = f_str.split("=", 1)[1].strip()
    if "sign/lagna/nakshatra" in n_str.lower():
        parsed["requires_birth_time"] = True
    return parsed


def ingest_question_bank_csv(
    csv_path: Path | str = "dataset/raw/question_bank_1500.csv",
    output_jsonl: Optional[Path | str] = "dataset/master/question_bank.jsonl",
) -> Dict[str, Any]:
    """
    Loads and validates the 1,500-question bank CSV.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Question bank CSV not found: {path}")

    seen_texts: Dict[str, str] = {}
    records: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, str]] = []
    uncertain: List[str] = []
    domain_counts = Counter()
    group_counts = Counter()
    style_counts = Counter()

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = (row.get("id") or "").strip()
            q_text = (row.get("question") or "").strip()
            group = (row.get("group") or "").strip()
            raw_domain = (row.get("domain") or "").strip()
            raw_intent = (row.get("intent") or "").strip()
            emotion = (row.get("emotion") or "").strip()
            style = (row.get("style") or "").strip()
            timeframe = (row.get("timeframe") or "").strip()
            chart_filter_raw = (row.get("chart_filter") or "").strip()
            note = (row.get("note") or "").strip()

            norm_q = " ".join(q_text.lower().split())
            if norm_q in seen_texts:
                duplicates.append({"id": qid, "duplicate_of": seen_texts[norm_q], "question": q_text})
            else:
                seen_texts[norm_q] = qid

            # Existing classifier & registry check
            try:
                routed = route_question(q_text)
                clf_domain = routed.get("domain")
                clf_intent = routed.get("intent")
                clf_complexity = routed.get("complexity")
            except Exception:
                clf_domain, clf_intent, clf_complexity = None, None, "unknown"
                uncertain.append(qid)

            _, mapped_q_type, _ = classify_eight_question_type(q_text, detected_domain=raw_domain)
            parsed_filter = parse_chart_filter_str(chart_filter_raw, note)
            if timeframe == "current dasha" or raw_domain == "dasha":
                parsed_filter["requires_dasha"] = True

            rec = {
                "question_id": qid,
                "question": q_text,
                "group": group,
                "sampling_category": raw_domain,
                "domain": raw_domain,
                "intent": raw_intent,
                "question_type": mapped_q_type,
                "classifier_domain": clf_domain,
                "classifier_intent": clf_intent,
                "classifier_complexity": clf_complexity,
                "emotion": emotion,
                "style": style,
                "timeframe": timeframe,
                "language": "hinglish" if style == "hinglish" else "en",
                "chart_filter": parsed_filter,
                "note": note,
            }
            records.append(rec)
            domain_counts[raw_domain] += 1
            group_counts[group] += 1
            style_counts[style] += 1

    if output_jsonl:
        out_p = Path(output_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "total_imported": len(records),
        "duplicate_count": len(duplicates),
        "uncertain_count": len(uncertain),
        "domain_counts": dict(domain_counts),
        "group_counts": dict(group_counts),
        "style_counts": dict(style_counts),
    }
