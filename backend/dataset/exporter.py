"""
Review-Gated Anonymized JSONL Exporter (backend/dataset/exporter.py)
--------------------------------------------------------------------
Exports ONLY review_status='approved' records from PostgreSQL (or structured
records) into versioned JSONL files:
  - master_dataset.jsonl
  - meta.jsonl
  - train.jsonl
  - validation.jsonl

Strips all PII (names, emails, user_ids) and forbids <think> tags in responses.
"""

import datetime
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

try:
    from backend.dataset.splitter import verify_no_chart_leakage
except ImportError:
    from dataset.splitter import verify_no_chart_leakage

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)

PII_KEYS = {"name", "user_name", "email", "user_id", "phone", "address"}


def _scrub_pii_from_text(text: str, pii_terms: Optional[Iterable[str]] = None) -> str:
    if not text:
        return ""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _THINK_RE.sub("", cleaned).replace("<think>", "").replace("</think>", "")
    for term in pii_terms or []:
        t = (term or "").strip()
        if len(t) >= 3 and t.lower() not in {"guest", "seeker", "user"}:
            cleaned = re.sub(rf"\b{re.escape(t)}\b", "[REDACTED_NAME]", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _scrub_dict_pii(obj: Any, pii_terms: Optional[Iterable[str]] = None) -> Any:
    if isinstance(obj, dict):
        return {
            k: _scrub_dict_pii(v, pii_terms)
            for k, v in obj.items()
            if k not in PII_KEYS
        }
    if isinstance(obj, list):
        return [_scrub_dict_pii(item, pii_terms) for item in obj]
    if isinstance(obj, str):
        return _scrub_pii_from_text(obj, pii_terms)
    return obj


def sanitize_export_record(
    record: Dict[str, Any],
    pii_terms: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Produces a clean, anonymized export dictionary matching the master schema,
    with user-facing response strictly separated from rationale and zero <think>.
    """
    clean_response = _scrub_pii_from_text(str(record.get("response", "")), pii_terms)
    clean_question = _scrub_pii_from_text(str(record.get("user_question", "")), pii_terms)
    clean_facts = _scrub_dict_pii(record.get("chart_facts") or {}, pii_terms)
    clean_rationale = _scrub_dict_pii(record.get("rationale"), pii_terms)
    clean_history = _scrub_dict_pii(record.get("conversation_history") or [], pii_terms)

    return {
        "example_id": record["example_id"],
        "chart_id": record["chart_id"],
        "question_id": record.get("question_id"),
        "chart_facts": clean_facts,
        "fired_rules": list(record.get("fired_rules") or []),
        "verdict": record["verdict"],
        "question_type": record["question_type"],
        "domain": record.get("domain") or record["question_type"],
        "user_question": clean_question,
        "conversation_history": clean_history,
        "response": clean_response,
        "citations": list(record.get("citations") or []),
        "rationale": clean_rationale,
        "source": record.get("source", "live_user"),
        "cohort": record.get("cohort", "live_user"),
        "chart_facts_version": record.get("chart_facts_version", "v1.0"),
        "rule_engine_version": record.get("rule_engine_version", "stage8_v1"),
        "teacher_model": record.get("teacher_model"),
        "split": record.get("split", "unassigned"),
        "created_at": record.get("created_at"),
        "reviewed_at": record.get("reviewed_at"),
    }


def export_approved_dataset(
    examples: Iterable[Dict[str, Any]],
    *,
    output_dir: Path | str,
    dataset_version: str,
    schema_version: str = "v1.0",
    rule_engine_version: str = "stage8_v1",
    pii_terms: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Exports ONLY review_status='approved' examples to:
      - master_dataset.jsonl
      - meta.jsonl
      - train.jsonl
      - validation.jsonl
    Returns summary counts and paths.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    status_counts = Counter()
    approved_rows: List[Dict[str, Any]] = []
    cohort_counts = Counter()
    chart_splits: Dict[str, Set[str]] = {"train": set(), "val": set(), "unassigned": set()}

    for raw in examples:
        status = raw.get("review_status", "pending")
        status_counts[status] += 1
        if status != "approved":
            continue

        clean = sanitize_export_record(raw, pii_terms=pii_terms)
        if not clean["response"]:
            continue

        approved_rows.append(clean)
        cohort_counts[clean.get("cohort", "live_user")] += 1
        sp = clean.get("split", "unassigned")
        chart_splits.setdefault(sp, set()).add(clean["chart_id"])

    is_clean, overlap = verify_no_chart_leakage(approved_rows)
    if not is_clean:
        raise ValueError(f"Chart leakage detected across train and val splits: {sorted(overlap)}")

    train_rows = [r for r in approved_rows if r.get("split") == "train"]
    val_rows = [r for r in approved_rows if r.get("split") == "val"]

    def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    master_file = out_path / "master_dataset.jsonl"
    train_file = out_path / "train.jsonl"
    val_file = out_path / "validation.jsonl"
    meta_file = out_path / "meta.jsonl"

    _write_jsonl(master_file, approved_rows)
    _write_jsonl(train_file, train_rows)
    _write_jsonl(val_file, val_rows)

    all_charts = set().union(*chart_splits.values()) if chart_splits else set()
    meta_record = {
        "dataset_version": dataset_version,
        "schema_version": schema_version,
        "rule_engine_version": rule_engine_version,
        "exported_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_charts": len(all_charts),
        "total_examples_exported": len(approved_rows),
        "review_status_counts": {
            "approved": status_counts["approved"],
            "pending": status_counts["pending"],
            "rejected": status_counts["rejected"],
        },
        "cohort_example_counts": dict(cohort_counts),
        "chart_split_counts": {k: len(v) for k, v in chart_splits.items()},
        "example_split_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "unassigned": len([r for r in approved_rows if r.get("split") == "unassigned"]),
        },
    }
    _write_jsonl(meta_file, [meta_record])

    return {
        "output_dir": str(out_path),
        "files": {
            "master_dataset": str(master_file),
            "meta": str(meta_file),
            "train": str(train_file),
            "validation": str(val_file),
        },
        "meta": meta_record,
    }


async def export_from_db(
    db: Any,
    *,
    output_dir: Path | str,
    dataset_version: str,
    schema_version: str = "v1.0",
    rule_engine_version: str = "stage8_v1",
) -> Dict[str, Any]:
    """
    Queries PostgreSQL for approved DatasetExample rows and exports them to JSONL.
    """
    from sqlalchemy import select
    try:
        from backend.database.models import BirthChart, DatasetExample
    except ImportError:
        from database.models import BirthChart, DatasetExample

    stmt = (
        select(DatasetExample, BirthChart.cohort)
        .join(BirthChart, DatasetExample.chart_id == BirthChart.chart_id)
        .where(DatasetExample.dataset_version == dataset_version)
    )
    res = await db.execute(stmt)
    records = []
    for ex, cohort in res.all():
        d = ex.to_anonymized_dict()
        d["review_status"] = ex.review_status
        d["cohort"] = cohort
        records.append(d)

    return export_approved_dataset(
        records,
        output_dir=output_dir,
        dataset_version=dataset_version,
        schema_version=schema_version,
        rule_engine_version=rule_engine_version,
    )


def build_qwen_user_content(record: Dict[str, Any], pii_terms: Optional[Iterable[str]] = None) -> str:
    """
    Formats the inference-time user context (question, domain, intent, chart facts,
    timing context, evaluated rules, evidence, verdict, and limitations) without any
    PII, internal IDs, or split/review metadata.
    """
    q = record.get("question") or {}
    u = record.get("user_context") or {}
    r = record.get("reasoning_context") or {}
    t = record.get("timing_context") or {}
    cf = _scrub_dict_pii(record.get("chart_facts") or {}, pii_terms)

    context_payload = {
        "question": _scrub_pii_from_text(str(q.get("text") or record.get("user_question") or ""), pii_terms),
        "domain": q.get("domain"),
        "intent": q.get("intent"),
        "question_type": q.get("question_type") or record.get("question_type"),
        "birth_time_known": u.get("birth_time_known", True),
        "age_group": u.get("age_group"),
        "chart_facts": cf,
        "timing_context": t,
        "evaluated_rules": r.get("evaluated_rules", []),
        "supporting_factors": r.get("supporting_factors", []),
        "challenging_factors": r.get("challenging_factors", []),
        "verdict": r.get("verdict") or record.get("verdict"),
        "verdict_scope": r.get("verdict_scope"),
        "missing_information": r.get("missing_information", []),
        "limitations": r.get("limitations", []),
    }
    return json.dumps(context_payload, ensure_ascii=False)


def export_qwen_sft_dataset(
    records: Iterable[Dict[str, Any]],
    *,
    output_dir: Path | str,
    dataset_version: str = "v1.0",
    gemini_only_for_sft: bool = True,
    pii_terms: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Exports approved master dataset records into:
      - master/master_dataset.jsonl (all approved response modes)
      - sft/train.jsonl & sft/validation.jsonl (Qwen3-8B conversational JSONL)
      - sft/meta.jsonl (counts & split provenance)
    """
    try:
        from backend.reasoning.llm_renderer import get_renderer_system_instruction
    except ImportError:
        from reasoning.llm_renderer import get_renderer_system_instruction

    out_root = Path(output_dir)
    master_dir = out_root / "master"
    sft_dir = out_root / "sft"
    master_dir.mkdir(parents=True, exist_ok=True)
    sft_dir.mkdir(parents=True, exist_ok=True)

    all_records = list(records)
    approved_master: List[Dict[str, Any]] = []
    sft_train: List[Dict[str, Any]] = []
    sft_val: List[Dict[str, Any]] = []
    mode_counts = Counter()
    chart_splits: Dict[str, Set[str]] = {"train": set(), "val": set()}

    for rec in all_records:
        qc = rec.get("quality_control") or {}
        if qc.get("review_status") != "approved" or not qc.get("approved_for_training"):
            continue
        if not qc.get("response_grounded", True):
            continue

        clean_resp = _scrub_pii_from_text(str(rec.get("response", "")), pii_terms)
        if not clean_resp:
            continue

        sp = rec.get("split", "unassigned")
        if sp in ("train", "val"):
            chart_splits[sp].add(rec["chart_id"])

        approved_master.append(rec)
        prov = rec.get("provenance") or {}
        resp_src = prov.get("response_source", "GEMINI")
        mode_counts[resp_src] += 1

        if gemini_only_for_sft and resp_src != "GEMINI":
            continue

        is_hinglish = (rec.get("user_context") or {}).get("language") == "hinglish"
        sys_prompt = get_renderer_system_instruction("50–75 words", is_hinglish=is_hinglish)
        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]

        # Preserve prior conversation turns for follow-up examples
        for turn in (rec.get("user_context") or {}).get("conversation_history") or []:
            if isinstance(turn, dict) and turn.get("role") in ("user", "assistant"):
                messages.append({
                    "role": turn["role"],
                    "content": _scrub_pii_from_text(str(turn.get("content", "")), pii_terms),
                })

        messages.append({"role": "user", "content": build_qwen_user_content(rec, pii_terms=pii_terms)})
        messages.append({"role": "assistant", "content": clean_resp})

        sft_row = {"messages": messages}
        if sp == "train":
            sft_train.append(sft_row)
        elif sp == "val":
            sft_val.append(sft_row)

    overlap = chart_splits["train"] & chart_splits["val"]
    if overlap:
        raise ValueError(f"Chart leakage detected across train/val: {sorted(overlap)}")

    def _write(p: Path, items: List[Dict[str, Any]]) -> None:
        with p.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    _write(master_dir / "master_dataset.jsonl", approved_master)
    _write(sft_dir / "train.jsonl", sft_train)
    _write(sft_dir / "validation.jsonl", sft_val)

    meta = {
        "dataset_version": dataset_version,
        "exported_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "approved_master_count": len(approved_master),
        "response_source_counts": dict(mode_counts),
        "sft_train_count": len(sft_train),
        "sft_val_count": len(sft_val),
        "chart_split_counts": {k: len(v) for k, v in chart_splits.items()},
    }
    _write(sft_dir / "meta.jsonl", [meta])
    return meta
