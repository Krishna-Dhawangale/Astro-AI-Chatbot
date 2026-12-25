"""
Non-Blocking Live Dataset Collector (backend/dataset/collector.py)
------------------------------------------------------------------
Collects processed Q&A interactions at the end of /chat and stores them
in PostgreSQL with review_status='pending' and split='unassigned'.

Never blocks or breaks normal chat responses if database/collection fails.
"""

import logging
import re
from typing import Any, Dict, List, Optional

try:
    from backend.database.connection import AsyncSessionLocal
    from backend.database.services import get_or_create_birth_chart, save_dataset_example
    from backend.reasoning.question_bank import check_chart_filter, classify_eight_question_type
    from backend.reasoning.verdict_aggregator import aggregate_evidence_and_verdict
except ImportError:
    from database.connection import AsyncSessionLocal
    from database.services import get_or_create_birth_chart, save_dataset_example
    from reasoning.question_bank import check_chart_filter, classify_eight_question_type
    from reasoning.verdict_aggregator import aggregate_evidence_and_verdict

logger = logging.getLogger(__name__)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)


def strip_think_tags(text: str) -> str:
    """Removes any internal <think>...</think> blocks from user-facing text."""
    if not text:
        return ""
    cleaned = _THINK_TAG_RE.sub("", text)
    return cleaned.replace("<think>", "").replace("</think>", "").strip()


def sanitize_conversation_history(history: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """Preserves multi-turn conversation history cleanly without PII fields."""
    if not history:
        return []
    sanitized: List[Dict[str, str]] = []
    for turn in history[-10:]:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", "")).strip()
        content = strip_think_tags(str(turn.get("content", "")))
        if role in ("user", "assistant") and content:
            sanitized.append({"role": role, "content": content})
    return sanitized


async def collect_chat_example(
    *,
    birth_year: int,
    birth_month: int,
    birth_day: int,
    birth_time_known: bool,
    birth_hour: Optional[float],
    latitude: float,
    longitude: float,
    timezone_offset: float,
    chart_facts: Dict[str, Any],
    user_question: str,
    response_text: str,
    detected_domain: Optional[str] = None,
    stage8_result: Optional[Dict[str, Any]] = None,
    explicit_fired_rules: Optional[List[Dict[str, Any]]] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    user_id: Optional[str] = None,
    teacher_model: Optional[str] = None,
    source: str = "live_user",
    chart_facts_version: str = "v1.0",
    rule_engine_version: str = "stage8_v1",
    dataset_version: str = "live_v1",
) -> Optional[Dict[str, Any]]:
    """
    Collects a single processed /chat turn into PostgreSQL with review_status='pending'.
    All exceptions are caught and logged separately so /chat never fails.
    """
    try:
        q_id, q_type, chart_filter = classify_eight_question_type(user_question, detected_domain=detected_domain)
        filter_ok, missing = check_chart_filter(chart_filter, chart_facts)

        verdict_pkg = aggregate_evidence_and_verdict(
            question_type=q_type,
            domain=chart_filter.get("domain", q_type),
            chart_facts=chart_facts,
            stage8_result=stage8_result,
            explicit_fired_rules=explicit_fired_rules,
            chart_filter_ok=filter_ok,
            missing_reasons=missing,
        )

        clean_response = strip_think_tags(response_text)
        clean_history = sanitize_conversation_history(conversation_history)

        async with AsyncSessionLocal() as db:
            chart = await get_or_create_birth_chart(
                db,
                birth_year=birth_year,
                birth_month=birth_month,
                birth_day=birth_day,
                birth_time_known=birth_time_known,
                birth_hour=birth_hour,
                latitude=latitude,
                longitude=longitude,
                timezone_offset=timezone_offset,
                chart_facts=chart_facts,
                user_id=user_id,
                chart_facts_version=chart_facts_version,
                cohort="live_user",
                split="unassigned",
            )
            example = await save_dataset_example(
                db,
                chart_id=chart.chart_id,
                question_id=q_id,
                question_type=q_type,
                user_question=user_question,
                conversation_history=clean_history,
                chart_facts=chart_facts,
                fired_rules=verdict_pkg["fired_rules"],
                citations=verdict_pkg["citations"],
                verdict=verdict_pkg["verdict"],
                rationale=verdict_pkg["rationale"],
                response=clean_response,
                source=source,
                chart_facts_version=chart_facts_version,
                rule_engine_version=rule_engine_version,
                teacher_model=teacher_model,
                dataset_version=dataset_version,
                split=chart.split,
            )
            return {
                "example_id": example.example_id,
                "chart_id": chart.chart_id,
                "question_type": q_type,
                "verdict": verdict_pkg["verdict"],
                "review_status": example.review_status,
            }
    except Exception as exc:
        logger.warning("[DATASET COLLECTOR] Non-blocking collection failed: %s", exc)
        return None
