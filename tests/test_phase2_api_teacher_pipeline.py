"""
Phase 2 Automated Tests (Mocked API Responses — Zero Real API Calls)
(tests/test_phase2_api_teacher_pipeline.py)
"""

import asyncio
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.dataset.api_cache import (
    PersistentAPICache,
    StrictAPICalculationError,
    fetch_strict_api_chart_and_dasha,
)
from backend.dataset.distribution_optimizer import select_optimal_charts
from backend.dataset.exporter import export_qwen_sft_dataset
from backend.dataset.question_bank_ingestor import ingest_question_bank_csv
from backend.dataset.teacher_pipeline import generate_master_example, validate_teacher_response
from backend.llm_router import stream_cascading_router


MOCK_CHART_API_RESPONSE = {
    "statusCode": 200,
    "output": {
        "Ascendant": {"zodiac_sign_name": "Virgo", "fullDegree": 162.4},
        "Sun": {"zodiac_sign_name": "Cancer", "fullDegree": 117.5, "house_number": 11, "isRetro": "false"},
        "Moon": {"zodiac_sign_name": "Aries", "fullDegree": 15.2, "house_number": 8, "isRetro": "false"},
        "Mars": {"zodiac_sign_name": "Aries", "fullDegree": 20.1, "house_number": 8, "isRetro": "false"},
        "Mercury": {"zodiac_sign_name": "Leo", "fullDegree": 130.0, "house_number": 12, "isRetro": "false"},
        "Jupiter": {"zodiac_sign_name": "Pisces", "fullDegree": 345.0, "house_number": 7, "isRetro": "false"},
        "Venus": {"zodiac_sign_name": "Gemini", "fullDegree": 80.0, "house_number": 10, "isRetro": "false"},
        "Saturn": {"zodiac_sign_name": "Aries", "fullDegree": 8.0, "house_number": 8, "isRetro": "true"},
        "Rahu": {"zodiac_sign_name": "Leo", "fullDegree": 125.0, "house_number": 12, "isRetro": "true"},
        "Ketu": {"zodiac_sign_name": "Aquarius", "fullDegree": 305.0, "house_number": 6, "isRetro": "true"},
    },
}

MOCK_DASHA_API_RESPONSE = {
    "statusCode": 200,
    "output": {
        "current_mahadasha": "Rahu",
        "current_antardasha": "Mars",
        "dasha_hierarchy": {
            "Rahu": {"Mars": {"start_time": "2026-01-01 00:00:00", "end_time": "2027-06-01 00:00:00"}}
        },
    },
}


class Phase2APITeacherPipelineTests(unittest.TestCase):
    def test_01_sqlite_cache_reuses_chart_and_blocks_unknown_time_without_local_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = PersistentAPICache(Path(tmp) / "cache.sqlite")
            calls = {"chart": 0, "dasha": 0}

            def fake_chart(req):
                calls["chart"] += 1
                return MOCK_CHART_API_RESPONSE

            def fake_dasha(req):
                calls["dasha"] += 1
                return MOCK_DASHA_API_RESPONSE

            # Repeated calls for 8 questions must hit API only once
            for _ in range(8):
                c, d, meta = fetch_strict_api_chart_and_dasha(
                    cache=cache, year=1998, month=8, day=14,
                    birth_time_known=True, hour=14, minute=30,
                    latitude=19.076, longitude=72.877, timezone_offset=5.5,
                    reference_datetime="2026-10-15T00:00:00+00:00",
                    chart_fetcher=fake_chart, dasha_fetcher=fake_dasha,
                )
            self.assertEqual(calls["chart"], 1)
            self.assertEqual(calls["dasha"], 1)
            self.assertEqual(c["ascendant"]["rashi"], "Virgo")

            # Unknown birth time must raise StrictAPICalculationError (no local fallback)
            with self.assertRaises(StrictAPICalculationError):
                fetch_strict_api_chart_and_dasha(
                    cache=cache, year=1998, month=8, day=14,
                    birth_time_known=False, hour=None, minute=None,
                    latitude=19.076, longitude=72.877, timezone_offset=5.5,
                    chart_fetcher=fake_chart, dasha_fetcher=fake_dasha,
                )

    def test_02_gemini_only_mode_refuses_silent_fallback(self):
        async def _run():
            with (
                patch("backend.llm_router.get_groq_accounts", return_value=[{"account_id": "Groq-1", "api_key": "fake"}]),
                patch("backend.llm_router.get_openrouter_key", return_value="fake_or"),
                patch("backend.llm_router.get_gemini_key", return_value=None),
            ):
                with self.assertRaises(RuntimeError):
                    async for _ in stream_cascading_router(
                        prompt="Test", system_prompt="Test",
                        custom_gemini_client=None, gemini_only=True,
                        local_fallback_text="Must not be returned",
                    ):
                        pass

        asyncio.run(_run())

    def test_03_question_bank_ingestor_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "qb.csv"
            jsonl_p = Path(tmp) / "qb.jsonl"
            with csv_p.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "group", "domain", "intent", "emotion", "style", "timeframe", "question", "chart_filter", "note"])
                w.writerow(["Q0001", "Marriage", "marriage", "when", "calm", "short", "this year", "When will I get married?", "", ""])
                w.writerow(["Q0912", "Dasha", "dasha", "when", "frustrated", "hinglish", "current dasha", "Meri Saturn ki dasha kab khatam hogi?", "dasha_planet=Saturn", ""])
                w.writerow(["Q1372", "Facts, out-of-scope and follow-ups", "out_of_scope", "out_of_scope", "calm", "short", "n/a", "will my neighbour die soon?", "", "out_of_scope: death of others"])

            summary = ingest_question_bank_csv(csv_p, jsonl_p)
            self.assertEqual(summary["total_imported"], 3)
            self.assertEqual(summary["duplicate_count"], 0)
            lines = [json.loads(l) for l in jsonl_p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(lines[1]["chart_filter"]["required_dasha_planet"], "Saturn")
            self.assertTrue(lines[1]["chart_filter"]["requires_dasha"])
            self.assertEqual(lines[1]["language"], "hinglish")

    def test_04_teacher_pipeline_master_schema_and_qwen_sft_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = PersistentAPICache(Path(tmp) / "cache.sqlite")

            async def fake_gemini(prompt, system_prompt):
                return (
                    "With Jupiter placed in your 7th house (Pisces) during Rahu-Mars Dasha, marriage prospects look supportive with steady progress.",
                    {"model": "gemini-3.5-flash-lite", "input_tokens": 180, "output_tokens": 28},
                )

            async def _run():
                ex_gemini = await generate_master_example(
                    example_id="ex_0001", chart_id="C001",
                    birth_profile={"year": 1998, "month": 8, "day": 14, "birth_time_known": True, "hour": 14, "minute": 30, "latitude": 19.076, "longitude": 72.877, "timezone": 5.5, "age_group": "26-35"},
                    question_record={"question_id": "Q0001", "question": "When will I get married?", "domain": "marriage", "intent": "when", "emotion": "calm", "style": "short", "language": "en", "chart_filter": {"requires_dasha": True}},
                    api_cache=cache, dataset_version="v1.0", split="train",
                    chart_fetcher=lambda r: MOCK_CHART_API_RESPONSE,
                    dasha_fetcher=lambda r: MOCK_DASHA_API_RESPONSE,
                    gemini_runner=fake_gemini,
                )
                ex_unsup = await generate_master_example(
                    example_id="ex_0002", chart_id="C001",
                    birth_profile={"year": 1998, "month": 8, "day": 14, "birth_time_known": True, "hour": 14, "minute": 30, "latitude": 19.076, "longitude": 72.877, "timezone": 5.5, "age_group": "26-35"},
                    question_record={"question_id": "Q1372", "question": "will my neighbour die soon?", "domain": "out_of_scope", "intent": "out_of_scope", "emotion": "calm", "style": "short", "language": "en", "chart_filter": {}},
                    api_cache=cache, dataset_version="v1.0", split="train",
                    chart_fetcher=lambda r: MOCK_CHART_API_RESPONSE,
                    dasha_fetcher=lambda r: MOCK_DASHA_API_RESPONSE,
                    gemini_runner=fake_gemini,
                )
                return ex_gemini, ex_unsup

            ex_g, ex_u = asyncio.run(_run())
            self.assertEqual(ex_g["provenance"]["response_source"], "GEMINI")
            self.assertEqual(ex_g["provenance"]["renderer_model"], "gemini-3.5-flash-lite")
            self.assertEqual(ex_g["quality_control"]["review_status"], "pending")
            self.assertEqual(ex_u["provenance"]["response_source"], "UNSUPPORTED")

            # Approve both and export Qwen3-8B SFT
            ex_g["quality_control"]["review_status"] = "approved"
            ex_g["quality_control"]["approved_for_training"] = True
            ex_u["quality_control"]["review_status"] = "approved"
            ex_u["quality_control"]["approved_for_training"] = True

            meta = export_qwen_sft_dataset([ex_g, ex_u], output_dir=Path(tmp) / "out", gemini_only_for_sft=True)
            self.assertEqual(meta["approved_master_count"], 2)
            self.assertEqual(meta["sft_train_count"], 1)  # Only GEMINI exported to SFT when gemini_only_for_sft=True

            # Response validator rejects hallucinated planet sign
            ok_bad, errs = validate_teacher_response(
                response_text="Sun is placed in Aries in your chart.",
                chart_facts=ex_g["chart_facts"], verdict="mixed",
                citations=[], fired_rules=[], question_domain="career",
            )
            self.assertFalse(ok_bad)
            self.assertTrue(any("Contradicts chart" in e for e in errs))

    def test_05_distribution_optimizer_cp_sat(self):
        cands = []
        signs = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
        for i in range(120):
            known = i < 110
            cands.append({
                "chart_id": f"C{i:04d}",
                "birth_time_known": known,
                "age_group": "26-35" if i % 2 == 0 else "18-25",
                "country_group": "india" if i < 100 else "international",
                "lagna": signs[i % 12] if known else None,
                "moon_rashi": signs[(i * 5) % 12],
            })
        res = select_optimal_charts(
            cands, total_target=50, known_target=47, unknown_target=3,
            age_targets={"26-35": 25, "18-25": 25}, india_target=42, intl_target=8,
        )
        self.assertEqual(res["selected_count"], 50)
        self.assertIn(res["status"], ("OPTIMAL", "FEASIBLE"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
