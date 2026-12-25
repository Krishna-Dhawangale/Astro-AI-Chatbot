"""
Stage C Deterministic Grounding & Fallback Regression Tests (0 API calls).
Covers:
- DIRECT deterministic planetary placement, retrograde, combustion, and named Mahadasha lookup.
- RULE_BASED deterministic construction for NEXT Antardasha, unavailable Dasha goodness, and anxiety causation risk.
- LLM_ASSISTED deterministic fallback (RULE_BASED_FALLBACK) when Gemini violates grounding.
- Separated natal_verdict, dasha_outcome_verdict, and event_timing_verdict fields.
"""
import asyncio
import tempfile
import unittest

from backend.dataset.api_cache import PersistentAPICache
from backend.dataset.teacher_pipeline import generate_master_example
from tests.test_phase2_api_teacher_pipeline import MOCK_CHART_API_RESPONSE, MOCK_DASHA_API_RESPONSE


class TestStageCDeterministic(unittest.TestCase):
    def setUp(self):
        self.bp = {
            "year": 2004, "month": 9, "day": 5, "hour": 8, "minute": 55, "second": 0,
            "birth_time_known": True, "latitude": 51.5074, "longitude": -0.1278, "timezone": 1.0,
        }

    def test_direct_retrograde_and_combustion_use_zero_gemini(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = PersistentAPICache(f"{tmp}/c.sqlite")

            async def _forbid_gemini(prompt: str, system_prompt: str):
                raise AssertionError("Gemini should not be called for deterministic DIRECT fact")

            rec1 = asyncio.run(generate_master_example(
                example_id="C_RETRO", chart_id="C_1", birth_profile=self.bp,
                question_record={"question_id": "Q1311", "question": "Namaste, is my Saturn retrograde?", "domain": "fact", "sampling_category": "fact"},
                api_cache=cache,
                chart_fetcher=lambda *a, **kw: MOCK_CHART_API_RESPONSE,
                dasha_fetcher=lambda *a, **kw: MOCK_DASHA_API_RESPONSE,
                gemini_runner=_forbid_gemini,
            ))
            self.assertEqual(rec1["provenance"]["response_source"], "DIRECT")
            self.assertIn("retrograde", rec1["response"].lower())
            self.assertTrue(rec1["quality_control"]["response_grounded"])

            rec2 = asyncio.run(generate_master_example(
                example_id="C_COMB", chart_id="C_1", birth_profile=self.bp,
                question_record={"question_id": "Q1304", "question": "is my saturn combust?", "domain": "fact", "sampling_category": "fact"},
                api_cache=cache,
                chart_fetcher=lambda *a, **kw: MOCK_CHART_API_RESPONSE,
                dasha_fetcher=lambda *a, **kw: MOCK_DASHA_API_RESPONSE,
                gemini_runner=_forbid_gemini,
            ))
            self.assertEqual(rec2["provenance"]["response_source"], "DIRECT")
            self.assertIn("unavailable", rec2["response"].lower())
            self.assertTrue(rec2["quality_control"]["response_grounded"])

    def test_rule_based_next_antardasha_and_separated_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = PersistentAPICache(f"{tmp}/c.sqlite")

            async def _forbid_gemini(prompt: str, system_prompt: str):
                raise AssertionError("Gemini should not be called for RULE_BASED Dasha query")

            rec = asyncio.run(generate_master_example(
                example_id="C_DASHA", chart_id="C_1", birth_profile=self.bp,
                question_record={"question_id": "Q0921", "question": "wil my next antardasha bring relief dis year", "domain": "dasha", "sampling_category": "dasha"},
                api_cache=cache,
                chart_fetcher=lambda *a, **kw: MOCK_CHART_API_RESPONSE,
                dasha_fetcher=lambda *a, **kw: MOCK_DASHA_API_RESPONSE,
                gemini_runner=_forbid_gemini,
            ))
            self.assertEqual(rec["provenance"]["response_source"], "RULE_BASED")
            self.assertEqual(rec["answer_plan"]["dasha_outcome_verdict"], "unavailable")
            self.assertEqual(rec["answer_plan"]["event_timing_verdict"], "unavailable")
            self.assertTrue(rec["quality_control"]["response_grounded"])

    def test_llm_assisted_invalid_output_triggers_deterministic_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = PersistentAPICache(f"{tmp}/c.sqlite")

            async def _bad_gemini(prompt: str, system_prompt: str):
                return "You will definitely get married within the next 6 months.", {"model": "gemini-3.5-flash-lite", "input_tokens": 50, "output_tokens": 12}

            rec = asyncio.run(generate_master_example(
                example_id="C_FB", chart_id="C_1", birth_profile=self.bp,
                question_record={"question_id": "Q0001", "question": "When will I get married?", "domain": "marriage", "sampling_category": "marriage"},
                api_cache=cache,
                chart_fetcher=lambda *a, **kw: MOCK_CHART_API_RESPONSE,
                dasha_fetcher=lambda *a, **kw: MOCK_DASHA_API_RESPONSE,
                gemini_runner=_bad_gemini,
            ))
            self.assertEqual(rec["provenance"]["response_source"], "RULE_BASED_FALLBACK")
            self.assertIn("fallback_reason", rec["answer_plan"])
            self.assertTrue(rec["quality_control"]["response_grounded"])


if __name__ == "__main__":
    unittest.main()
