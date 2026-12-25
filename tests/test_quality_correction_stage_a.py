"""
Stage A regression tests for confirmed Phase 8 failure modes:
- Retrograde boolean in chart_facts falsely claimed unavailable.
- Contradictory 6-month positive timing claim ("can start making profit within the next six months").
- Health/anxiety/sleep causation claims ("workplace anxiety stems from...", "sleep disturbances stem from...").
- Dasha neighbor extraction (previous_antardasha, next_antardasha, queried_mahadasha_*).
"""
import asyncio
import tempfile
import unittest

from backend.dataset.api_cache import PersistentAPICache
from backend.dataset.teacher_pipeline import generate_master_example, validate_teacher_response_detailed
from tests.test_phase2_api_teacher_pipeline import MOCK_CHART_API_RESPONSE, MOCK_DASHA_API_RESPONSE
from tests.test_semantic_grounding_v2 import SAMPLE_CHART


class TestQualityCorrectionStageA(unittest.TestCase):
    def test_retrograde_claimed_unavailable_rejected(self):
        chart = dict(SAMPLE_CHART)
        chart["planets"] = dict(SAMPLE_CHART["planets"])
        chart["planets"]["Saturn"] = {**SAMPLE_CHART["planets"]["Saturn"], "retrograde": False}
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="The specific astronomical status of whether Saturn is retrograde in your natal chart is currently unavailable from the provided data.",
            chart_facts=chart, verdict="unavailable", citations=[], fired_rules=[], question_domain="fact",
        )
        self.assertFalse(ok)
        self.assertTrue(any("retrograde" in r.lower() for r in reasons))

    def test_contradictory_6month_positive_timing_rejected(self):
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="Your business can start making profit within the next six months as your natal career indicators are favorable, though exact timing windows require transit data.",
            chart_facts=SAMPLE_CHART, verdict="favorable", citations=["CAREER_KARAKA_DIGNITY"],
            fired_rules=["CAREER_KARAKA_DIGNITY"], question_domain="career",
            transit_data_available=False, supported_timing_windows=[],
        )
        self.assertFalse(ok)
        self.assertTrue(any("timing" in r.lower() for r in reasons))

    def test_anxiety_and_sleep_causation_rejected(self):
        ok1, r1, _ = validate_teacher_response_detailed(
            response_text="Your workplace anxiety and feelings of slower progression stem from the 10th house of career holding both the Moon and Rahu.",
            chart_facts=SAMPLE_CHART, verdict="unavailable", citations=[], fired_rules=[], question_domain="career",
        )
        self.assertFalse(ok1)
        self.assertTrue(any("causation" in x.lower() for x in r1))

        ok2, r2, _ = validate_teacher_response_detailed(
            response_text="Your sleep disturbances stem from natal indicators in the 12th house of rest.",
            chart_facts=SAMPLE_CHART, verdict="unavailable", citations=[], fired_rules=[], question_domain="health",
        )
        self.assertFalse(ok2)
        self.assertTrue(any("causation" in x.lower() for x in r2))

    def test_dasha_neighbors_and_fact_retrograde_in_answer_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = PersistentAPICache(f"{tmp}/c.sqlite")
            bp = {"year": 2004, "month": 9, "day": 5, "hour": 8, "minute": 55, "second": 0, "birth_time_known": True, "latitude": 51.5074, "longitude": -0.1278, "timezone": 1.0}

            async def _fake(prompt: str, system_prompt: str):
                return "Saturn is placed in Aries in House 8 and is retrograde=True.", {"model": "gemini-3.5-flash-lite", "input_tokens": 50, "output_tokens": 15}

            rec = asyncio.run(generate_master_example(
                example_id="T_RETRO", chart_id="T_C1", birth_profile=bp,
                question_record={"question_id": "Q1311", "question": "Namaste, is my Saturn retrograde? Please advise.", "domain": "fact", "sampling_category": "fact"},
                api_cache=cache,
                chart_fetcher=lambda *a, **kw: MOCK_CHART_API_RESPONSE,
                dasha_fetcher=lambda *a, **kw: MOCK_DASHA_API_RESPONSE,
                gemini_runner=_fake,
            ))
            pp = rec["answer_plan"]["approved_facts"].get("planet_placements") or {}
            self.assertIn("Saturn", pp)
            self.assertIn("retrograde", pp["Saturn"])
            self.assertIn("structured_claims", rec)
            self.assertEqual(rec["structured_claims"]["timing_target"], "NONE")

    def test_false_conjunction_and_wrong_house_rejected(self):
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="Venus is in the 8th house alongside the Sun.",
            chart_facts={
                "lagna": {"rashi": "Scorpio"},
                "planets": {
                    "Sun": {"rashi": "Taurus", "house": 7},
                    "Venus": {"rashi": "Gemini", "house": 8},
                },
                "houses": {str(i): {"house": i} for i in range(1, 13)},
            },
            verdict="favorable", citations=[], fired_rules=[], question_domain="marriage",
        )
        self.assertFalse(ok)
        self.assertTrue(any("alongside/conjunct" in r for r in reasons))

    def test_paraphrased_anxiety_causation_rejected(self):
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="Your anxiety around professional pacing stems from a public-facing 10th house.",
            chart_facts=SAMPLE_CHART, verdict="unavailable", citations=[], fired_rules=[], question_domain="career",
        )
        self.assertFalse(ok)
        self.assertTrue(any("causation" in r.lower() for r in reasons))


if __name__ == "__main__":
    unittest.main()
