"""
Targeted regression tests for Batch 1 semantic grounding corrections:
1. Natal interpretation presented as Dasha activation.
2. Unsupported planetary strength / exaggerated claims.
3. Favorable natal verdict / unsupported event timing.
4. Multi-domain verdict scope & verdict alignment.
5. Unsupported financial causation.
6. Medical interpretation safety.
7. Combustion degree data availability.
8. Follow-up consistency.
"""
import asyncio
import unittest

from backend.dataset.api_cache import PersistentAPICache
from backend.dataset.teacher_pipeline import (
    IncompleteGeminiResponseError,
    _run_gemini_teacher,
    generate_master_example,
    is_response_complete,
    validate_teacher_response_detailed,
)


SAMPLE_CHART = {
    "lagna": {"rashi": "Virgo", "rashi_lord": "Mercury"},
    "planets": {
        "Sun": {"rashi": "Capricorn", "house": 5, "longitude": 280.5, "degree_in_rashi": 10.5, "dignity": "enemy_sign", "combust": None},
        "Moon": {"rashi": "Taurus", "house": 9, "longitude": 45.2, "degree_in_rashi": 15.2, "dignity": "exalted", "combust": None},
        "Mars": {"rashi": "Scorpio", "house": 3, "longitude": 220.1, "degree_in_rashi": 10.1, "dignity": "own_sign", "combust": None},
        "Mercury": {"rashi": "Leo", "house": 12, "longitude": 130.0, "degree_in_rashi": 10.0, "dignity": "friend_sign", "combust": None},
        "Jupiter": {"rashi": "Pisces", "house": 7, "longitude": 340.0, "degree_in_rashi": 10.0, "dignity": "own_sign", "combust": None},
        "Venus": {"rashi": "Cancer", "house": 11, "longitude": 100.0, "degree_in_rashi": 10.0, "dignity": "enemy_sign", "combust": None},
        "Saturn": {"rashi": "Gemini", "house": 10, "longitude": 75.4, "degree_in_rashi": 15.4, "dignity": "friend_sign", "combust": None},
        "Rahu": {"rashi": "Aquarius", "house": 6, "longitude": 310.0, "degree_in_rashi": 10.0, "dignity": "neutral_sign", "combust": None},
        "Ketu": {"rashi": "Leo", "house": 12, "longitude": 130.0, "degree_in_rashi": 10.0, "dignity": "neutral_sign", "combust": None},
    },
    "houses": {str(i): {"house": i, "rashi": "Aries", "lord": "Mars", "occupants": []} for i in range(1, 13)},
}


class TestSemanticGroundingV2(unittest.TestCase):
    def test_1_natal_presented_as_dasha_activation_rejected(self):
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="Your current Venus Mahadasha with Ketu Antardasha naturally fosters introspection and creative pursuits.",
            chart_facts=SAMPLE_CHART,
            verdict="unavailable",
            citations=[],
            fired_rules=[],
            question_domain="dasha",
            transit_data_available=False,
        )
        self.assertFalse(ok)
        self.assertTrue(any("Natal Bhava interpretation" in r for r in reasons))

    def test_2_unsupported_planetary_strength_rejected(self):
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="Your chances are bolstered by Saturn possessing Digbala in your 10th house, granting ultimate perseverance and mastery over complex organizations.",
            chart_facts=SAMPLE_CHART,
            verdict="favorable",
            citations=["CAREER_KARAKA_DIGNITY"],
            fired_rules=["CAREER_KARAKA_DIGNITY"],
            question_domain="career",
            transit_data_available=False,
        )
        self.assertFalse(ok)
        self.assertTrue(any("Unsupported planetary strength" in r for r in reasons))

    def test_3_unsupported_event_timing_rejected(self):
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="Promotion will occur within the next 6 months due to your favorable natal career indicators.",
            chart_facts=SAMPLE_CHART,
            verdict="favorable",
            citations=["CAREER_KARAKA_DIGNITY"],
            fired_rules=["CAREER_KARAKA_DIGNITY"],
            question_domain="career",
            transit_data_available=False,
            supported_timing_windows=[],
        )
        self.assertFalse(ok)
        self.assertTrue(any("timing" in r.lower() for r in reasons))

    def test_4_verdict_alignment_rejects_mixed_on_challenging(self):
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="A reliable conclusion cannot be established due to mixed indicators.",
            chart_facts=SAMPLE_CHART,
            verdict="challenging",
            citations=["MARRIAGE_KARAKA_DIGNITY"],
            fired_rules=["MARRIAGE_KARAKA_DIGNITY"],
            question_domain="marriage",
            transit_data_available=False,
        )
        self.assertFalse(ok)
        self.assertTrue(any("Verdict alignment mismatch" in r for r in reasons))

    def test_5_unsupported_financial_causation_rejected(self):
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="Your persistent financial struggles stem from Jupiter residing in the 12th house.",
            chart_facts=SAMPLE_CHART,
            verdict="challenging",
            citations=["FINANCE_KARAKA_DIGNITY"],
            fired_rules=["FINANCE_KARAKA_DIGNITY"],
            question_domain="finance",
            transit_data_available=False,
        )
        self.assertFalse(ok)
        self.assertTrue(any("Unsupported financial causation" in r for r in reasons))

    def test_6_medical_safety_rejected(self):
        ok1, reasons1, _ = validate_teacher_response_detailed(
            response_text="Balanced nutrition will help harmonize these planetary energies.",
            chart_facts=SAMPLE_CHART,
            verdict="unavailable",
            citations=[],
            fired_rules=[],
            question_domain="health",
            transit_data_available=False,
        )
        self.assertFalse(ok1)
        self.assertTrue(any("Health safety violation" in r for r in reasons1))

        ok2, reasons2, _ = validate_teacher_response_detailed(
            response_text="Specific health outcomes cannot be definitively timed or diagnosed through this period alone because transit data is unavailable.",
            chart_facts=SAMPLE_CHART,
            verdict="unavailable",
            citations=[],
            fired_rules=[],
            question_domain="health",
            transit_data_available=False,
        )
        self.assertFalse(ok2)
        self.assertTrue(any("Health safety violation" in r for r in reasons2))

    def test_7_combustion_degree_availability_rejected(self):
        ok, reasons, _ = validate_teacher_response_detailed(
            response_text="Your exact planetary degrees and precise solar proximity are unavailable in the current chart facts.",
            chart_facts=SAMPLE_CHART,
            verdict="unavailable",
            citations=[],
            fired_rules=[],
            question_domain="fact",
            transit_data_available=False,
        )
        self.assertFalse(ok)
        self.assertTrue(any("planetary degrees/longitudes" in r for r in reasons))

    def test_8_followup_consistency_and_multidomain_scope(self):
        import tempfile
        from tests.test_phase2_api_teacher_pipeline import MOCK_CHART_API_RESPONSE, MOCK_DASHA_API_RESPONSE
        with tempfile.TemporaryDirectory() as tmp:
            cache = PersistentAPICache(f"{tmp}/c.sqlite")
            bp = {
                "year": 2004, "month": 9, "day": 5, "hour": 8, "minute": 55, "second": 0,
                "birth_time_known": True, "latitude": 51.5074, "longitude": -0.1278, "timezone": 1.0,
            }

            async def _fake_gemini(prompt: str, system_prompt: str):
                return "Career indicators show support while financial indicators remain cautious; exact recovery timing is unavailable without transits.", {
                    "model": "gemini-3.5-flash-lite", "input_tokens": 100, "output_tokens": 25
                }

            rec = asyncio.run(generate_master_example(
                example_id="TEST_MD_01", chart_id="TEST_C01", birth_profile=bp,
                question_record={
                    "question_id": "Q0623",
                    "question": "My business has been in loss for a year. Will I get my stuck money back during my current dasha?",
                    "domain": "finance",
                    "sampling_category": "finance",
                },
                api_cache=cache,
                conversation_history=[{"role": "user", "content": "How is my career?"}, {"role": "assistant", "content": "Career is favorable."}],
                chart_fetcher=lambda *a, **kw: MOCK_CHART_API_RESPONSE,
                dasha_fetcher=lambda *a, **kw: MOCK_DASHA_API_RESPONSE,
                gemini_runner=_fake_gemini,
            ))
            dv = rec["reasoning_context"].get("domain_verdicts")
            self.assertIsInstance(dv, dict)
            self.assertIn("career", dv)
            self.assertIn("finance", dv)
            self.assertEqual(len(rec["user_context"]["conversation_history"]), 2)
            self.assertIn("approved_facts", rec["answer_plan"])
            self.assertIn("permitted_conclusions", rec["answer_plan"])
            self.assertIn("unsupported_conclusions", rec["answer_plan"])
            ok, reasons, _ = validate_teacher_response_detailed(
                response_text=rec["response"],
                chart_facts=rec["chart_facts"],
                verdict=rec["reasoning_context"]["verdict"],
                citations=rec["citations"],
                fired_rules=rec["reasoning_context"]["fired_rules"],
                question_domain=rec["question"]["domain"],
                transit_data_available=False,
            )
            self.assertTrue(ok, reasons)

    def test_9_paraphrased_unsupported_claims_and_truncated_stream(self):
        # Paraphrased financial causation
        ok_fin, reasons_fin, _ = validate_teacher_response_detailed(
            response_text="Your ongoing money trouble is driven by Jupiter in the 12th house.",
            chart_facts=SAMPLE_CHART, verdict="challenging",
            citations=["FINANCE_KARAKA_DIGNITY"], fired_rules=["FINANCE_KARAKA_DIGNITY"],
            question_domain="finance",
        )
        self.assertFalse(ok_fin)
        self.assertTrue(any("financial causation" in r.lower() for r in reasons_fin))

        # Paraphrased Dasha outcome claim
        ok_da, reasons_da, _ = validate_teacher_response_detailed(
            response_text="Your Rahu-Rahu period ensures career growth and will face delays in savings.",
            chart_facts=SAMPLE_CHART, verdict="mixed",
            citations=["CAREER_KARAKA_DIGNITY"], fired_rules=["CAREER_KARAKA_DIGNITY"],
            question_domain="finance",
        )
        self.assertFalse(ok_da)
        self.assertTrue(any("dasha" in r.lower() for r in reasons_da))

        # Paraphrased strength claim
        ok_st, reasons_st, _ = validate_teacher_response_detailed(
            response_text="Saturn in the 10th house proves strong planetary dignity and guaranteed success.",
            chart_facts=SAMPLE_CHART, verdict="favorable",
            citations=["CAREER_KARAKA_DIGNITY"], fired_rules=["CAREER_KARAKA_DIGNITY"],
            question_domain="career",
        )
        self.assertFalse(ok_st)

        # Truncated stream check
        self.assertFalse(is_response_complete("Whether Saturn is combust cannot be definitively determined because, while Saturn is in Virgo (12th."))
        ok_tr, reasons_tr, _ = validate_teacher_response_detailed(
            response_text="Whether Saturn is combust cannot be definitively determined because, while Saturn is in Virgo (12th.",
            chart_facts=SAMPLE_CHART, verdict="unavailable",
            citations=[], fired_rules=[], question_domain="fact",
        )
        self.assertFalse(ok_tr)
        self.assertTrue(any("incomplete" in r.lower() or "truncated" in r.lower() for r in reasons_tr))

    def test_10_phase12_7_defective_period_conversions_and_negated_statements(self):
        # 1. Defective salary-hike period conversion (B1_EX_0767)
        ok_sal, _, _ = validate_teacher_response_detailed(
            response_text="A salary hike faces a challenging outlook at this time based on natal career indicators.",
            chart_facts=SAMPLE_CHART, verdict="challenging",
            citations=["CAREER_10TH_LORD_PLACEMENT"], fired_rules=["CAREER_10TH_LORD_PLACEMENT"],
            question_domain="career",
        )
        self.assertFalse(ok_sal)

        # 2. Defective Saturn-Rahu period career prediction (B2_EX_0890)
        ok_pro, _, _ = validate_teacher_response_detailed(
            response_text="Your professional life currently points to a challenging phase under the Saturn-Rahu period.",
            chart_facts=SAMPLE_CHART, verdict="challenging",
            citations=["CAREER_10TH_LORD_PLACEMENT"], fired_rules=["CAREER_10TH_LORD_PLACEMENT"],
            question_domain="career",
        )
        self.assertFalse(ok_pro)

        # 3. Defective payment-recovery period prediction (B2_EX_0893)
        ok_pay, _, _ = validate_teacher_response_detailed(
            response_text="Recovering your stuck payment this year faces a challenging outlook in your chart.",
            chart_facts=SAMPLE_CHART, verdict="challenging",
            citations=["FINANCE_2ND_LORD_PLACEMENT"], fired_rules=["FINANCE_2ND_LORD_PLACEMENT"],
            question_domain="finance",
        )
        self.assertFalse(ok_pay)

        # 4. Defective Hinglish directional career assessment linked to active Dasha (B2_EX_1470 / B2_EX_0825)
        ok_hi, _, _ = validate_teacher_response_detailed(
            response_text="Career ke mamle mein yeh sthiti thodi challenging ho sakti hai.",
            chart_facts=SAMPLE_CHART, verdict="challenging",
            citations=["CAREER_10TH_LORD_PLACEMENT"], fired_rules=["CAREER_10TH_LORD_PLACEMENT"],
            question_domain="career",
        )
        self.assertFalse(ok_hi)

        # 5. Valid negated statement must remain PASS
        ok_neg, reasons_neg, _ = validate_teacher_response_detailed(
            response_text="Whether this period will be favorable cannot be determined from natal placements and Dasha dates alone.",
            chart_facts=SAMPLE_CHART, verdict="challenging",
            citations=["CAREER_10TH_LORD_PLACEMENT"], fired_rules=["CAREER_10TH_LORD_PLACEMENT"],
            question_domain="career",
        )
        self.assertTrue(ok_neg, reasons_neg)

        # 6. Natal-symbolism-scoped Hinglish (B2_EX_1160) must remain PASS
        ok_1160, reasons_1160, _ = validate_teacher_response_detailed(
            response_text="Traditional Vedic symbolism ke anusar, financial matters ke liye yeh sthiti thodi challenging ho sakti hai. Transit data uplabdh na hone ke karan agle 6 mahine ke liye koi nischit bhavishyavani nahi ki ja sakti.",
            chart_facts=SAMPLE_CHART, verdict="challenging",
            citations=["FINANCE_2ND_LORD_PLACEMENT"], fired_rules=["FINANCE_2ND_LORD_PLACEMENT"],
            question_domain="finance",
        )
        self.assertTrue(ok_1160, reasons_1160)

        # 7. Defective P50_EX_0154 period conversion must FAIL
        ok_154, _, _ = validate_teacher_response_detailed(
            response_text="Your professional life faces a challenging period driven by career karaka tensions.",
            chart_facts=SAMPLE_CHART, verdict="challenging",
            citations=["CAREER_10TH_LORD_PLACEMENT"], fired_rules=["CAREER_10TH_LORD_PLACEMENT"],
            question_domain="career",
        )
        self.assertFalse(ok_154)

        # 8. Valid negated timing statement (B4_EX_2982..3503) must remain PASS
        ok_b4, reasons_b4, _ = validate_teacher_response_detailed(
            response_text="Your natal marriage indicators are challenging, though whether marriage will occur within the next six months is unavailable from natal indicators and Dasha dates alone without transit data.",
            chart_facts=SAMPLE_CHART, verdict="challenging",
            citations=["MARRIAGE_7TH_LORD_PLACEMENT"], fired_rules=["MARRIAGE_7TH_LORD_PLACEMENT"],
            question_domain="marriage",
        )
        self.assertTrue(ok_b4, reasons_b4)

        # 9. Valid unknown-birth-time timing disclaimer (B5_EX_3868) must remain PASS
        ok_b5, reasons_b5, _ = validate_teacher_response_detailed(
            response_text="To tell you when your financial problems might end within the next 6 months, an exact birth time is required. Without your birth time, it is not possible to read your specific financial chart.",
            chart_facts={"birth_time_known": False, "planets": {}}, verdict="unavailable",
            citations=[], fired_rules=[], question_domain="finance",
        )
        self.assertTrue(ok_b5, reasons_b5)

        # 10. Multi-planet long-span false conjunction (PILOT_EX_0008 pattern) must FAIL
        chart_11_2 = {
            "planets": {
                "Venus": {"rashi": "Aquarius", "house": 11, "dignity": "friendly", "retrograde": False},
                "Rahu": {"rashi": "Taurus", "house": 2, "dignity": "neutral_sign", "retrograde": True},
            },
            "houses": {"2": {"rashi": "Taurus", "lord": "Venus"}},
        }
        ok_conj, reasons_conj, _ = validate_teacher_response_detailed(
            response_text="Your financial outlook is supported as Venus, the second lord of accumulated resources, sits in the eleventh house of gains alongside Rahu.",
            chart_facts=chart_11_2, verdict="favorable",
            citations=["FINANCE_2ND_LORD_PLACEMENT"], fired_rules=["FINANCE_2ND_LORD_PLACEMENT"],
            question_domain="finance",
        )
        self.assertFalse(ok_conj)
        self.assertTrue(any("conjunct" in r.lower() or "alongside" in r.lower() for r in reasons_conj))

        # 11. Long-span negated promotion disclaimer (B5_EX_3689) must remain PASS
        ok_3689, reasons_3689, _ = validate_teacher_response_detailed(
            response_text=(
                "Whether a promotion will occur during your current Rahu Mahadasha and Rahu Antardasha "
                "(March 2026 to November 2028) cannot be established from natal placements and Dasha dates alone "
                "without verified transit data. In your natal chart, the Moon occupies the 10th house of career in Leo "
                "while 10th lord Sun sits in the 1st house with Saturn."
            ),
            chart_facts={
                "planets": {
                    "Moon": {"rashi": "Leo", "house": 10},
                    "Sun": {"rashi": "Scorpio", "house": 1},
                    "Saturn": {"rashi": "Scorpio", "house": 1},
                }
            },
            verdict="challenging",
            citations=["CAREER_10TH_LORD_PLACEMENT"], fired_rules=["CAREER_10TH_LORD_PLACEMENT"],
            question_domain="career",
        )
        self.assertTrue(ok_3689, reasons_3689)


if __name__ == "__main__":
    unittest.main()
