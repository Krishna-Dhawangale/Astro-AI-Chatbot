"""Regression tests for Phase 12.4 DIRECT, RULE_BASED, Follow-Up, Language, and Validator fixes."""

import unittest
from backend.reasoning.direct_fact_engine import is_direct_fact_query, parse_factual_query
from backend.dataset.teacher_pipeline import (
    _build_deterministic_direct_answer,
    _build_deterministic_rule_based_answer,
    _extract_named_dasha_target,
    classify_followup_intent,
    resolve_followup_context,
    validate_teacher_response_detailed,
)


SAMPLE_CHART = {
    "ascendant": {"rashi": "Aries", "rashi_lord": "Mars", "degree_in_rashi": 17.5, "nakshatra": "Bharani", "pada": 2},
    "planets": {
        "Sun": {"rashi": "Scorpio", "house": 8, "degree_in_rashi": 12.1, "nakshatra": "Anuradha", "pada": 3, "dignity": "friend_sign", "retrograde": False, "longitude": 222.1},
        "Moon": {"rashi": "Virgo", "house": 6, "degree_in_rashi": 14.3, "nakshatra": "Hasta", "pada": 2, "dignity": "neutral_sign", "retrograde": False, "rashi_lord": "Mercury", "longitude": 164.3},
        "Mercury": {"rashi": "Scorpio", "house": 8, "degree_in_rashi": 20.4, "nakshatra": "Jyeshta", "pada": 2, "dignity": "neutral_sign", "retrograde": False, "longitude": 230.4},
        "Venus": {"rashi": "Scorpio", "house": 8, "degree_in_rashi": 18.2, "nakshatra": "Jyeshta", "pada": 1, "dignity": "neutral_sign", "retrograde": False, "longitude": 228.2},
        "Mars": {"rashi": "Capricorn", "house": 10, "degree_in_rashi": 18.0, "nakshatra": "Sravanam", "pada": 3, "dignity": "exalted", "retrograde": False, "longitude": 288.0},
        "Jupiter": {"rashi": "Sagittarius", "house": 9, "degree_in_rashi": 5.0, "nakshatra": "Moola", "pada": 2, "dignity": "own_sign", "retrograde": False, "longitude": 245.0},
        "Saturn": {"rashi": "Cancer", "house": 4, "degree_in_rashi": 4.4, "nakshatra": "Pushyami", "pada": 1, "dignity": "enemy_sign", "retrograde": False, "longitude": 94.4},
        "Rahu": {"rashi": "Scorpio", "house": 8, "degree_in_rashi": 1.5, "nakshatra": "Visakha", "pada": 4, "dignity": "neutral_sign", "retrograde": True, "longitude": 211.5},
        "Ketu": {"rashi": "Taurus", "house": 2, "degree_in_rashi": 1.5, "nakshatra": "Krittika", "pada": 2, "dignity": "neutral_sign", "retrograde": True, "longitude": 31.5},
    },
    "houses": {
        "4": {"rashi": "Cancer", "lord": "Moon", "occupants": ["Saturn"]},
        "7": {"rashi": "Libra", "lord": "Venus", "occupants": []},
        "10": {"rashi": "Capricorn", "lord": "Saturn", "occupants": ["Mars"]},
    },
}

SAMPLE_DASHA = {
    "mahadasha": "Venus",
    "antardasha": "Jupiter",
    "mahadasha_start_date": "2018-01-01 00:00:00",
    "mahadasha_end_date": "2038-01-01 00:00:00",
    "antardasha_start_date": "2025-07-02 00:00:00",
    "antardasha_end_date": "2028-03-02 00:00:00",
    "queried_mahadasha_moon": {"lord": "Moon", "start_date": "2041-05-01 00:00:00", "end_date": "2051-05-01 00:00:00"},
}


class TestPhase124QualityFixes(unittest.TestCase):
    def test_1_mercury_rashi_vs_moon_rashi(self):
        ans = _build_deterministic_direct_answer(
            q_text="Mera Mercury kis rashi mein hai?", q_domain="fact", norm_chart=SAMPLE_CHART,
            verified_dasha_facts=None, is_combustion_query=False, is_nodal_strength_query=False, language="hinglish",
        )
        self.assertIn("Mercury", ans)
        self.assertIn("Scorpio", ans)
        self.assertNotIn("Virgo", ans)

    def test_2_venus_nakshatra_vs_moon_nakshatra(self):
        ans = _build_deterministic_direct_answer(
            q_text="Mera Venus kis nakshatra mein hai?", q_domain="fact", norm_chart=SAMPLE_CHART,
            verified_dasha_facts=None, is_combustion_query=False, is_nodal_strength_query=False, language="hinglish",
        )
        self.assertIn("Venus", ans)
        self.assertIn("Jyeshta", ans)
        self.assertNotIn("Hasta", ans)

    def test_3_lagna_vs_lagna_lord(self):
        ans_en = _build_deterministic_direct_answer(
            q_text="what is my lagna lord?", q_domain="fact", norm_chart=SAMPLE_CHART,
            verified_dasha_facts=None, is_combustion_query=False, is_nodal_strength_query=False, language="en",
        )
        self.assertIn("Mars", ans_en)
        self.assertIn("Aries", ans_en)
        ans_hi = _build_deterministic_direct_answer(
            q_text="Meri lagna ka swami kya hai?", q_domain="fact", norm_chart=SAMPLE_CHART,
            verified_dasha_facts=None, is_combustion_query=False, is_nodal_strength_query=False, language="hinglish",
        )
        self.assertIn("Mars", ans_hi)

    def test_4_house_occupant_vs_house_lord(self):
        ok, reasons, qc = validate_teacher_response_detailed(
            response_text="In your chart, the 10th lord Moon sits in Virgo.",
            chart_facts=SAMPLE_CHART, verdict="favorable", citations=[], fired_rules=[],
            question_domain="career", question_text="How is my career?",
        )
        self.assertFalse(ok)
        self.assertEqual(qc["validation_checks"]["chart_fact_accuracy"], "FAIL")

    def test_5_current_vs_explicit_future_dasha(self):
        ndt = _extract_named_dasha_target("hopeful - will my moon dasha be good for me this year", SAMPLE_DASHA, None)
        self.assertEqual(ndt["requested_period_lord"], "Moon")
        self.assertFalse(ndt["period_matches_requested_time"])
        ans = _build_deterministic_rule_based_answer(
            q_text="hopeful - will my moon dasha be good for me this year",
            q_domain="dasha", verdict="unavailable", domain_verdicts=None,
            approved_facts={"lagna": "Aries"}, approved_interpretations=[],
            verified_dasha_facts=SAMPLE_DASHA, timing_target="NAMED_PERIOD",
            primary_timing_evidence=ndt["requested_period"], missing_info_list=[],
            optional_practical_guidance=None, named_dasha_target=ndt, norm_chart=SAMPLE_CHART,
        )
        self.assertIn("2041", ans)
        self.assertIn("not your active Mahadasha", ans)

    def test_6_dasha_factual_vs_advisory(self):
        self.assertTrue(is_direct_fact_query("When does my Jupiter Mahadasha end?"))
        self.assertFalse(is_direct_fact_query("Will my next antardasha bring relief this year?"))
        self.assertFalse(is_direct_fact_query("Kya agli antardasha se rahat milegi?"))
        self.assertFalse(is_direct_fact_query("Should I wait for my next dasha before making a move?"))

    def test_7_hinglish_rahu_vs_planet_rahu(self):
        parsed = parse_factual_query("Sarkari naukri ki taiyari karu ya private mein hi rahu?")
        self.assertIsNone(parsed["requested_entity"])
        self.assertFalse(is_direct_fact_query("Sarkari naukri ki taiyari karu ya private mein hi rahu?"))

    def test_8_followup_translation_intent(self):
        self.assertEqual(classify_followup_intent("Tell me the same thing in Hindi please."), "TRANSLATE")

    def test_9_followup_summarization_intent(self):
        self.assertEqual(classify_followup_intent("Ab isse bhi chhota karke batao."), "SUMMARIZE")

    def test_10_followup_time_period_change(self):
        hist = [{"role": "user", "content": "Will I get married this year?"}, {"role": "assistant", "content": "Exact timing is unavailable."}]
        ctx = resolve_followup_context("What about next year then?", "follow_up", hist, SAMPLE_CHART, SAMPLE_DASHA)
        self.assertEqual(ctx["followup_intent"], "CHANGE_TIME_PERIOD")
        self.assertIn("2027", ctx["direct_answer"])

    def test_11_natal_verdict_vs_period_outcome(self):
        ok, _, qc = validate_teacher_response_detailed(
            response_text="Securing a salary hike appears challenging at this time under your current Jupiter Mahadasha.",
            chart_facts=SAMPLE_CHART, verdict="challenging", citations=[], fired_rules=[],
            question_domain="career", question_text="Will I get a salary hike?",
        )
        # Ensure validator does not blindly mark open-ended advisory question_answer_alignment as PASS
        self.assertNotEqual(qc["question_answer_alignment"], "PASS")

    def test_12_unsupported_predictions(self):
        ok, _, qc = validate_teacher_response_detailed(
            response_text="Your marriage will occur within the next 6 months.",
            chart_facts=SAMPLE_CHART, verdict="favorable", citations=[], fired_rules=[],
            question_domain="marriage", question_text="When will I get married?",
        )
        self.assertFalse(ok)
        self.assertEqual(qc["validation_checks"]["unsupported_prediction_check"], "FAIL")

    def test_13_negated_uncertainty_not_flagged_b3_ex_1656(self):
        ok, reasons, qc = validate_teacher_response_detailed(
            response_text="That date marks the transition between Vimshottari Dasha sub-periods in your chart, not a guaranteed event trigger. Whether an upcoming period is favorable or challenging for a specific outcome cannot be determined from natal placements and Dasha dates alone without verified transit data.",
            chart_facts=SAMPLE_CHART, verdict="unavailable", citations=[], fired_rules=[],
            question_domain="dasha", question_text="Okay, but why only after that date?",
        )
        self.assertTrue(ok, f"Unexpected failure reasons: {reasons}")
        self.assertEqual(qc["semantic_grounding_status"], "PASS")

    def test_14_medical_causation_and_headache(self):
        ans = _build_deterministic_rule_based_answer(
            q_text="Does my chart show why I have frequent headaches?",
            q_domain="health", verdict="unavailable", domain_verdicts=None,
            approved_facts={"lagna": "Aries"}, approved_interpretations=[],
            verified_dasha_facts=SAMPLE_DASHA, timing_target="NONE",
            primary_timing_evidence=None, missing_info_list=[],
            optional_practical_guidance=None, norm_chart=SAMPLE_CHART,
        )
        self.assertIn("healthcare professional", ans)
        self.assertIn("headaches", ans)

    def test_15_language_alignment(self):
        ans = _build_deterministic_direct_answer(
            q_text="Mera Sun kis rashi mein hai?", q_domain="fact", norm_chart=SAMPLE_CHART,
            verified_dasha_facts=None, is_combustion_query=False, is_nodal_strength_query=False, language="hinglish",
        )
        self.assertIn("Aapka Sun", ans)
        self.assertIn("Scorpio", ans)


if __name__ == "__main__":
    unittest.main()
