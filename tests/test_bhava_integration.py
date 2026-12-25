"""
Bhava Knowledge Integration Tests (tests/test_bhava_integration.py)
-------------------------------------------------------------------
Covers all 16 required integration scenarios offline (0 external API calls).
"""

import unittest

from backend.reasoning.bhava_knowledge_adapter import (
    DOMAIN_HOUSE_MAP,
    build_bhava_registry,
    evaluate_bhava_knowledge,
    review_bhava_text,
)
from backend.reasoning.verdict_aggregator import aggregate_evidence_and_verdict


def _sample_chart(birth_time_known=True, mars_house=10, occupant_consistent=True):
    houses = {
        str(h): {"house": h, "rashi": "Aries", "lord": "Mars", "occupants": [], "house_lord_placement": mars_house}
        for h in range(1, 13)
    }
    if occupant_consistent:
        houses[str(mars_house)]["occupants"].append("Mars")
        houses["4"]["occupants"].append("Jupiter")
        houses["7"]["occupants"].append("Venus")
        houses["5"]["occupants"].append("Moon")
    return {
        "birth_time_known": birth_time_known,
        "lagna": {"rashi": "Aries"} if birth_time_known else None,
        "houses": houses if birth_time_known else {},
        "planets": {
            "Mars": {"house": mars_house, "rashi": "Capricorn", "dignity": "exalted"},
            "Jupiter": {"house": 4, "rashi": "Cancer", "dignity": "exalted"},
            "Venus": {"house": 7, "rashi": "Libra", "dignity": "own_sign"},
            "Moon": {"house": 5, "rashi": "Leo", "dignity": "friend_sign"},
        },
    }


class BhavaIntegrationTests(unittest.TestCase):
    def test_01_all_108_planet_in_house_ids(self):
        reg = build_bhava_registry()
        p_items = [r for r in reg if r["rule_type"] == "conditional_interpretation"]
        self.assertEqual(len(p_items), 108)

    def test_02_all_12_house_summaries(self):
        reg = build_bhava_registry()
        s_items = [r for r in reg if r["rule_type"] == "house_summary"]
        self.assertEqual(len(s_items), 12)

    def test_03_correct_planet_and_house_match(self):
        # Jupiter in House 4 -> property/education domain matches BHAVA_H04_JUPITER
        res = evaluate_bhava_knowledge(chart_facts=_sample_chart(), question_type="education", domain="education")
        ids = {r["rule_id"] for r in res}
        self.assertIn("BHAVA_H04_JUPITER", ids)
        self.assertIn("BHAVA_H04_SUMMARY", ids)

    def test_04_incorrect_house_condition_rejected(self):
        # Mars is in House 10, so Mars must NOT match House 7 for marriage
        res = evaluate_bhava_knowledge(chart_facts=_sample_chart(mars_house=10), question_type="marriage", domain="marriage")
        ids = {r["rule_id"] for r in res}
        self.assertNotIn("BHAVA_H07_MARS", ids)
        self.assertNotIn("BHAVA_H10_MARS", ids)

    def test_05_unknown_birth_time_rejected(self):
        res = evaluate_bhava_knowledge(chart_facts=_sample_chart(birth_time_known=False), question_type="career", domain="career")
        self.assertEqual(res, [])

    def test_06_missing_house_information_rejected(self):
        ch = _sample_chart()
        ch["houses"] = {}
        self.assertEqual(evaluate_bhava_knowledge(chart_facts=ch, question_type="career", domain="career"), [])

    def test_07_inconsistent_house_occupant_rejected(self):
        res = evaluate_bhava_knowledge(chart_facts=_sample_chart(mars_house=4, occupant_consistent=False), question_type="property", domain="property")
        ids = {r["rule_id"] for r in res}
        self.assertNotIn("BHAVA_H04_MARS", ids)

    def test_08_domain_relevance_filtering(self):
        res = evaluate_bhava_knowledge(chart_facts=_sample_chart(), question_type="career", domain="career")
        self.assertTrue(all(r["domain"] == "career" for r in res))

    def test_09_genuine_multi_domain_reasoning_scoped(self):
        res = evaluate_bhava_knowledge(
            chart_facts=_sample_chart(),
            question_type="multi_domain",
            domain="finance",
            relevant_domains=["finance", "property"],
        )
        doms = {r["domain"] for r in res}
        self.assertTrue(doms.issubset({"finance", "property"}))
        self.assertNotIn("marriage", doms)

    def test_10_duplicate_evidence_prevention(self):
        res = evaluate_bhava_knowledge(
            chart_facts=_sample_chart(),
            question_type="multi_domain",
            domain="education",
            relevant_domains=["education", "education"],
        )
        keys = [(r["rule_id"], r["domain"]) for r in res]
        self.assertEqual(len(keys), len(set(keys)))

    def test_11_neutral_bhava_does_not_change_verdict(self):
        bhava = evaluate_bhava_knowledge(chart_facts=_sample_chart(), question_type="education", domain="education")
        self.assertTrue(all(r["polarity"] == "neutral" and not r["contributes_to_verdict"] for r in bhava))
        res = aggregate_evidence_and_verdict(
            question_type="education",
            domain="education",
            chart_facts=_sample_chart(),
            explicit_fired_rules=bhava,
            chart_filter_ok=True,
        )
        self.assertEqual(res["verdict"], "unavailable")
        self.assertEqual(res["citations"], [])

    def test_12_missing_interpretation_handled(self):
        status, _ = review_bhava_text("")
        self.assertEqual(status, "excluded_empty")

    def test_13_dasha_lord_natal_placement_limited(self):
        res = evaluate_bhava_knowledge(
            chart_facts=_sample_chart(),
            question_type="dasha_timing",
            domain="dasha",
            timing_context={"mahadasha": "Moon", "antardasha": "Jupiter"},
        )
        # Note: Moon is in H5, Jupiter in H4; check occupant list consistency
        self.assertTrue(all("NOT a Dasha-period" in r["limitations"][0] for r in res))

    def test_14_medical_and_safety_filtering(self):
        s1, _ = review_bhava_text("Chronic illness or surgery risk.")
        s2, _ = review_bhava_text("Guaranteed success in career.")
        self.assertEqual(s1, "excluded_safety_review")
        self.assertEqual(s2, "excluded_safety_review")

    def test_15_bhava_h10_mars_excluded_for_surgery(self):
        reg = {r["rule_id"]: r for r in build_bhava_registry()}
        self.assertEqual(reg["BHAVA_H10_MARS"]["review_status"], "excluded_safety_review")

    def test_16_domain_house_map_explicit(self):
        self.assertEqual(DOMAIN_HOUSE_MAP["career"], [10])
        self.assertEqual(DOMAIN_HOUSE_MAP["marriage"], [7])
        self.assertEqual(DOMAIN_HOUSE_MAP["finance"], [2, 11])


if __name__ == "__main__":
    unittest.main()
