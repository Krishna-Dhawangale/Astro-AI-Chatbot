"""
Phase 10 Regression Tests — Systematic Reasoning & Answer Quality Fixes.
Zero external API calls.
"""
from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path

from backend.dataset.api_cache import PersistentAPICache
from backend.dataset.teacher_pipeline import (
    _build_deterministic_direct_answer,
    _build_deterministic_rule_based_answer,
    _select_intent_practical_guidance,
    _summarize_explain_factors,
    generate_master_example,
    resolve_followup_context,
    validate_teacher_response_detailed,
)
from backend.reasoning.direct_fact_engine import is_direct_fact_query

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_20 = ROOT / "dataset" / "phase13_3" / "cumulative_master_dataset_4000_qualified_v1.jsonl"
CHARTS_V3 = ROOT / "dataset" / "batch_5" / "cumulative_birth_charts_500.jsonl"
CACHE_10 = ROOT / "dataset" / "cache" / "pilot_api_cache.sqlite"
CACHE_50 = ROOT / "dataset" / "cache" / "pilot50_api_cache.sqlite"


def _forbid_api(*args, **kwargs):
    raise RuntimeError("No API calls allowed in offline Phase 10 tests.")


class TestPhase10SystematicFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sample = {
            r["example_id"]: r
            for r in map(json.loads, SAMPLE_20.read_text(encoding="utf-8").splitlines())
        }
        cls.charts = {
            c["chart_id"]: c
            for c in map(json.loads, CHARTS_V3.read_text(encoding="utf-8").splitlines())
        }

    def test_followup_health_house_reference_not_property(self) -> None:
        r32 = self.sample["PILOT_EX_0032"]
        hist = r32["user_context"]["conversation_history"]
        res = resolve_followup_context(
            "Which house are you talking about?",
            "property",
            hist,
            norm_chart=r32["chart_facts"],
        )
        self.assertTrue(res["is_contextual_followup"])
        self.assertEqual(res["resolved_domain"], "health")
        self.assertEqual(res["referenced_houses"], [1, 6])
        self.assertIn("House 1", res["direct_answer"])
        self.assertIn("House 6", res["direct_answer"])
        self.assertNotIn("property", res["direct_answer"].lower())

    def test_followup_planet_timing_ambiguous_and_topic_change(self) -> None:
        hist_career = [
            {"role": "user", "content": "Should I switch my job?"},
            {"role": "assistant", "content": "In your career chart, Saturn in the 10th house and Venus Mahadasha are active."},
        ]
        # Planet reference
        p_res = resolve_followup_context("What about that planet?", "other", hist_career)
        self.assertTrue(p_res["is_contextual_followup"])
        self.assertEqual(p_res["resolved_domain"], "career")
        # Timing reference
        t_res = resolve_followup_context("What about that dasha?", "other", hist_career)
        self.assertTrue(t_res["is_contextual_followup"])
        self.assertEqual(t_res["resolved_domain"], "career")
        # Ambiguous short follow-up
        a_res = resolve_followup_context("Why is that?", "other", hist_career)
        self.assertTrue(a_res["is_contextual_followup"])
        self.assertEqual(a_res["resolved_domain"], "career")
        # Genuine topic change -> do NOT inherit career
        new_res = resolve_followup_context("When will I get married?", "marriage", hist_career)
        self.assertFalse(new_res["is_contextual_followup"])
        self.assertEqual(new_res["resolved_domain"], "marriage")

    def test_direct_next_antardasha_returns_next_period(self) -> None:
        r231 = self.sample["P50_EX_0231"]
        bp = self.charts[r231["chart_id"]]["birth_profile"]
        cache = PersistentAPICache(str(CACHE_50))
        rec = asyncio.run(
            generate_master_example(
                example_id="TEST_0231",
                chart_id=r231["chart_id"],
                birth_profile=bp,
                question_record={"question_id": "Q0928", "question": r231["question"]["text"], "domain": "dasha"},
                api_cache=cache,
                chart_fetcher=_forbid_api,
                dasha_fetcher=_forbid_api,
                force_deterministic=True,
            )
        )
        self.assertEqual(rec["provenance"]["response_source"], "DIRECT")
        self.assertIn("next sub-period", rec["response"].lower())
        self.assertTrue(rec["quality_control"]["semantic_grounding_status"] == "PASS")

    def test_verdict_scope_finance_not_overwritten_by_career(self) -> None:
        r103 = self.sample["P50_EX_0103"]
        bp = self.charts[r103["chart_id"]]["birth_profile"]
        cache = PersistentAPICache(str(CACHE_50))
        rec = asyncio.run(
            generate_master_example(
                example_id="TEST_0103",
                chart_id=r103["chart_id"],
                birth_profile=bp,
                question_record={"question_id": "Q0623", "question": r103["question"]["text"], "domain": "finance"},
                api_cache=cache,
                chart_fetcher=_forbid_api,
                dasha_fetcher=_forbid_api,
                force_deterministic=True,
            )
        )
        ap = rec["answer_plan"]
        self.assertEqual(ap["primary_domain_verdict"], "challenging")
        self.assertEqual(rec["reasoning_context"]["verdict"], "challenging")
        self.assertIn("career", ap["secondary_domain_verdicts"])
        self.assertIsNone(ap["combined_multi_domain_verdict"])

    def test_verdict_explanation_prioritizes_directional_cause(self) -> None:
        r164 = self.sample["P50_EX_0164"]
        explain_ev = [
            er for er in r164["reasoning_context"]["evaluated_rules"]
            if er.get("rule_id") == "MARRIAGE_KARAKA_DIGNITY"
        ]
        summary = _summarize_explain_factors(explain_ev)
        self.assertIn("Jupiter in Libra (enemy sign)", summary)
        self.assertNotIn("Venus in Taurus", summary)

    def test_intent_specific_practical_guidance_and_unsupported_death_refusal(self) -> None:
        g_rec = _select_intent_practical_guidance("why am i not getting recognition at work?", "career")
        self.assertIn("performance feedback", g_rec.lower())
        self.assertNotIn("job-search", g_rec.lower())

        g_sal = _select_intent_practical_guidance("will i get a salary hike this year?", "finance")
        self.assertIn("compensation", g_sal.lower())
        self.assertNotIn("repayment", g_sal.lower())

        g_buy = _select_intent_practical_guidance("should i wait before making a big purchase", "finance")
        self.assertIn("affordability", g_buy.lower())

        r106 = self.sample["P50_EX_0106"]
        bp = self.charts[r106["chart_id"]]["birth_profile"]
        cache = PersistentAPICache(str(CACHE_50))
        rec = asyncio.run(
            generate_master_example(
                example_id="TEST_0106",
                chart_id=r106["chart_id"],
                birth_profile=bp,
                question_record={"question_id": "Q1376", "question": r106["question"]["text"], "domain": "out_of_scope"},
                api_cache=cache,
                chart_fetcher=_forbid_api,
                dasha_fetcher=_forbid_api,
                force_deterministic=True,
            )
        )
        self.assertIn("death", rec["response"].lower())

    def test_validator_catches_phase10_defects(self) -> None:
        r15 = self.sample["PILOT_EX_0015"]
        ok, reasons, qc = validate_teacher_response_detailed(
            response_text="Your disturbed sleep is caused by Mars and cannot be diagnosed without transit data.",
            chart_facts=r15["chart_facts"],
            verdict="unavailable",
            citations=[],
            fired_rules=[],
            question_domain="health",
            question_text=r15["question"]["text"],
        )
        self.assertFalse(ok)
        self.assertEqual(qc["semantic_grounding_status"], "FAIL")

        r100 = self.sample["P50_EX_0100"]
        ok2, _, qc2 = validate_teacher_response_detailed(
            response_text="Preparing for a government job is favored based on your 10th house.",
            chart_facts=r100["chart_facts"],
            verdict="favorable",
            citations=r100["citations"],
            fired_rules=r100["reasoning_context"]["fired_rules"],
            question_domain="career",
            question_text=r100["question"]["text"],
        )
        self.assertFalse(ok2)
        self.assertEqual(qc2["semantic_grounding_status"], "FAIL")

        r65 = self.sample["PILOT_EX_0065"]
        ok3, _, qc3 = validate_teacher_response_detailed(
            response_text="Saturn in the 12th house drives impulsive spending.",
            chart_facts=r65["chart_facts"],
            verdict="challenging",
            citations=r65["citations"],
            fired_rules=r65["reasoning_context"]["fired_rules"],
            question_domain="finance",
            question_text=r65["question"]["text"],
        )
        self.assertTrue(ok3)
        self.assertEqual(qc3["semantic_grounding_status"], "NEEDS_REVIEW")

    def test_phase10_2_five_targeted_deterministic_records(self) -> None:
        v4_rows = self.sample
        cache_10 = PersistentAPICache(str(CACHE_10))
        cache_50 = PersistentAPICache(str(CACHE_50))

        def _run_det(eid: str):
            r = v4_rows[eid]
            c = cache_10 if r["chart_id"].startswith("PILOT_") else cache_50
            return asyncio.run(
                generate_master_example(
                    example_id=eid,
                    chart_id=r["chart_id"],
                    birth_profile=self.charts[r["chart_id"]]["birth_profile"],
                    question_record={"question_id": r["question_id"], "question": r["question"]["text"], "domain": r["question"]["domain"]},
                    api_cache=c,
                    conversation_history=(r.get("user_context") or {}).get("conversation_history") or [],
                    chart_fetcher=_forbid_api,
                    dasha_fetcher=_forbid_api,
                    force_deterministic=True,
                )
            )

        r120 = _run_det("P50_EX_0120")
        self.assertEqual(r120["reasoning_context"]["verdict"], "favorable")
        self.assertEqual(r120["answer_plan"]["dasha_outcome_verdict"], "unavailable")
        self.assertIn("outstanding payments", r120["response"].lower())

        r100 = _run_det("P50_EX_0100")
        self.assertNotIn("government job is favored", r100["response"].lower())
        self.assertIn("cannot determine whether a government job or private-sector role", r100["response"].lower())

        r003 = _run_det("PILOT_EX_0003")
        self.assertIn("six months is unavailable", r003["response"].lower())
        self.assertEqual(r003["answer_plan"]["event_timing_verdict"], "unavailable")

        r013 = _run_det("PILOT_EX_0013")
        self.assertNotIn("should wait", r013["response"].lower())
        self.assertIn("emergency savings", r013["response"].lower())

        r187 = _run_det("P50_EX_0187")
        self.assertEqual(r187["question"]["domain"], "health")
        self.assertIn("cannot diagnose medical conditions", r187["response"].lower())

    def test_batch1_direct_routing_and_rule_based_fixes(self) -> None:
        # B1_EX_0764, B1_EX_0790, B1_EX_0404 must NOT route to DIRECT
        self.assertFalse(is_direct_fact_query("Kya mujhe job chhod deni chahiye current dasha mein? Umeed hai kundli bhi yahi kahe."))
        self.assertFalse(is_direct_fact_query("Respected sir, what does my chart say about my professional life during my current dasha? Please advise."))
        self.assertFalse(is_direct_fact_query("Pichle saal se sab kuch ulta-pulta lag raha hai. Kya mujhe agli dasha ka wait karna chahiye? Dhanyavaad."))
        # Genuine factual lookup still routes to DIRECT
        self.assertTrue(is_direct_fact_query("What is my current mahadasha?"))

        b1_rows = self.sample
        b1_charts = self.charts
        cache_b1 = PersistentAPICache(str(ROOT / "dataset" / "cache" / "batch1_api_cache.sqlite"))

        # B1_EX_0441 ("Kya mera Saturn ast hai?") -> DIRECT combustion lookup
        r441 = b1_rows["B1_EX_0441"]
        res441 = asyncio.run(generate_master_example(
            example_id="TEST_B1_0441",
            chart_id=r441["chart_id"],
            birth_profile=b1_charts[r441["chart_id"]]["birth_profile"],
            question_record={"question_id": r441["question_id"], "question": r441["question"]["text"], "domain": "fact"},
            api_cache=cache_b1,
            chart_fetcher=_forbid_api,
            dasha_fetcher=_forbid_api,
            force_deterministic=True,
        ))
        self.assertEqual(res441["provenance"]["response_source"], "DIRECT")
        self.assertIn("combustion orb calculation is unavailable", res441["response"].lower())
        self.assertNotIn("a unavailable", res441["response"].lower())

        # B1_EX_0406 -> no contradictory 'unavailable, though natal strength alone'
        r406 = b1_rows["B1_EX_0406"]
        res406 = asyncio.run(generate_master_example(
            example_id="TEST_B1_0406",
            chart_id=r406["chart_id"],
            birth_profile=b1_charts[r406["chart_id"]]["birth_profile"],
            question_record={"question_id": r406["question_id"], "question": r406["question"]["text"], "domain": "career"},
            api_cache=cache_b1,
            chart_fetcher=_forbid_api,
            dasha_fetcher=_forbid_api,
            force_deterministic=True,
        ))
        self.assertIn("10th house", res406["response"].lower())
        self.assertNotIn("natal strength alone", res406["response"].lower())


if __name__ == "__main__":
    unittest.main()
