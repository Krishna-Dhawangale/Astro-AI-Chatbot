"""
Comprehensive Verification Suite for Phases 1–4 Dataset Pipeline
(tests/test_dataset_pipeline.py)
"""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from backend.database.models import BirthChart, DatasetExample, User
from backend.database.services import compute_profile_hash, validate_example_for_approval
from backend.dataset.collector import collect_chat_example, strip_think_tags
from backend.dataset.exporter import export_approved_dataset
from backend.dataset.splitter import (
    apply_chart_splits_to_examples,
    assign_chart_splits,
    verify_no_chart_leakage,
)
from backend.main import ChatRequest, _handle_chat


def _build_synthetic_cohort(n_charts: int, cohort: str, prefix: str, review_status: str = "approved"):
    charts = []
    examples = []
    for i in range(1, n_charts + 1):
        cid = f"{prefix}{i:04d}"
        charts.append({"chart_id": cid, "cohort": cohort, "split": "unassigned"})
        # 2 questions per chart to verify multi-question chart_id sharing
        examples.append({
            "example_id": f"ex_{prefix}_{i:04d}_1",
            "chart_id": cid,
            "question_id": "QB_MAR_001",
            "question_type": "marriage",
            "domain": "marriage",
            "user_question": "When will I get married?",
            "chart_facts": {"birth_time_known": True, "lagna": "Virgo", "7th_lord": "Jupiter in 12"},
            "fired_rules": ["MARRIAGE_7TH_LORD_PLACEMENT", "MARRIAGE_DASHA_ACTIVATION"],
            "citations": ["MARRIAGE_DASHA_ACTIVATION"],
            "verdict": "mixed",
            "rationale": {"supporting_evidence": ["MARRIAGE_DASHA_ACTIVATION"], "conflicting_evidence": ["MARRIAGE_7TH_LORD_PLACEMENT"]},
            "response": "Marriage timing looks more likely after the current Dasha shift.",
            "source": "synthetic_test",
            "cohort": cohort,
            "review_status": review_status,
        })
        examples.append({
            "example_id": f"ex_{prefix}_{i:04d}_2",
            "chart_id": cid,
            "question_id": "QB_CAR_001",
            "question_type": "career",
            "domain": "career",
            "user_question": "Will I get a job switch this year?",
            "chart_facts": {"birth_time_known": True, "lagna": "Virgo", "10th_lord": "Mercury in 9"},
            "fired_rules": ["CAREER_10TH_LORD_PLACEMENT"],
            "citations": ["CAREER_10TH_LORD_PLACEMENT"],
            "verdict": "favorable",
            "rationale": {"supporting_evidence": ["CAREER_10TH_LORD_PLACEMENT"], "conflicting_evidence": []},
            "response": "Yes, your 10th lord placement supports career progression this year.",
            "source": "synthetic_test",
            "cohort": cohort,
            "review_status": review_status,
        })
    return charts, examples


class DatasetPipelineTests(unittest.TestCase):
    def test_01_benchmark_500_and_larger_dataset_no_cap(self):
        # 500-chart benchmark -> 450 train / 50 val
        charts_500, ex_500 = _build_synthetic_cohort(500, "benchmark_500", "C")
        splits_500 = assign_chart_splits(charts_500, train_ratio=0.9, seed=42)
        assigned_500 = apply_chart_splits_to_examples(ex_500, splits_500)

        train_c = {c for c, s in splits_500.items() if s == "train"}
        val_c = {c for c, s in splits_500.items() if s == "val"}
        self.assertEqual(len(train_c), 450)
        self.assertEqual(len(val_c), 50)
        clean, overlap = verify_no_chart_leakage(assigned_500)
        self.assertTrue(clean and not overlap)

        # Expanded dataset (e.g., 650 total charts = 500 benchmark + 150 expanded_curated)
        # Must NOT impose a 500-chart cap and must preserve benchmark_500 splits!
        preserved_500 = [{"chart_id": c["chart_id"], "cohort": "benchmark_500", "split": splits_500[c["chart_id"]]} for c in charts_500]
        charts_exp, ex_exp = _build_synthetic_cohort(150, "expanded_curated", "CE")
        combined_charts = preserved_500 + charts_exp
        combined_splits = assign_chart_splits(combined_charts, train_ratio=0.8, seed=99, preserve_benchmark=True)
        for c in preserved_500:
            self.assertEqual(combined_splits[c["chart_id"]], splits_500[c["chart_id"]])

        all_assigned = apply_chart_splits_to_examples(ex_500 + ex_exp, combined_splits)
        self.assertEqual(len(all_assigned), 1300)  # 650 charts * 2 questions
        clean_all, overlap_all = verify_no_chart_leakage(all_assigned)
        self.assertTrue(clean_all and not overlap_all)

    def test_02_multiple_questions_sharing_one_chart_and_live_unassigned(self):
        charts = [
            {"chart_id": "C001", "cohort": "expanded_curated", "split": "unassigned"},
            {"chart_id": "C_LIVE_1", "cohort": "live_user", "split": "unassigned"},
        ]
        splits = assign_chart_splits(charts, train_ratio=0.5, allow_live_assignment=False)
        self.assertIn(splits["C001"], ("train", "val"))
        self.assertEqual(splits["C_LIVE_1"], "unassigned")

        ex_rows = [
            {"example_id": "ex_1", "chart_id": "C001", "question_type": "marriage"},
            {"example_id": "ex_2", "chart_id": "C001", "question_type": "career"},
        ]
        mapped = apply_chart_splits_to_examples(ex_rows, splits)
        self.assertEqual(mapped[0]["split"], mapped[1]["split"])

    def test_03_approval_rejection_and_pii_removal(self):
        p_hash = compute_profile_hash(1998, 8, 14, True, 14.5, 19.076, 72.877)
        chart = BirthChart(chart_id="C001", profile_hash=p_hash, birth_time_known=True, chart_facts={"lagna": "Virgo"})
        user = User(name="Aarav Sharma", email="aarav@example.com")

        ex_pii = DatasetExample(
            example_id="ex_bad", chart_id="C001", question_type="career",
            user_question="Will Aarav Sharma get promoted? Email aarav@example.com",
            chart_facts={"lagna": "Virgo"},
            fired_rules=["CAREER_10TH_LORD_PLACEMENT"],
            citations=["CAREER_10TH_LORD_PLACEMENT"],
            verdict="favorable",
            response="<think>secret</think>Yes, promotion looks likely.",
        )
        ok, reasons = validate_example_for_approval(ex_pii, chart, linked_user=user)
        self.assertFalse(ok)
        self.assertGreaterEqual(len(reasons), 3)

        # Exporter must only export approved rows and scrub PII & <think>
        rows = [
            {
                "example_id": "ex_app_1", "chart_id": "C001", "question_type": "career",
                "user_question": "Will I switch jobs?", "chart_facts": {"lagna": "Virgo", "name": "Aarav Sharma"},
                "fired_rules": ["CAREER_10TH_LORD_PLACEMENT"], "citations": ["CAREER_10TH_LORD_PLACEMENT"],
                "verdict": "favorable", "response": "<think>internal</think>Job growth is supported by your 10th lord.",
                "review_status": "approved", "split": "train", "cohort": "expanded_curated",
                "user_id": "u_secret", "email": "aarav@example.com",
            },
            {
                "example_id": "ex_pend_1", "chart_id": "C002", "question_type": "marriage",
                "user_question": "When marriage?", "chart_facts": {}, "fired_rules": [], "citations": [],
                "verdict": "unavailable", "response": "Pending review.", "review_status": "pending", "split": "val",
                "cohort": "live_user",
            },
            {
                "example_id": "ex_rej_1", "chart_id": "C003", "question_type": "finance",
                "user_question": "Money?", "chart_facts": {}, "fired_rules": [], "citations": [],
                "verdict": "unavailable", "response": "Rejected.", "review_status": "rejected", "split": "val",
                "cohort": "live_user",
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            res = export_approved_dataset(
                rows, output_dir=tmpdir, dataset_version="expanded_v1", pii_terms=["Aarav Sharma"]
            )
            meta = res["meta"]
            self.assertEqual(meta["total_examples_exported"], 1)
            self.assertEqual(meta["review_status_counts"], {"approved": 1, "pending": 1, "rejected": 1})

            master_lines = Path(res["files"]["master_dataset"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(master_lines), 1)
            exported_row = json.loads(master_lines[0])
            self.assertNotIn("user_id", exported_row)
            self.assertNotIn("email", exported_row)
            self.assertNotIn("name", exported_row["chart_facts"])
            self.assertNotIn("<think>", exported_row["response"])
            self.assertEqual(exported_row["response"], "Job growth is supported by your 10th lord.")

    def test_04_export_full_500_plus_expanded_counts(self):
        charts_500, ex_500 = _build_synthetic_cohort(500, "benchmark_500", "B")
        splits_500 = assign_chart_splits(charts_500, train_ratio=0.9, seed=42)
        charts_exp, ex_exp = _build_synthetic_cohort(50, "expanded_curated", "E")
        splits_exp = assign_chart_splits(charts_exp, train_ratio=0.8, seed=7)

        all_ex = apply_chart_splits_to_examples(ex_500, splits_500) + apply_chart_splits_to_examples(ex_exp, splits_exp)
        with tempfile.TemporaryDirectory() as tmpdir:
            res = export_approved_dataset(all_ex, output_dir=tmpdir, dataset_version="v2_expanded")
            meta = res["meta"]
            self.assertEqual(meta["total_charts"], 550)
            self.assertEqual(meta["total_examples_exported"], 1100)
            self.assertEqual(meta["cohort_example_counts"]["benchmark_500"], 1000)
            self.assertEqual(meta["cohort_example_counts"]["expanded_curated"], 100)

    def test_05_collector_failure_does_not_break_chat(self):
        # Direct collector unit test: DB failure returns None instead of raising
        async def _test_collector():
            with patch("backend.dataset.collector.AsyncSessionLocal", side_effect=RuntimeError("DB down")):
                res = await collect_chat_example(
                    birth_year=1998, birth_month=8, birth_day=14,
                    birth_time_known=True, birth_hour=14.5,
                    latitude=19.076, longitude=72.877, timezone_offset=5.5,
                    chart_facts={"birth_time_known": True},
                    user_question="When will I get married?",
                    response_text="Test response.",
                )
                self.assertIsNone(res)

        asyncio.run(_test_collector())

        # End-to-end _handle_chat with collector raising an exception -> /chat still returns 200 OK
        async def _test_chat_resilience():
            req = ChatRequest(
                user_id="resilience_user",
                query="Meri shaadi kab hogi?",
                birth_year=1998, birth_month=8, birth_day=14,
            )
            with (
                patch("backend.main.get_user_birth_details_from_db", return_value=None),
                patch("backend.main.log_chat_interaction", new=AsyncMock(return_value=None)),
                patch("backend.dataset.collector.collect_chat_example", side_effect=RuntimeError("Simulated collector crash")),
            ):
                resp = await _handle_chat(req)
                self.assertEqual(resp.status_code, 200)
                body = json.loads(resp.body)
                self.assertEqual(body["verdict"], "unavailable")
                self.assertFalse(body["birth_time_known"])

        asyncio.run(_test_chat_resilience())


if __name__ == "__main__":
    unittest.main(verbosity=2)
