"""
Offline Unknown-Birth-Time Unit Tests (tests/test_unknown_birth_time_offline.py)
------------------------------------------------------------------------------
Tests all 14 unknown-birth-time scenarios using mocked/cached responses ONLY.
Zero external API calls, zero local ephemeris/Swiss Ephemeris/Dasha fallback.
"""

import json
import tempfile
import unittest
from pathlib import Path

from backend.dataset.api_cache import (
    PersistentAPICache,
    StrictAPICalculationError,
    fetch_strict_api_chart_and_dasha,
)
from backend.reasoning.question_bank import check_chart_filter, classify_eight_question_type
from backend.reasoning.verdict_aggregator import aggregate_evidence_and_verdict


class UnknownBirthTimeOfflineTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cache = PersistentAPICache(db_path=str(Path(self.tmpdir.name) / "test_cache.sqlite"))

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_birth_time_null_blocked(self):
        with self.assertRaises(StrictAPICalculationError):
            fetch_strict_api_chart_and_dasha(
                cache=self.cache,
                year=1995, month=6, day=15,
                birth_time_known=True, hour=None, minute=None,
                latitude=28.6139, longitude=77.2090, timezone_offset=5.5,
            )

    def test_02_birth_time_known_false_blocked(self):
        with self.assertRaises(StrictAPICalculationError):
            fetch_strict_api_chart_and_dasha(
                cache=self.cache,
                year=1995, month=6, day=15,
                birth_time_known=False, hour=12, minute=0,
                latitude=28.6139, longitude=77.2090, timezone_offset=5.5,
            )

    def test_03_missing_hour_or_minute_blocked(self):
        with self.assertRaises(StrictAPICalculationError):
            fetch_strict_api_chart_and_dasha(
                cache=self.cache,
                year=1995, month=6, day=15,
                birth_time_known=True, hour=10, minute=None,
                latitude=28.6139, longitude=77.2090, timezone_offset=5.5,
            )

    def test_04_explicit_midnight_remains_valid_known_time(self):
        called = {"chart": 0, "dasha": 0}

        def mock_chart(req):
            called["chart"] += 1
            self.assertEqual(req.hour, 0)
            self.assertEqual(req.minute, 0)
            return {
                "statusCode": 200,
                "output": {
                    "Ascendant": {"zodiac_sign_name": "Aries", "fullDegree": 10.0},
                    "Sun": {"zodiac_sign_name": "Gemini", "fullDegree": 60.0},
                    "Moon": {"zodiac_sign_name": "Leo", "fullDegree": 135.0},
                },
            }

        def mock_dasha(req):
            called["dasha"] += 1
            return {"statusCode": 200, "output": {"current_mahadasha": "Venus", "current_antardasha": "Sun"}}

        nc, nd, _ = fetch_strict_api_chart_and_dasha(
            cache=self.cache,
            year=1995, month=6, day=15,
            birth_time_known=True, hour=0, minute=0,
            latitude=28.6139, longitude=77.2090, timezone_offset=5.5,
            reference_datetime="2026-10-15T00:00:00+00:00",
            chart_fetcher=mock_chart,
            dasha_fetcher=mock_dasha,
        )
        self.assertEqual(called["chart"], 1)
        self.assertTrue(nc["birth_time_known"])
        self.assertEqual(nc["ascendant"]["rashi"], "Aries")

    def test_05_moon_rashi_changes_during_birth_date(self):
        cf = {"requires_birth_time": False, "requires_reliable_moon_sign": True}
        ok, missing = check_chart_filter(cf, {"birth_time_known": False, "moon_sign_uncertain": True})
        self.assertFalse(ok)
        self.assertIn("moon_sign_uncertain=true", missing)

    def test_06_nakshatra_changes_during_birth_date(self):
        cf = {"requires_birth_time": False, "requires_reliable_moon_longitude": True}
        ok, missing = check_chart_filter(cf, {"birth_time_known": False, "nakshatra_uncertain": True})
        self.assertFalse(ok)
        self.assertIn("moon_longitude_uncertain=true", missing)

    def test_07_pada_changes_during_birth_date(self):
        # Pada uncertainty propagates through moon_longitude_uncertain when nakshatra_uncertain=True
        cf = {"requires_birth_time": False, "requires_reliable_moon_longitude": True}
        ok, missing = check_chart_filter(cf, {"birth_time_known": False, "nakshatra_uncertain": True, "pada_uncertain": True})
        self.assertFalse(ok)

    def test_08_dasha_balance_uncertainty(self):
        cf = {"requires_birth_time": False, "requires_reliable_dasha": True}
        ok, missing = check_chart_filter(cf, {"birth_time_known": False, "dasha_uncertain": True, "mahadasha": "Moon"})
        self.assertFalse(ok)
        self.assertIn("dasha_uncertain_or_missing=true", missing)

    def test_09_api_rejects_missing_birth_time(self):
        def failing_chart(req):
            raise ValueError("FreeAstrologyAPI requires hours and minutes")

        with self.assertRaises(StrictAPICalculationError):
            fetch_strict_api_chart_and_dasha(
                cache=self.cache,
                year=1995, month=6, day=15,
                birth_time_known=False, hour=None, minute=None,
                latitude=28.6139, longitude=77.2090, timezone_offset=5.5,
                chart_fetcher=failing_chart,
            )

    def test_10_api_returns_error_no_local_fallback(self):
        def err_chart(req):
            raise RuntimeError("502 Bad Gateway")

        with self.assertRaises(StrictAPICalculationError):
            fetch_strict_api_chart_and_dasha(
                cache=self.cache,
                year=1995, month=6, day=15,
                birth_time_known=True, hour=10, minute=30,
                latitude=28.6139, longitude=77.2090, timezone_offset=5.5,
                max_retries=1,
                chart_fetcher=err_chart,
            )

    def test_11_cached_response_with_time_dependent_fields_blocked_when_unknown(self):
        # Even if chart_facts contains houses/lagna, birth_time_known=False blocks time-dependent queries
        _, q_type, cf = classify_eight_question_type("When will I get married?", detected_domain="marriage")
        ok, missing = check_chart_filter(cf, {"birth_time_known": False, "lagna": {"rashi": "Aries"}})
        self.assertFalse(ok)
        self.assertIn("birth_time_known=false", missing)

    def test_12_user_requests_lagna_without_birth_time(self):
        cf = {"requires_birth_time": True}
        ok, missing = check_chart_filter(cf, {"birth_time_known": False})
        res = aggregate_evidence_and_verdict(
            question_type="career",
            domain="fact",
            chart_facts={"birth_time_known": False},
            chart_filter_ok=ok,
            missing_reasons=missing,
        )
        self.assertEqual(res["verdict"], "unavailable")
        self.assertEqual(res["fired_rules"], [])

    def test_13_user_requests_house_interpretation_without_birth_time(self):
        _, q_type, cf = classify_eight_question_type("How is my 10th house for career?", detected_domain="career")
        ok, missing = check_chart_filter(cf, {"birth_time_known": False})
        res = aggregate_evidence_and_verdict(
            question_type=q_type,
            domain="career",
            chart_facts={"birth_time_known": False},
            chart_filter_ok=ok,
            missing_reasons=missing,
        )
        self.assertFalse(ok)
        self.assertEqual(res["verdict"], "unavailable")

    def test_14_user_requests_exact_event_timing_without_birth_time(self):
        _, q_type, cf = classify_eight_question_type("When will I get a job switch this year?", detected_domain="career")
        ok, missing = check_chart_filter(cf, {"birth_time_known": False, "dasha_uncertain": True})
        res = aggregate_evidence_and_verdict(
            question_type=q_type,
            domain="career",
            chart_facts={"birth_time_known": False, "dasha_uncertain": True},
            chart_filter_ok=ok,
            missing_reasons=missing,
        )
        self.assertFalse(ok)
        self.assertEqual(res["verdict"], "unavailable")


if __name__ == "__main__":
    unittest.main()
