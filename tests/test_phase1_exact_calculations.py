"""
Phase 1 Automated Exact Astrology Calculation & Regression Tests
(tests/test_phase1_exact_calculations.py)
"""

import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from backend.astrology.transit import add_transit_houses, calculate_transit_planets
from backend.dasha_calculator import calculate_offline_dasha_hierarchy, calculate_strict_vimshottari_dasha
from backend.dataset.chart_adapter import calculate_stage_b_enriched_chart
from backend.ephemeris import (
    StrictEphemerisError,
    calculate_strict_full_chart,
    derive_longitude_features,
    local_to_utc_julian_day,
)
from backend.normalize import normalize_api_response


class Phase1ExactCalculationTests(unittest.TestCase):
    def test_01_longitude_and_boundary_derivations(self):
        # 0.0 -> Aries, 0 deg, Ashwini, Pada 1, Aries Navamsa
        f0 = derive_longitude_features(0.0)
        self.assertEqual(f0["rashi"], "Aries")
        self.assertEqual(f0["degree_in_rashi"], 0.0)
        self.assertEqual(f0["nakshatra"], "Ashwini")
        self.assertEqual(f0["nakshatra_lord"], "Ketu")
        self.assertEqual(f0["pada"], 1)
        self.assertEqual(f0["navamsa_sign"], "Aries")

        # 360.0 wraps to 0.0
        f360 = derive_longitude_features(360.0)
        self.assertEqual(f360["longitude"], 0.0)
        self.assertEqual(f360["rashi"], "Aries")

        # 3°20' boundary -> Pada 2, Taurus Navamsa
        f_pada2 = derive_longitude_features(3.3334)
        self.assertEqual(f_pada2["pada"], 2)
        self.assertEqual(f_pada2["navamsa_sign"], "Taurus")

        # 29.9999 -> Aries, Revati? Wait: 29.99 is Krittika Pada 1 (26°40'..30°00'), Sagittarius Navamsa
        f_end = derive_longitude_features(29.9999)
        self.assertEqual(f_end["rashi"], "Aries")
        self.assertEqual(f_end["nakshatra"], "Krittika")
        self.assertEqual(f_end["pada"], 1)
        self.assertEqual(f_end["navamsa_sign"], "Sagittarius")

    def test_02_strict_full_chart_known_time_and_rahu_ketu(self):
        chart = calculate_strict_full_chart(
            year=1998, month=8, day=14, birth_time_known=True, hour=14.5,
            latitude=19.0760, longitude=72.8777, timezone_offset=5.5,
        )
        self.assertTrue(chart["birth_time_known"])
        self.assertIsNotNone(chart["ascendant"]["rashi"])
        self.assertEqual(len(chart["houses"]), 12)
        self.assertEqual(len(chart["planets"]), 9)

        rahu_lon = chart["planets"]["Rahu"]["longitude"]
        ketu_lon = chart["planets"]["Ketu"]["longitude"]
        self.assertAlmostEqual((rahu_lon + 180.0) % 360.0, ketu_lon, places=6)

        for pname, p in chart["planets"].items():
            self.assertGreaterEqual(p["longitude"], 0.0)
            self.assertLess(p["longitude"], 360.0)
            self.assertIsNotNone(p["rashi_lord"])
            self.assertIsNotNone(p["dignity"])
            self.assertIsNotNone(p["navamsa_sign"])
            self.assertIsNone(p["combust"])  # Unsupported combustion must remain None
            self.assertIsInstance(p["house_lordships"], list)

    def test_03_strict_mode_never_uses_approximate_fallback(self):
        with (
            patch("backend.ephemeris.HAS_SWISSEPH", False),
            patch("backend.ephemeris._approximate_planetary_signs", side_effect=AssertionError("Fallback must NOT be called")),
        ):
            with self.assertRaises(StrictEphemerisError):
                calculate_strict_full_chart(
                    year=1998, month=8, day=14, birth_time_known=True, hour=14.5,
                    latitude=19.0760, longitude=72.8777, timezone_offset=5.5,
                )

    def test_04_dasha_chronology_reproducibility_and_no_hardcoded_defaults(self):
        ref_dt = datetime(2026, 10, 15, 0, 0, 0, tzinfo=timezone.utc)
        birth_dt = datetime(1998, 8, 14, 9, 0, 0, tzinfo=timezone.utc)

        # Strict mode rejects missing moon_longitude (never substitutes 45.0)
        with self.assertRaises(ValueError):
            calculate_offline_dasha_hierarchy(1998, 8, 14, 14.5, moon_longitude=None, reference_dt=ref_dt, strict=True)

        d1 = calculate_strict_vimshottari_dasha(birth_dt_utc=birth_dt, moon_longitude=15.0, reference_dt_utc=ref_dt)
        d2 = calculate_strict_vimshottari_dasha(birth_dt_utc=birth_dt, moon_longitude=15.0, reference_dt_utc=ref_dt)
        self.assertEqual(d1["active_mahadasha"], d2["active_mahadasha"])
        self.assertEqual(d1["active_antardasha"], d2["active_antardasha"])
        # Birth mahadasha (Venus at 15 deg Bharani) != active mahadasha 28 years later
        self.assertEqual(d1["birth_mahadasha"], "Venus")
        self.assertNotEqual(d1["active_mahadasha"], "Venus")
        self.assertNotEqual(d1["active_mahadasha_start"], "2024-01-01 00:00:00")
        self.assertEqual(len(d1["mahadasha_periods"]), 10)
        self.assertEqual(len(d1["antardasha_periods"]), 9)

    def test_05_exact_transit_not_midpoint_and_timezone_rollover(self):
        ref_dt = datetime(2026, 10, 15, 0, 0, 0, tzinfo=timezone.utc)
        tr = calculate_transit_planets(ref_dt, strict=True)
        sun_deg_in_rashi = tr["Sun"]["degree_in_rashi"]
        # Exact longitude must not be hardcoded midpoint 15.0
        self.assertNotAlmostEqual(sun_deg_in_rashi, 15.0, places=2)

        # Timezone rollover: 1998-08-14 02:00 IST (+5.5) -> 1998-08-13 20:30 UTC
        _, utc_dt = local_to_utc_julian_day(1998, 8, 14, 2.0, 5.5)
        self.assertEqual((utc_dt.year, utc_dt.month, utc_dt.day, utc_dt.hour), (1998, 8, 13, 20))

    def test_06_unknown_birth_time_uncertainty_and_canonical_normalize(self):
        chart_unk = calculate_strict_full_chart(
            year=1998, month=8, day=14, birth_time_known=False, hour=None,
            latitude=19.0760, longitude=72.8777, timezone_offset=5.5,
        )
        self.assertFalse(chart_unk["birth_time_known"])
        self.assertIsNone(chart_unk["birth_time"])
        self.assertIsNone(chart_unk["ascendant"])
        self.assertEqual(chart_unk["houses"], {})
        self.assertTrue(chart_unk["dasha_uncertain"])
        self.assertIsNone(chart_unk["planets"]["Moon"]["house"])

        # Transit houses must be None when birth_time_known=False
        tr = calculate_transit_planets(datetime(2026, 10, 15, tzinfo=timezone.utc), strict=True)
        tr_h = add_transit_houses(tr, chart_unk)
        self.assertIsNone(tr_h["Jupiter"]["transit_house"])

        # API normalization also produces canonical fields without guessing combust
        norm = normalize_api_response({
            "output": {
                "Ascendant": {"zodiac_sign_name": "Virgo", "fullDegree": 160.0},
                "Sun": {"zodiac_sign_name": "Cancer", "fullDegree": 117.5, "house_number": 11, "isRetro": "false"},
            }
        })
        self.assertEqual(norm["planets"]["Sun"]["navamsa_sign"], "Pisces")
        self.assertIsNone(norm["planets"]["Sun"]["combust"])
        self.assertFalse(norm["planets"]["Sun"]["retrograde"])

    def test_07_stage_b_enriched_smoke_pair(self):
        ref_dt = datetime(2026, 10, 15, 0, 0, 0, tzinfo=timezone.utc)
        res = calculate_stage_b_enriched_chart(
            year=1995, month=5, day=10, birth_time_known=True, hour=8.25,
            latitude=28.6139, longitude=77.2090, timezone_offset=5.5,
            reference_dt_utc=ref_dt,
        )
        self.assertIn("chart", res)
        self.assertIn("dasha", res)
        self.assertIn("transits", res)
        self.assertEqual(res["chart"]["calculation_context"]["ayanamsa"], "Lahiri")


if __name__ == "__main__":
    unittest.main(verbosity=2)
