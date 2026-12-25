"""
Classifier Regression Tests (tests/test_classifier_regression.py)
-----------------------------------------------------------------
Covers all 10 required regression categories for classify_eight_question_type
without hardcoding example IDs or full question strings.
"""

import unittest

from backend.reasoning.question_bank import classify_eight_question_type


class ClassifierRegressionTests(unittest.TestCase):
    def test_01_single_domain_career(self):
        _, qt, _ = classify_eight_question_type("fingers crossed - what should i focus on in my career", detected_domain="career")
        self.assertEqual(qt, "career")

    def test_02_single_domain_marriage(self):
        _, qt, _ = classify_eight_question_type("what does my chart say about my married life?", detected_domain="marriage")
        self.assertEqual(qt, "marriage")

    def test_03_single_domain_finance(self):
        _, qt, _ = classify_eight_question_type("will my financial condition improve in my current dasha?", detected_domain="finance")
        self.assertEqual(qt, "finance")

    def test_04_relationship_to_marriage_timing(self):
        _, qt, _ = classify_eight_question_type("scared - when will my relationship turn into marriage? is it possible this year?", detected_domain="marriage")
        self.assertEqual(qt, "marriage")

    def test_05_career_with_general_keywords(self):
        _, qt, _ = classify_eight_question_type("Should I stay in my job in my 10th house career path or switch?", detected_domain="career")
        self.assertEqual(qt, "career")

    def test_06_genuine_finance_and_property(self):
        _, qt, _ = classify_eight_question_type("I earn decent money but it disappears by month end. When will I be able to buy my own house?", detected_domain="finance")
        self.assertEqual(qt, "multi_domain")

    def test_07_genuine_career_and_marriage(self):
        _, qt, _ = classify_eight_question_type("How will my current Dasha affect both my career and marriage?")
        self.assertEqual(qt, "multi_domain")

    def test_08_dasha_concerning_specific_domain(self):
        _, qt, _ = classify_eight_question_type("Will my current Mahadasha support a job promotion?", detected_domain="career")
        self.assertEqual(qt, "career")

    def test_09_follow_up_context(self):
        _, qt, _ = classify_eight_question_type("Okay, what about my finances then?", detected_domain="follow_up")
        self.assertEqual(qt, "finance")

    def test_10_ambiguous_question_fallback(self):
        _, qt, _ = classify_eight_question_type("What practical first step should I take?")
        self.assertIn(qt, ("dasha_timing", "multi_domain", "career"))


if __name__ == "__main__":
    unittest.main()
