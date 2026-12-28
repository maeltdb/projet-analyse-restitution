import unittest

import pandas as pd

from src.cleaning.ckd import apply_ckd_plausibility, normalize_ckd_values


class NormalizeCkdValuesTests(unittest.TestCase):
    def test_normalizes_text_and_coerces_numeric_columns(self) -> None:
        source = pd.DataFrame(
            {
                " Age ": [" 54\t", "?"],
                "SG": [1.01, 1.025],
                "al": [2.0, 0.0],
                "HTN": [" YES ", " no\t"],
                "classification": [" CKD ", " notckd"],
            }
        )

        cleaned, coerced = normalize_ckd_values(source)

        self.assertEqual(cleaned["age"].iloc[0], 54)
        self.assertTrue(pd.isna(cleaned["age"].iloc[1]))
        self.assertEqual(cleaned["sg"].tolist(), ["1.010", "1.025"])
        self.assertEqual(cleaned["al"].tolist(), ["2", "0"])
        self.assertEqual(cleaned["htn"].tolist(), ["yes", "no"])
        self.assertEqual(cleaned["classification"].tolist(), ["ckd", "notckd"])
        self.assertEqual(coerced, {"age": 0})

    def test_counts_unparseable_numeric_values(self) -> None:
        source = pd.DataFrame({"bgr": ["120", "inconnu", "?"]})

        cleaned, coerced = normalize_ckd_values(source)

        self.assertEqual(coerced, {"bgr": 1})
        self.assertTrue(pd.isna(cleaned["bgr"].iloc[1]))
        self.assertTrue(pd.isna(cleaned["bgr"].iloc[2]))

    def test_rejects_columns_that_collide_after_normalization(self) -> None:
        source = pd.DataFrame([["a", "b"]], columns=["Age", " age "])

        with self.assertRaisesRegex(ValueError, "Colonnes dupliquées"):
            normalize_ckd_values(source)


class ApplyCkdPlausibilityTests(unittest.TestCase):
    def test_bp_uses_broad_inclusive_bounds(self) -> None:
        source = pd.DataFrame({"bp": [29, 30, 250, 251]})

        cleaned, counts = apply_ckd_plausibility(source)

        self.assertTrue(pd.isna(cleaned["bp"].iloc[0]))
        self.assertEqual(cleaned["bp"].iloc[1], 30)
        self.assertEqual(cleaned["bp"].iloc[2], 250)
        self.assertTrue(pd.isna(cleaned["bp"].iloc[3]))
        self.assertEqual(counts, {"bp": 2})

    def test_replaces_and_counts_impossible_values_without_systolic_bp_rule(
        self,
    ) -> None:
        source = pd.DataFrame(
            {
                "age": [54, 121],
                "bp": [60, 260],
                "sg": [1.020, 1.040],
                "al": [2.0, 1.5],
                "bgr": [120, 0],
                "id": [0, 1],
            }
        )

        normalized, _ = normalize_ckd_values(source)
        cleaned, counts = apply_ckd_plausibility(normalized)

        self.assertEqual(cleaned["bp"].iloc[0], 60)
        self.assertTrue(pd.isna(cleaned["bp"].iloc[1]))
        self.assertTrue(pd.isna(cleaned["age"].iloc[1]))
        self.assertTrue(pd.isna(cleaned["sg"].iloc[1]))
        self.assertTrue(pd.isna(cleaned["al"].iloc[1]))
        self.assertTrue(pd.isna(cleaned["bgr"].iloc[1]))
        self.assertEqual(cleaned["id"].tolist(), [0, 1])
        self.assertEqual(
            counts,
            {
                "age": 1,
                "bp": 1,
                "bgr": 1,
                "sg": 1,
                "al": 1,
            },
        )

    def test_leaves_missing_values_unmodified_and_counts_only_invalid_values(
        self,
    ) -> None:
        source = pd.DataFrame({"bp": [None, 30, 200], "bgr": [None, 70, 0]})

        cleaned, counts = apply_ckd_plausibility(source)

        self.assertTrue(pd.isna(cleaned["bp"].iloc[0]))
        self.assertEqual(cleaned["bp"].iloc[1:].tolist(), [30, 200])
        self.assertEqual(counts, {"bp": 0, "bgr": 1})


if __name__ == "__main__":
    unittest.main()
