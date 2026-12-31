import unittest

import pandas as pd

from src.cleaning.outliers import review_iqr_outliers


class ReviewIqrOutliersTests(unittest.TestCase):
    def test_records_default_keep_decision_and_justification(self) -> None:
        source = pd.DataFrame({"bgr": [1, 2, 3, 4, 100]})

        cleaned, report = review_iqr_outliers(source, columns=("bgr",))

        self.assertEqual(cleaned["bgr"].tolist(), source["bgr"].tolist())
        self.assertEqual(report["value"].tolist(), [100])
        self.assertEqual(report["decision"].tolist(), ["kept"])
        self.assertIn("conservée", report["justification"].iloc[0])

    def test_can_replace_flagged_values_with_nan(self) -> None:
        source = pd.DataFrame({"bgr": [1, 2, 3, 4, 100]})

        cleaned, report = review_iqr_outliers(
            source,
            columns=("bgr",),
            actions={"bgr": "nan"},
            reasons={"bgr": "erreur de mesure confirmée"},
        )

        self.assertTrue(pd.isna(cleaned["bgr"].iloc[-1]))
        self.assertEqual(report["decision"].tolist(), ["set_to_nan"])
        self.assertIn("erreur de mesure confirmée", report["justification"].iloc[0])

    def test_requires_a_reason_before_replacing_outliers(self) -> None:
        source = pd.DataFrame({"bgr": [1, 2, 3, 4, 100]})

        with self.assertRaisesRegex(ValueError, "justification non vide"):
            review_iqr_outliers(source, columns=("bgr",), actions={"bgr": "nan"})

    def test_validation_uses_training_quartiles(self) -> None:
        training = pd.DataFrame({"bgr": [1, 2, 3, 4, 5]})
        validation = pd.DataFrame({"bgr": [100]})

        cleaned, report = review_iqr_outliers(validation, reference=training)

        self.assertEqual(cleaned["bgr"].iloc[0], 100)
        self.assertEqual(report["decision"].tolist(), ["kept"])
        self.assertEqual(report["upper_bound"].iloc[0], 7.0)

    def test_rejects_non_numeric_columns_and_invalid_actions(self) -> None:
        with self.assertRaisesRegex(ValueError, "non numériques"):
            review_iqr_outliers(pd.DataFrame({"age": ["unknown"]}), columns=("age",))

        with self.assertRaisesRegex(ValueError, "Actions IQR invalides"):
            review_iqr_outliers(
                pd.DataFrame({"age": [1, 2, 3]}),
                columns=("age",),
                actions={"age": "drop"},
            )


if __name__ == "__main__":
    unittest.main()
