import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.analysis.missingness import (
    MISSINGNESS_FILE_NAMES,
    create_missingness_report,
    summarize_missingness,
)


class MissingnessReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "age": [50, None, 70, None],
                "bp": [None, 80, None, 90],
                "classification": ["ckd", "ckd", "notckd", "notckd"],
            }
        )

    def test_summarizes_rates_per_variable_and_class(self) -> None:
        variable_summary, class_summary = summarize_missingness(self.frame)

        age_rate = variable_summary.set_index("variable").loc["age", "missing_rate"]
        ckd_age_rate = class_summary.set_index(
            ["classification", "variable"]
        ).loc[("ckd", "age"), "missing_rate"]
        notckd_age_rate = class_summary.set_index(
            ["classification", "variable"]
        ).loc[("notckd", "age"), "missing_rate"]
        self.assertEqual(age_rate, 0.5)
        self.assertEqual(ckd_age_rate, 0.5)
        self.assertEqual(notckd_age_rate, 0.5)
        self.assertNotIn("classification", class_summary["variable"].tolist())

    def test_writes_matrix_heatmaps_rates_and_csv_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            outputs = create_missingness_report(self.frame, Path(directory))

            self.assertEqual(set(outputs), set(MISSINGNESS_FILE_NAMES))
            for output in outputs.values():
                self.assertTrue(output.is_file())
                self.assertGreater(output.stat().st_size, 0)
            saved_rates = pd.read_csv(outputs["variable_summary"])
            self.assertIn("missing_rate", saved_rates.columns)

    def test_requires_target_and_nonempty_input_for_report(self) -> None:
        with self.assertRaisesRegex(ValueError, "colonne cible"):
            summarize_missingness(pd.DataFrame({"age": [50]}))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "sans observations"):
                create_missingness_report(
                    pd.DataFrame(columns=["age", "classification"]),
                    Path(directory),
                )


if __name__ == "__main__":
    unittest.main()
