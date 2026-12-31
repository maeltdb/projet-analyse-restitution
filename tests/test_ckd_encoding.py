import unittest

import pandas as pd

from src.cleaning.encoding import encode_ckd_categories


class EncodeCkdCategoriesTests(unittest.TestCase):
    def test_encodes_known_categories_and_preserves_missing_values(self) -> None:
        source = pd.DataFrame(
            {
                "rbc": ["normal", "abnormal", None],
                "sg": ["1.010", "1.025", None],
                "classification": ["notckd", "ckd", None],
                "age": [45, 50, 55],
            }
        )

        encoded = encode_ckd_categories(source)

        self.assertEqual(encoded["rbc"].iloc[:2].tolist(), [0, 1])
        self.assertEqual(encoded["sg"].iloc[:2].tolist(), [1, 4])
        self.assertEqual(encoded["classification"].iloc[:2].tolist(), [0, 1])
        self.assertTrue(encoded["rbc"].isna().iloc[2])
        self.assertTrue(encoded["sg"].isna().iloc[2])
        self.assertTrue(encoded["classification"].isna().iloc[2])
        self.assertEqual(encoded["age"].tolist(), [45, 50, 55])

    def test_rejects_unknown_categories_instead_of_silently_encoding_them(self) -> None:
        with self.assertRaisesRegex(ValueError, "Catégories inconnues"):
            encode_ckd_categories(pd.DataFrame({"htn": ["unknown"]}))


if __name__ == "__main__":
    unittest.main()
