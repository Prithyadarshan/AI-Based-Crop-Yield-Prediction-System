import unittest

import pandas as pd

from crop_yield import (
    REQUIRED_COLUMNS,
    generate_demo_data,
    predict_yield,
    recommend_crops,
    train_model,
    validate_dataset,
)


class CropYieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_demo_data(samples_per_crop=30)
        cls.model, cls.mae = train_model(cls.data)

    def test_demo_data_has_required_shape_and_is_reproducible(self):
        self.assertEqual(tuple(self.data.columns), REQUIRED_COLUMNS)
        pd.testing.assert_frame_equal(self.data, generate_demo_data(samples_per_crop=30))

    def test_model_predicts_finite_nonnegative_yield(self):
        conditions = {
            "rainfall_mm": 900,
            "temperature_c": 25,
            "soil_ph": 6.5,
            "nitrogen_kg_ha": 100,
            "phosphorus_kg_ha": 50,
            "potassium_kg_ha": 40,
        }
        estimate = predict_yield(self.model, "Maize", "Kharif", conditions)
        self.assertGreaterEqual(estimate, 0)
        self.assertLess(estimate, 10)
        self.assertGreaterEqual(self.mae, 0)

    def test_invalid_upload_reports_missing_columns(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            validate_dataset(pd.DataFrame({"crop": ["Rice"]}))

    def test_recommendations_rank_seasonally_suitable_crop_first(self):
        recommendations = recommend_crops("Rabi", 500, 18, 6.5)
        self.assertEqual(recommendations[0]["crop"], "Wheat")
        self.assertEqual(recommendations[0]["npk"], {"N": 120, "P": 60, "K": 40})


if __name__ == "__main__":
    unittest.main()
