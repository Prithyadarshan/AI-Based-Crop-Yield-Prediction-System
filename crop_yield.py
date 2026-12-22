"""Training and crop recommendation logic for the Crop Yield Advisor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


CROPS = ("Rice", "Wheat", "Maize", "Cotton", "Groundnut", "Millet")
SEASONS = ("Kharif", "Rabi", "Zaid")
NUMERIC_FEATURES = (
    "rainfall_mm",
    "temperature_c",
    "soil_ph",
    "nitrogen_kg_ha",
    "phosphorus_kg_ha",
    "potassium_kg_ha",
)
CATEGORICAL_FEATURES = ("crop", "season")
FEATURES = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)
TARGET = "yield_t_ha"
REQUIRED_COLUMNS = (*FEATURES, TARGET)


# Illustrative reference values only; local soil tests and extension guidance take precedence.
CROP_PROFILES: dict[str, dict[str, Any]] = {
    "Rice": {
        "season": "Kharif",
        "sowing": "June–July",
        "rainfall_mm": 1200,
        "temperature_c": 27,
        "soil_ph": 6.2,
        "npk": (120, 60, 40),
        "potential_yield": 5.5,
    },
    "Wheat": {
        "season": "Rabi",
        "sowing": "October–November",
        "rainfall_mm": 500,
        "temperature_c": 18,
        "soil_ph": 6.5,
        "npk": (120, 60, 40),
        "potential_yield": 4.5,
    },
    "Maize": {
        "season": "Kharif",
        "sowing": "June–July",
        "rainfall_mm": 750,
        "temperature_c": 24,
        "soil_ph": 6.5,
        "npk": (120, 60, 40),
        "potential_yield": 5.0,
    },
    "Cotton": {
        "season": "Kharif",
        "sowing": "May–July",
        "rainfall_mm": 700,
        "temperature_c": 26,
        "soil_ph": 6.5,
        "npk": (100, 50, 50),
        "potential_yield": 2.5,
    },
    "Groundnut": {
        "season": "Kharif",
        "sowing": "June–July",
        "rainfall_mm": 650,
        "temperature_c": 25,
        "soil_ph": 6.2,
        "npk": (25, 50, 50),
        "potential_yield": 2.2,
    },
    "Millet": {
        "season": "Kharif",
        "sowing": "June–July",
        "rainfall_mm": 450,
        "temperature_c": 27,
        "soil_ph": 6.5,
        "npk": (60, 30, 20),
        "potential_yield": 2.0,
    },
}


def _make_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
            ("numeric", "passthrough", list(NUMERIC_FEATURES)),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=160,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def generate_demo_data(samples_per_crop: int = 180, seed: int = 42) -> pd.DataFrame:
    """Create reproducible illustrative records to make the app usable without a dataset."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for crop, profile in CROP_PROFILES.items():
        for _ in range(samples_per_crop):
            season = profile["season"] if rng.random() < 0.78 else rng.choice(SEASONS)
            rainfall = max(0.0, rng.normal(profile["rainfall_mm"], profile["rainfall_mm"] * 0.22))
            temperature = rng.normal(profile["temperature_c"], 3.5)
            soil_ph = np.clip(rng.normal(profile["soil_ph"], 0.65), 4.0, 9.0)
            nitrogen, phosphorus, potassium = profile["npk"]
            nutrients = [
                max(0.0, rng.normal(value, max(8.0, value * 0.25)))
                for value in (nitrogen, phosphorus, potassium)
            ]

            climate_penalty = (
                abs(rainfall - profile["rainfall_mm"]) / max(profile["rainfall_mm"], 1) * 1.1
                + abs(temperature - profile["temperature_c"]) * 0.10
                + abs(soil_ph - profile["soil_ph"]) * 0.25
            )
            nutrient_penalty = sum(
                abs(value - target) / max(target, 20) for value, target in zip(nutrients, profile["npk"])
            ) * 0.18
            season_penalty = 0.8 if season != profile["season"] else 0.0
            yield_value = (
                profile["potential_yield"]
                - climate_penalty
                - nutrient_penalty
                - season_penalty
                + rng.normal(0, 0.28)
            )
            records.append(
                {
                    "crop": crop,
                    "season": season,
                    "rainfall_mm": rainfall,
                    "temperature_c": temperature,
                    "soil_ph": soil_ph,
                    "nitrogen_kg_ha": nutrients[0],
                    "phosphorus_kg_ha": nutrients[1],
                    "potassium_kg_ha": nutrients[2],
                    "yield_t_ha": max(0.1, yield_value),
                }
            )
    return pd.DataFrame.from_records(records, columns=REQUIRED_COLUMNS)


def validate_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize historical records, raising actionable errors for invalid input."""
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}.")
    if len(data) < 10:
        raise ValueError("Provide at least 10 historical records.")

    clean = data.loc[:, REQUIRED_COLUMNS].copy()
    for column, allowed in (("crop", CROPS), ("season", SEASONS)):
        clean[column] = clean[column].astype(str).str.strip().str.title()
        invalid = sorted(set(clean[column].dropna()) - set(allowed))
        if clean[column].isna().any() or invalid:
            raise ValueError(f"'{column}' must use these values: {', '.join(allowed)}.")

    for column in (*NUMERIC_FEATURES, TARGET):
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    if clean.isna().any().any() or not np.isfinite(clean[list(NUMERIC_FEATURES) + [TARGET]]).all().all():
        raise ValueError("All numeric fields must contain finite values; remove blanks and non-numeric values.")
    if (clean[list(NUMERIC_FEATURES)] < 0).any().any():
        raise ValueError("Weather and nutrient measurements cannot be negative.")
    if not clean["soil_ph"].between(0, 14).all():
        raise ValueError("Soil pH must be between 0 and 14.")
    if (clean[TARGET] <= 0).any():
        raise ValueError("Yield values must be greater than zero.")
    return clean


def train_model(data: pd.DataFrame) -> tuple[Pipeline, float]:
    """Measure holdout MAE, then return a pipeline fitted to all validated records."""
    clean = validate_dataset(data)
    x_train, x_test, y_train, y_test = train_test_split(
        clean[list(FEATURES)], clean[TARGET], test_size=0.2, random_state=42
    )
    evaluation_model = _make_pipeline()
    evaluation_model.fit(x_train, y_train)
    mae = float(mean_absolute_error(y_test, evaluation_model.predict(x_test)))

    model = _make_pipeline()
    model.fit(clean[list(FEATURES)], clean[TARGET])
    return model, mae


def predict_yield(model: Pipeline, crop: str, season: str, conditions: dict[str, float]) -> float:
    """Predict yield in tonnes per hectare for one crop and set of field conditions."""
    record = {
        "crop": crop,
        "season": season,
        **{feature: float(conditions[feature]) for feature in NUMERIC_FEATURES},
    }
    return max(0.0, float(model.predict(pd.DataFrame([record], columns=FEATURES))[0]))


def recommend_crops(
    season: str, rainfall_mm: float, temperature_c: float, soil_ph: float, limit: int = 3
) -> list[dict[str, Any]]:
    """Rank supported crops by how closely their illustrative profile fits field conditions."""
    recommendations = []
    for crop, profile in CROP_PROFILES.items():
        season_score = 1.0 if season == profile["season"] else 0.35
        rainfall_score = max(0.0, 1.0 - abs(rainfall_mm - profile["rainfall_mm"]) / max(profile["rainfall_mm"], 300))
        temperature_score = max(0.0, 1.0 - abs(temperature_c - profile["temperature_c"]) / 15)
        ph_score = max(0.0, 1.0 - abs(soil_ph - profile["soil_ph"]) / 3)
        score = 100 * (
            0.30 * season_score + 0.35 * rainfall_score + 0.20 * temperature_score + 0.15 * ph_score
        )
        recommendations.append(
            {
                "crop": crop,
                "score": round(score),
                "sowing": profile["sowing"],
                "npk": dict(zip(("N", "P", "K"), profile["npk"])),
            }
        )
    return sorted(recommendations, key=lambda item: item["score"], reverse=True)[:limit]
