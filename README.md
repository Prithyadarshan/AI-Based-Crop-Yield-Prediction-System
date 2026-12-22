# Crop Yield Advisor

A Python machine-learning demo that estimates crop yield from historical yield, weather, and soil data. It also ranks crops for current seasonal conditions, gives suggested sowing windows and crop-specific NPK targets, and offers English, Tamil, and Hindi UI labels.

> **Important:** The bundled training data is synthetic and intended only to demonstrate the workflow. Predictions and nutrient targets are not agronomic advice. Validate with local historical data and consult a local agricultural extension service before making planting or fertilizer decisions.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app starts with reproducible demo data. To train on your own records, upload a CSV with these columns:

| Column | Unit / values |
| --- | --- |
| `crop` | Rice, Wheat, Maize, Cotton, Groundnut, or Millet |
| `season` | Kharif, Rabi, or Zaid |
| `rainfall_mm` | Millimetres over the growing season |
| `temperature_c` | Average growing-season temperature |
| `soil_ph` | Soil pH |
| `nitrogen_kg_ha` | Available nitrogen, kg/ha |
| `phosphorus_kg_ha` | Available phosphorus, kg/ha |
| `potassium_kg_ha` | Available potassium, kg/ha |
| `yield_t_ha` | Observed yield, tonnes/ha |

Upload at least 10 valid records. The application reports holdout MAE and refits the model on all uploaded records. Records must use the listed crop and season names and contain finite numeric values.

## Model and recommendations

The yield estimator is a scikit-learn random-forest regression pipeline with one-hot encoded crop and season features. Its demo training data is generated deterministically from illustrative crop profiles; it is not a substitute for observed regional data. Crop recommendations use transparent distance scores for season, rainfall, temperature, and pH. NPK values are illustrative target amounts in kg/ha and should be checked against soil tests and local guidance.

## Tests

```bash
python -m unittest discover -s tests
```
