import pandas as pd
import streamlit as st

from crop_yield import (
    CROPS,
    NUMERIC_FEATURES,
    SEASONS,
    generate_demo_data,
    predict_yield,
    recommend_crops,
    train_model,
)


TEXT = {
    "English": {
        "title": "Crop Yield Advisor",
        "subtitle": "Estimate yield and explore crop options from weather and soil conditions.",
        "language": "Language",
        "data": "Historical training data",
        "demo": "Use reproducible demo data",
        "upload": "Upload your historical yield CSV",
        "conditions": "Field conditions",
        "season": "Growing season",
        "rain": "Seasonal rainfall (mm)",
        "temp": "Average temperature (°C)",
        "ph": "Soil pH",
        "nitrogen": "Nitrogen (kg/ha)",
        "phosphorus": "Phosphorus (kg/ha)",
        "potassium": "Potassium (kg/ha)",
        "crop": "Crop to estimate",
        "predict": "Estimate yield",
        "yield": "Estimated yield",
        "mae": "Holdout MAE",
        "recommendations": "Recommended crops",
        "sowing": "Suggested sowing window",
        "npk": "Illustrative NPK targets (kg/ha)",
        "score": "Fit score",
        "disclaimer": "Demo data and NPK targets are illustrative only—not agronomic advice. Use local records, soil tests, and agricultural extension guidance.",
        "upload_error": "Upload a CSV with the required columns. See the README for the schema.",
    },
    "தமிழ்": {
        "title": "பயிர் மகசூல் ஆலோசகர்",
        "subtitle": "வானிலை மற்றும் மண் நிலைகளைப் பயன்படுத்தி மகசூலை மதிப்பிடுங்கள்.",
        "language": "மொழி",
        "data": "பயிற்சி தரவு",
        "demo": "மாதிரி தரவைப் பயன்படுத்தவும்",
        "upload": "வரலாற்று மகசூல் CSV பதிவேற்றவும்",
        "conditions": "வயல் நிலைகள்",
        "season": "பருவம்",
        "rain": "பருவ மழை (மிமீ)",
        "temp": "சராசரி வெப்பநிலை (°C)",
        "ph": "மண் pH",
        "nitrogen": "நைட்ரஜன் (கிலோ/ஹெக்டேர்)",
        "phosphorus": "பாஸ்பரஸ் (கிலோ/ஹெக்டேர்)",
        "potassium": "பொட்டாசியம் (கிலோ/ஹெக்டேர்)",
        "crop": "மதிப்பிட வேண்டிய பயிர்",
        "predict": "மகசூலை மதிப்பிடு",
        "yield": "மதிப்பிடப்பட்ட மகசூல்",
        "mae": "சோதனை MAE",
        "recommendations": "பரிந்துரைக்கப்படும் பயிர்கள்",
        "sowing": "பரிந்துரைக்கப்படும் விதைப்பு காலம்",
        "npk": "வழிகாட்டி NPK அளவுகள் (கிலோ/ஹெக்டேர்)",
        "score": "பொருத்த மதிப்பெண்",
        "disclaimer": "மாதிரி தரவும் NPK அளவுகளும் வழிகாட்டிக்காக மட்டுமே. உள்ளூர் மண் பரிசோதனை மற்றும் வேளாண் ஆலோசனையைப் பின்பற்றவும்.",
        "upload_error": "தேவையான நெடுவரிசைகள் உள்ள CSV-ஐ பதிவேற்றவும். வடிவத்திற்கு README-ஐப் பார்க்கவும்.",
    },
    "हिन्दी": {
        "title": "फसल उपज सलाहकार",
        "subtitle": "मौसम और मिट्टी की स्थितियों से उपज का अनुमान लगाएं।",
        "language": "भाषा",
        "data": "ऐतिहासिक प्रशिक्षण डेटा",
        "demo": "डेमो डेटा उपयोग करें",
        "upload": "ऐतिहासिक उपज CSV अपलोड करें",
        "conditions": "खेत की स्थितियां",
        "season": "फसल का मौसम",
        "rain": "मौसमी वर्षा (मिमी)",
        "temp": "औसत तापमान (°C)",
        "ph": "मिट्टी का pH",
        "nitrogen": "नाइट्रोजन (किग्रा/हेक्टेयर)",
        "phosphorus": "फॉस्फोरस (किग्रा/हेक्टेयर)",
        "potassium": "पोटैशियम (किग्रा/हेक्टेयर)",
        "crop": "अनुमान के लिए फसल",
        "predict": "उपज का अनुमान लगाएं",
        "yield": "अनुमानित उपज",
        "mae": "होल्डआउट MAE",
        "recommendations": "अनुशंसित फसलें",
        "sowing": "बुवाई का सुझाया समय",
        "npk": "उदाहरण NPK लक्ष्य (किग्रा/हेक्टेयर)",
        "score": "अनुकूलता स्कोर",
        "disclaimer": "डेमो डेटा और NPK लक्ष्य केवल उदाहरण हैं, कृषि सलाह नहीं। स्थानीय रिकॉर्ड, मिट्टी परीक्षण और कृषि विशेषज्ञों की सलाह लें।",
        "upload_error": "आवश्यक कॉलम वाला CSV अपलोड करें। प्रारूप के लिए README देखें।",
    },
}


@st.cache_data
def _demo_data() -> pd.DataFrame:
    return generate_demo_data()


@st.cache_resource
def _trained_model(data: pd.DataFrame):
    return train_model(data)


st.set_page_config(page_title="Crop Yield Advisor", page_icon="🌱", layout="wide")
language = st.sidebar.selectbox("Language / மொழி / भाषा", tuple(TEXT))
t = TEXT[language]
st.title(t["title"])
st.caption(t["subtitle"])

st.sidebar.header(t["data"])
uploaded = st.sidebar.file_uploader(t["upload"], type=["csv"])
if uploaded:
    try:
        historical_data = pd.read_csv(uploaded)
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        st.stop()
else:
    st.sidebar.caption(t["demo"])
    historical_data = _demo_data()

try:
    model, mae = _trained_model(historical_data)
except (ValueError, KeyError) as exc:
    st.error(f"{t['upload_error']} {exc}")
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader(t["conditions"])
    season = st.selectbox(t["season"], SEASONS, index=0)
    rainfall = st.number_input(t["rain"], min_value=0.0, max_value=5000.0, value=800.0, step=25.0)
    temperature = st.number_input(t["temp"], min_value=-5.0, max_value=55.0, value=26.0, step=0.5)
    soil_ph = st.number_input(t["ph"], min_value=0.0, max_value=14.0, value=6.5, step=0.1)
    nitrogen = st.number_input(t["nitrogen"], min_value=0.0, value=80.0, step=5.0)
    phosphorus = st.number_input(t["phosphorus"], min_value=0.0, value=40.0, step=5.0)
    potassium = st.number_input(t["potassium"], min_value=0.0, value=40.0, step=5.0)
    crop = st.selectbox(t["crop"], CROPS)
    if st.button(t["predict"], type="primary"):
        field_conditions = dict(
            zip(
                NUMERIC_FEATURES,
                (rainfall, temperature, soil_ph, nitrogen, phosphorus, potassium),
            )
        )
        estimate = predict_yield(model, crop, season, field_conditions)
        st.metric(t["yield"], f"{estimate:.2f} t/ha")
        st.caption(f"{t['mae']}: {mae:.2f} t/ha")

with right:
    st.subheader(t["recommendations"])
    for item in recommend_crops(season, rainfall, temperature, soil_ph):
        with st.container(border=True):
            st.markdown(f"**{item['crop']}** · {t['score']}: {item['score']}/100")
            st.write(f"{t['sowing']}: {item['sowing']}")
            st.write(
                f"{t['npk']}: N {item['npk']['N']} · P {item['npk']['P']} · K {item['npk']['K']}"
            )

st.warning(t["disclaimer"])
