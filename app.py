import streamlit as st
import pickle
import json
import numpy as np
from pathlib import Path

# ---------------- App Config ----------------
st.set_page_config(
    page_title="Property Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.markdown("""
<style>
.stApp { background-color: #242424; color: white; }
.stButton>button { width: 100%; background-color: #007bff; color: white; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ---------------- Utils ----------------
def format_currency(value):
    try:
        return f"PKR {value:,.0f}"
    except Exception:
        return str(value)

def safe_div(a, b):
    try:
        return a / b
    except Exception:
        return np.nan

# ---------------- Load Model + Columns + Metadata ----------------
@st.cache_resource
def load_all():
    model_path = Path("models/property_model.pkl")
    cols_path = Path("models/columns.json")
    meta_path = Path("models/metadata.json")

    if not model_path.exists() or not cols_path.exists():
        return None, None, None

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(cols_path, "r") as f:
        data_columns = json.load(f)["data_columns"]

    metadata = None
    if meta_path.exists():
        with open(meta_path, "r") as f:
            metadata = json.load(f)

    return model, data_columns, metadata

model, data_columns, metadata = load_all()

if model is None:
    st.error("Model or columns.json not found in /models folder.")
    st.stop()

# Normalize column names
cols_lower = [c.lower() for c in data_columns]

def find_index(possible_names):
    for name in possible_names:
        if name in cols_lower:
            return cols_lower.index(name)
    return -1

# Detect numeric feature indices safely
IDX_SQFT = find_index(["area_sqft", "total_sqft", "sqft", "area"])
IDX_BATH = find_index(["bath", "baths", "bathrooms"])
IDX_BHK  = find_index(["bedrooms", "bhk", "beds"])

# Location columns = remaining one-hot columns
numeric_indices = {IDX_SQFT, IDX_BATH, IDX_BHK}
location_cols = [
    data_columns[i]
    for i in range(len(data_columns))
    if i not in numeric_indices
]

display_locations = [c.replace("_", " ").title() for c in location_cols]
loc_map = {display_locations[i]: location_cols[i] for i in range(len(location_cols))}

# ---------------- UI ----------------
st.title("🏠 Property Price Predictor")
st.caption("Based on historical property listings (legacy ML model)")

col1, col2 = st.columns(2)
with col1:
    location = st.selectbox("Location / Area", display_locations)
    sqft = st.number_input("Area (Square Feet)", 100, 50000, 1000, step=50)

with col2:
    bhk = st.slider("Bedrooms", 1, 10, 3)
    bath = st.slider("Bathrooms", 1, 10, 3)

unit_choice = st.selectbox(
    "Model output unit",
    ["Auto", "PKR", "Lakhs"],
    help="Best is to store target_unit in metadata.json"
)

# ---------------- Prediction ----------------
if st.button("Predict Price"):
    with st.spinner("Predicting..."):

        # Build feature vector SAFELY
        x = np.zeros(len(data_columns))

        if IDX_SQFT >= 0:
            x[IDX_SQFT] = float(sqft)
        if IDX_BATH >= 0:
            x[IDX_BATH] = float(bath)
        if IDX_BHK >= 0:
            x[IDX_BHK] = float(bhk)

        # One-hot location
        loc_col = loc_map.get(location)
        if loc_col in data_columns:
            x[data_columns.index(loc_col)] = 1

        # Predict
        try:
            raw_pred = float(model.predict([x])[0])
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        # -------- Unit Handling --------
        target_unit = metadata.get("target_unit") if metadata else None

        if unit_choice == "PKR":
            price_pkr = raw_pred
        elif unit_choice == "Lakhs":
            price_pkr = raw_pred * 100_000
        else:
            if target_unit:
                if target_unit.lower() == "lakhs":
                    price_pkr = raw_pred * 100_000
                else:
                    price_pkr = raw_pred
            else:
                price_pkr = raw_pred if raw_pred > 1e6 else raw_pred * 100_000

        # ---------------- Output ----------------
        st.markdown("---")
        st.subheader("Estimated Market Price")
        st.write(f"### {format_currency(price_pkr)}")
        st.write(f"• {safe_div(price_pkr, 100_000):,.2f} Lakhs")
        st.write(f"• {safe_div(price_pkr, 10_000_000):,.2f} Crores")

        if price_pkr < 0:
            st.warning("Negative prediction — model likely needs retraining.")

        if price_pkr > 1e8:
            st.warning("Very high value — possible outlier.")

        # Confidence interval (if RMSE exists)
        if metadata and "rmse" in metadata:
            rmse = float(metadata["rmse"])
            if metadata.get("target_unit", "").lower() == "lakhs":
                rmse *= 100_000

            low = max(0, price_pkr - 1.96 * rmse)
            high = price_pkr + 1.96 * rmse
            st.info(f"95% CI: {format_currency(low)} — {format_currency(high)}")

        st.caption("Estimate based on old historical data. Not a professional appraisal.")

# ---------------- Debug ----------------
with st.expander("Debug / Model Info"):
    st.write("Model:", type(model))
    st.write("Detected indices:")
    st.write({
        "sqft": IDX_SQFT,
        "bath": IDX_BATH,
        "bedrooms": IDX_BHK
    })
    st.write("First 15 columns:", data_columns[:15])
    if metadata:
        st.json(metadata)
