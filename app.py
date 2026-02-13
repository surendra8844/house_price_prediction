import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

# -----------------------------------
# Load Production Model
# -----------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "production_model.pkl")

model = joblib.load(model_path)

# -----------------------------------
# Page Config
# -----------------------------------
st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏠 House Price Prediction System")
st.markdown("### Enter House Details Below")

# -----------------------------------
# Input Section
# -----------------------------------
col1, col2 = st.columns(2)

with col1:
    sqft_living = st.number_input("Sqft Living", min_value=100.0, value=1000.0)
    grade = st.number_input("Grade (1-13)", min_value=1.0, max_value=13.0, value=7.0)
    bathrooms = st.number_input("Bathrooms", min_value=0.0, value=2.0)
    sqft_above = st.number_input("Sqft Above", min_value=100.0, value=800.0)
    sqft_lot = st.number_input("Sqft Lot", min_value=100.0, value=5000.0)

with col2:
    lat = st.number_input("Latitude", min_value=47.0, max_value=48.0, value=47.5)
    view = st.number_input("View (0-4)", min_value=0.0, max_value=4.0, value=0.0)
    waterfront = st.selectbox("Waterfront", [0, 1])
    bedrooms = st.number_input("Bedrooms", min_value=0.0, value=3.0)
    condition = st.number_input("Condition (1-5)", min_value=1.0, max_value=5.0, value=3.0)

# -----------------------------------
# Prediction
# -----------------------------------
if st.button("🔮 Predict Price"):

    # Create DataFrame with column names (IMPORTANT FIX)
    input_data = pd.DataFrame([{
        "sqft_living": sqft_living,
        "grade": grade,
        "bathrooms": bathrooms,
        "lat": lat,
        "sqft_above": sqft_above,
        "view": view,
        "waterfront": waterfront,
        "sqft_lot": sqft_lot,
        "bedrooms": bedrooms,
        "condition": condition
    }])

    prediction = model.predict(input_data)

    # Reverse log transform
    final_price = np.expm1(prediction[0])

    st.success(f"💰 Predicted House Price: $ {final_price:,.2f}")
