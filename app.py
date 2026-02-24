import streamlit as st
import numpy as np
import joblib
import os

st.title("⚡ AI-Based Smart Energy Consumption Predictor")

# Debug: show files
st.write("📂 Files in current folder:", os.listdir())

# Load model safely
model = None
try:
    model = joblib.load("energy_model.pkl")
    st.success("✅ Model loaded successfully")
except Exception as e:
    st.error(f"❌ Model loading failed: {e}")

# ONLY continue if model loaded
if model is not None:

    st.subheader("Enter Input Values")

    col1, col2 = st.columns(2)

    with col1:
        voltage = st.number_input("Voltage", 200.0, 260.0, 230.0)
        intensity = st.number_input("Global Intensity", 0.0, 50.0, 10.0)

    with col2:
        sub_meter = st.number_input("Sub Metering 1", 0.0, 50.0, 1.0)
        hour = st.slider("Hour of Day", 0, 23, 12)

    if st.button("🔮 Predict Energy Consumption"):
        features = np.array([[voltage, intensity, sub_meter, hour]])
        prediction = model.predict(features)[0]
        st.success(f"Predicted Global Active Power: {prediction:.3f} kW")
        