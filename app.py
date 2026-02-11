import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("predictive_maintenance_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Predictive Maintenance System", layout="centered")

st.title("🔧 Industrial Predictive Maintenance System")
st.markdown("AI-powered failure prediction using machine sensor data")

st.divider()

# Sidebar Inputs
st.sidebar.header("Enter Machine Parameters")

type_input = st.sidebar.selectbox("Machine Type", ["L", "M", "H"])
air_temp = st.sidebar.number_input("Air Temperature (K)", value=298.0)
process_temp = st.sidebar.number_input("Process Temperature (K)", value=308.0)
rpm = st.sidebar.number_input("Rotational Speed (rpm)", value=1500)
torque = st.sidebar.number_input("Torque (Nm)", value=40.0)
tool_wear = st.sidebar.number_input("Tool Wear (min)", value=0)

# Encode Type
type_mapping = {"L": 0, "M": 1, "H": 2}
type_encoded = type_mapping[type_input]

# Feature Engineering (IMPORTANT — same as training)
temp_diff = process_temp - air_temp
torque_rpm_ratio = torque / rpm if rpm != 0 else 0
wear_torque_interaction = tool_wear * torque

# Create DataFrame
input_data = pd.DataFrame({
    "Type": [type_encoded],
    "Air temperature [K]": [air_temp],
    "Process temperature [K]": [process_temp],
    "Rotational speed [rpm]": [rpm],
    "Torque [Nm]": [torque],
    "Tool wear [min]": [tool_wear],
    "Failure Type": [0],  # Dummy column if model trained with it
    "temp_diff": [temp_diff],
    "torque_rpm_ratio": [torque_rpm_ratio],
    "wear_torque_interaction": [wear_torque_interaction]
})

# Drop Failure Type if not used
if "Failure Type" in input_data.columns:
    input_data = input_data.drop("Failure Type", axis=1)

# Scale
input_scaled = scaler.transform(input_data)

st.divider()

if st.button("Predict Machine Failure"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Machine Failure Likely")
    else:
        st.success("✅ Machine Operating Normally")

    st.write(f"Failure Probability: **{round(probability*100,2)}%**")

    # Risk Level Indicator
    if probability < 0.3:
        st.info("🟢 Low Risk")
    elif probability < 0.7:
        st.warning("🟡 Medium Risk")
    else:
        st.error("🔴 High Risk")

st.divider()

st.caption("Built using Scikit-learn & Streamlit | Industrial ML Deployment")
