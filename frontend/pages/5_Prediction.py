"""Prediction page."""

import streamlit as st

from frontend.components.api_client import get_json, post_json
from frontend.components.layout import configure_page, show_api_error


configure_page("Prediction")

try:
    metrics = get_json("/api/model/metrics")
except Exception:
    metrics = {}

st.caption(f"Best model: {metrics.get('best_model', 'None')}")

with st.form("patient-form"):
    age = st.number_input("Age", min_value=0, max_value=120, value=54)
    sex = st.selectbox("Sex", ["male", "female"])
    systolic_bp = st.number_input("Systolic blood pressure", min_value=60, max_value=260, value=130)
    cholesterol = st.number_input("Cholesterol", min_value=50, max_value=500, value=210)
    glucose = st.number_input("Glucose", min_value=40, max_value=400, value=95)
    smoking = st.checkbox("Smoking")
    diabetes = st.checkbox("Diabetes")
    submitted = st.form_submit_button("Predict Risk", type="primary")

if submitted:
    patient_data = {
        "age": age,
        "sex": sex,
        "systolic_bp": systolic_bp,
        "cholesterol": cholesterol,
        "glucose": glucose,
        "smoking": int(smoking),
        "diabetes": int(diabetes),
    }
    try:
        result = post_json("/api/model/predict", {"patient_data": patient_data})
        st.metric("Risk Score", f"{result['risk_score']:.2%}")
        st.metric("Confidence", f"{result['confidence']:.2%}")
        st.write(f"Model used: `{result['model_used']}`")
    except Exception as exc:
        show_api_error(exc)

