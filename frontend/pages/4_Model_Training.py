"""Model training page."""

import pandas as pd
import streamlit as st

from frontend.components.api_client import get_json, post_json
from frontend.components.charts import confusion_matrix_chart, metric_bar, roc_curve_chart
from frontend.components.layout import configure_page, format_count, show_api_error


configure_page("Model Training")

try:
    column_payload = get_json("/api/data/columns")
except Exception:
    column_payload = {"columns": []}

columns = column_payload.get("columns", [])
suggested = [
    column
    for column in columns
    if column.lower() in {"target", "label", "cardio", "heart_disease", "disease", "_michd", "michd"}
    or "heart" in column.lower()
    or "cardio" in column.lower()
]

models = st.multiselect("Models", ["xgboost", "tensorflow"], default=["xgboost", "tensorflow"])
if columns:
    label_options = suggested + [column for column in columns if column not in suggested]
    label_column = st.selectbox("Label column", label_options)
else:
    label_column = st.text_input("Label column", placeholder="target, cardio, heart_disease")
max_rows = st.slider("Training sample rows", min_value=10000, max_value=200000, value=50000, step=10000)

if st.button("Train Models", type="primary"):
    with st.spinner("Training models. Large datasets may take a while."):
        try:
            result = post_json(
                "/api/model/train",
                {"models": models, "label_column": label_column, "max_rows": max_rows},
            )
            st.success(f"Training complete. Best model: {result.get('best_model')}")
            st.caption(f"Rows used for training/evaluation: {format_count(result.get('training_rows'))}")
        except Exception as exc:
            show_api_error(exc)

try:
    metrics = get_json("/api/model/metrics")
except Exception:
    metrics = {}

comparison = metrics.get("comparison", [])
if comparison:
    st.plotly_chart(metric_bar(comparison), use_container_width=True)
    st.plotly_chart(roc_curve_chart(metrics), use_container_width=True)
    st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
    best = metrics.get("best_model")
    matrix = metrics.get("metrics", {}).get(best, {}).get("confusion_matrix")
    if matrix:
        st.plotly_chart(confusion_matrix_chart(matrix, f"{best} Confusion Matrix"), use_container_width=True)
else:
    st.info("No training results available.")
