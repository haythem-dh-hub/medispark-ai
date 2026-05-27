"""MediSpark AI Streamlit dashboard entrypoint."""

import pandas as pd
import streamlit as st

from frontend.components.api_client import get_json
from frontend.components.charts import metric_bar
from frontend.components.layout import configure_page, format_count, format_percent, show_api_error


configure_page("MediSpark AI")
st.caption("Cardiovascular disease prediction platform")

try:
    overview = get_json("/api/data/overview")
except Exception as exc:
    overview = {}
    show_api_error(exc)

try:
    metrics = get_json("/api/model/metrics")
except Exception:
    metrics = {}

dataset = overview.get("dataset") or {}
best_model = metrics.get("best_model")
best_metrics = metrics.get("metrics", {}).get(best_model, {}) if best_model else {}
accuracy = best_metrics.get("accuracy")
preprocessing_percent = overview.get("preprocessing", {}).get("percent", 0)

left, middle, right, extra = st.columns(4)
left.metric("Rows", format_count(overview.get("row_count")))
middle.metric("Columns", format_count(overview.get("column_count")))
right.metric("Accuracy", format_percent(accuracy))
extra.metric("Preprocessing", format_percent(preprocessing_percent))
st.caption(f"Latest dataset: {dataset.get('name', 'None')} | Best model: {best_model or 'None'}")

st.subheader("Model Performance")
comparison = metrics.get("comparison", [])
if comparison:
    st.plotly_chart(metric_bar(comparison), use_container_width=True)
    st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
else:
    st.info("Train a model to populate performance metrics.")

st.subheader("Dataset Snapshot")
schema = overview.get("schema", [])
if schema:
    st.dataframe(pd.DataFrame(schema), use_container_width=True, hide_index=True)
else:
    st.info("Upload a dataset to begin.")
