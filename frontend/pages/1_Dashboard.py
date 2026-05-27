"""Dashboard page."""

import pandas as pd
import streamlit as st

from frontend.components.api_client import get_json
from frontend.components.charts import metric_bar
from frontend.components.layout import configure_page, format_count, format_percent, show_api_error


configure_page("Dashboard")

try:
    overview = get_json("/api/data/overview")
    metrics = get_json("/api/model/metrics")
except Exception as exc:
    show_api_error(exc)
    st.stop()

dataset = overview.get("dataset") or {}
best_model = metrics.get("best_model")
best_metrics = metrics.get("metrics", {}).get(best_model, {}) if best_model else {}
accuracy = best_metrics.get("accuracy")
accuracy_percent = (accuracy or 0) * 100
preprocessing = overview.get("preprocessing", {})
preprocessing_percent = preprocessing.get("percent", 0)

cols = st.columns(5)
cols[0].metric("Records", format_count(overview.get("row_count")))
cols[1].metric("Features", format_count(overview.get("column_count")))
cols[2].metric("Accuracy", format_percent(accuracy), delta=f"{accuracy_percent - 80:.1f}% vs 80% target")
cols[3].metric("Preprocessing", format_percent(preprocessing_percent))
cols[4].metric("Best Model", best_model or "None")

st.progress(min(accuracy_percent / 100, 1.0), text="Accuracy target: 80%+")
st.progress(min(preprocessing_percent / 100, 1.0), text=f"Preprocessing: {preprocessing.get('profile_mode', 'pending')}")
st.caption(f"Dataset: {dataset.get('name', 'None')}")

st.subheader("Model Metrics")
comparison = metrics.get("comparison", [])
if comparison:
    st.plotly_chart(metric_bar(comparison), use_container_width=True)
    st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
else:
    st.info("No model metrics available yet.")

st.subheader("Basic Statistics")
stats = overview.get("statistics", {})
if stats:
    st.dataframe(pd.DataFrame(stats).T, use_container_width=True)
else:
    st.info("No numeric statistics available.")
