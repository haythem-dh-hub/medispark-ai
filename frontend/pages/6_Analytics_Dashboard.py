"""Analytics dashboard page."""

import streamlit as st

from frontend.components.api_client import get_json, records_to_frame
from frontend.components.charts import correlation_heatmap, histogram
from frontend.components.layout import configure_page, show_api_error


configure_page("Analytics Dashboard")

try:
    payload = get_json("/api/data/records", params={"page": 1, "page_size": 1000})
    frame = records_to_frame(payload)
except Exception as exc:
    show_api_error(exc)
    st.stop()

if frame.empty:
    st.info("No records available for analytics.")
    st.stop()

numeric_columns = frame.select_dtypes(include="number").columns.tolist()
left, right = st.columns(2)

with left:
    if "age" in frame.columns:
        st.plotly_chart(histogram(frame, "age", "Age Distribution"), use_container_width=True)
    elif numeric_columns:
        st.plotly_chart(histogram(frame, numeric_columns[0], f"{numeric_columns[0]} Distribution"), use_container_width=True)

with right:
    target_column = next((col for col in ["target", "cardio", "heart_disease", "disease"] if col in frame.columns), None)
    if target_column:
        st.plotly_chart(histogram(frame, target_column, "Disease Prevalence"), use_container_width=True)
    elif numeric_columns:
        st.plotly_chart(histogram(frame, numeric_columns[-1], "Risk Score Histogram"), use_container_width=True)

st.subheader("Correlation Heatmap")
st.plotly_chart(correlation_heatmap(frame), use_container_width=True)

