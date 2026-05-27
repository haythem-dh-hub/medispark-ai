"""Dataset explorer page."""

import pandas as pd
import streamlit as st

from frontend.components.api_client import get_json, records_to_frame
from frontend.components.charts import histogram
from frontend.components.layout import configure_page, show_api_error


configure_page("Dataset Explorer")

try:
    quality = get_json("/api/data/quality")
except Exception as exc:
    show_api_error(exc)
    st.stop()

schema = quality.get("schema", [])
all_columns = [column["name"] for column in schema]
selected_columns = st.multiselect("Columns", all_columns, default=all_columns[:8])
where_sql = st.text_input("Spark SQL filter", placeholder="age > 45 AND cholesterol < 240")
page = st.number_input("Page", min_value=1, value=1, step=1)
page_size = st.slider("Rows per page", min_value=25, max_value=1000, value=100, step=25)

params = {"page": page, "page_size": page_size}
if selected_columns:
    params["columns"] = selected_columns
if where_sql:
    params["filter"] = where_sql

try:
    payload = get_json("/api/data/records", params=params)
    frame = records_to_frame(payload)
except Exception as exc:
    show_api_error(exc)
    st.stop()

st.dataframe(frame, use_container_width=True, hide_index=True)
st.download_button(
    "Export Current Filtered Page",
    data=frame.to_csv(index=False).encode("utf-8"),
    file_name="filtered_records.csv",
    mime="text/csv",
)

left, right = st.columns(2)
with left:
    st.subheader("Null Analysis")
    nulls = pd.DataFrame(
        {
            "column": list(quality.get("null_counts", {}).keys()),
            "null_count": list(quality.get("null_counts", {}).values()),
            "missing_percent": list(quality.get("missing_percentages", {}).values()),
        }
    )
    st.dataframe(nulls, use_container_width=True, hide_index=True)
with right:
    numeric_columns = frame.select_dtypes(include="number").columns.tolist()
    if numeric_columns:
        selected = st.selectbox("Distribution", numeric_columns)
        st.plotly_chart(histogram(frame, selected, f"{selected} Distribution"), use_container_width=True)

