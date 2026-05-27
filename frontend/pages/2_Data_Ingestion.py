"""Data ingestion page."""

import pandas as pd
import streamlit as st

from frontend.components.api_client import upload_dataset
from frontend.components.layout import configure_page, format_count, show_api_error


configure_page("Data Ingestion")

uploaded_file = st.file_uploader("Upload dataset", type=["csv", "xlsx", "xls", "json", "parquet"])
label_column = st.text_input("Label column", placeholder="target, cardio, heart_disease")

if uploaded_file and st.button("Upload and Process", type="primary"):
    with st.spinner("Uploading and processing with Spark"):
        try:
            result = upload_dataset(uploaded_file, label_column or None)
            st.success("Dataset uploaded and processed.")
            st.metric("Rows", format_count(result.get("row_count")))
            st.caption(f"Processing mode: {result.get('processing_mode', 'unknown')}")
            st.code(result.get("processed_path", ""))
            st.dataframe(pd.DataFrame(result.get("schema", [])), use_container_width=True, hide_index=True)
        except Exception as exc:
            show_api_error(exc)
