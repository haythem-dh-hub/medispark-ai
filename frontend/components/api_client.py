"""Small HTTP client for the MediSpark AI Flask API."""

from typing import Any
import os

import pandas as pd
import requests
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL") or st.secrets.get("API_BASE_URL", "http://localhost:5000")


def _handle_response(response: requests.Response) -> Any:
    """Parse API JSON and show a Streamlit error on failure."""

    try:
        payload = response.json()
    except ValueError:
        response.raise_for_status()
        return {}
    if response.status_code >= 400:
        message = payload.get("message", "Request failed")
        raise RuntimeError(message)
    return payload.get("data")


def get_json(path: str, params: dict[str, Any] | None = None) -> Any:
    """GET JSON data from the API."""

    response = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=120)
    return _handle_response(response)


def post_json(path: str, payload: dict[str, Any]) -> Any:
    """POST JSON data to the API."""

    response = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=3600)
    return _handle_response(response)


def upload_dataset(file, label_column: str | None = None) -> Any:
    """Upload a dataset file to the API."""

    data = {"label_column": label_column or ""}
    files = {"file": (file.name, file.getvalue())}
    response = requests.post(f"{API_BASE_URL}/api/data/upload", files=files, data=data, timeout=3600)
    return _handle_response(response)


def records_to_frame(records_payload: dict[str, Any]) -> pd.DataFrame:
    """Convert API record payload into a pandas DataFrame for display."""

    return pd.DataFrame(records_payload.get("records", []), columns=records_payload.get("columns", []))
