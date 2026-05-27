"""Shared Streamlit layout helpers."""

import streamlit as st


def configure_page(title: str) -> None:
    """Apply consistent page configuration."""

    st.set_page_config(page_title=f"{title} | MediSpark AI", page_icon="M", layout="wide")
    st.title(title)


def show_api_error(error: Exception) -> None:
    """Show API errors consistently in the UI."""

    st.error(str(error))


def format_count(value: int | None) -> str:
    """Format optional numeric counts for Streamlit metrics."""

    return f"{value or 0:,}"


def format_percent(value: float | int | None) -> str:
    """Format an optional 0-1 or 0-100 value as a percentage."""

    if value is None:
        value = 0
    percent = float(value) * 100 if float(value) <= 1 else float(value)
    return f"{percent:.1f}%"
