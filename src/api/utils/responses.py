"""Reusable JSON response helpers."""

from typing import Any

from flask import jsonify


def success_response(data: Any = None, message: str = "ok", status: int = 200):
    """Return a consistent successful JSON response."""

    return jsonify({"status": "success", "message": message, "data": data}), status


def error_response(message: str, status: int = 400, details: Any = None):
    """Return a consistent error JSON response."""

    payload = {"status": "error", "message": message}
    if details is not None:
        payload["details"] = details
    return jsonify(payload), status

