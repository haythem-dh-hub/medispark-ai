"""Centralized Flask error handling."""

import logging

from flask import Flask
from werkzeug.exceptions import HTTPException

from src.api.utils.responses import error_response

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """Domain exception that carries an HTTP status code."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def register_error_handlers(app: Flask) -> None:
    """Attach JSON error handlers to the Flask app."""

    @app.errorhandler(ApiError)
    def handle_api_error(error: ApiError):
        logger.warning("API error: %s", error)
        return error_response(str(error), error.status_code)

    @app.errorhandler(HTTPException)
    def handle_http_error(error: HTTPException):
        return error_response(error.description, error.code or 500)

    @app.errorhandler(Exception)
    def handle_unexpected_error(error: Exception):
        logger.exception("Unexpected error")
        return error_response("Internal server error", 500, str(error))

