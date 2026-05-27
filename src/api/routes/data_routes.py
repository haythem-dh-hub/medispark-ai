"""Data-related REST routes."""

from flask import Blueprint, request

from src.api.middleware.errors import ApiError
from src.api.services.data_service import DataService
from src.api.utils.responses import success_response

data_bp = Blueprint("data", __name__, url_prefix="/api/data")
service = DataService()


@data_bp.post("/upload")
def upload_dataset():
    """Upload and preprocess a source dataset."""

    if "file" not in request.files:
        raise ApiError("Missing file field", 400)
    file = request.files["file"]
    label_column = request.form.get("label_column")
    data = service.upload_dataset(file.stream, file.filename, label_column=label_column)
    return success_response(data, "dataset uploaded", 201)


@data_bp.get("/records")
def get_records():
    """Return paginated records with optional Spark SQL filtering."""

    columns = request.args.getlist("columns") or None
    where_sql = request.args.get("filter")
    page = int(request.args.get("page", "1"))
    page_size = int(request.args.get("page_size", "100"))
    return success_response(service.records(columns, where_sql, page, page_size))


@data_bp.get("/quality")
def get_quality():
    """Return data quality report."""

    return success_response(service.quality())


@data_bp.get("/columns")
def get_columns():
    """Return active dataset columns."""

    return success_response(service.columns())


@data_bp.get("/overview")
def get_overview():
    """Return dashboard-ready dataset overview."""

    return success_response(service.overview())
