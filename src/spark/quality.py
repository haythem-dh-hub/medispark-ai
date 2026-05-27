"""Automated data quality reporting for Spark DataFrames."""

import json
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

from src.config.settings import settings


def schema_report(df: DataFrame, row_count: int) -> dict[str, Any]:
    """Create a lightweight quality report without scanning every column."""

    return {
        "row_count": row_count,
        "column_count": len(df.columns),
        "schema": [{"name": field.name, "type": field.dataType.simpleString()} for field in df.schema.fields],
        "null_counts": {},
        "missing_percentages": {},
        "distributions": {},
        "profile_mode": "quick",
    }


def save_quality_report(report: dict[str, Any], output_path: str | Path | None = None) -> Path:
    """Persist a quality report dictionary to disk."""

    target = Path(output_path or settings.quality_report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return target


def numeric_columns(df: DataFrame) -> list[str]:
    """Return numeric column names from a Spark DataFrame schema."""

    return [field.name for field in df.schema.fields if isinstance(field.dataType, NumericType)]


def categorical_columns(df: DataFrame) -> list[str]:
    """Return non-numeric column names from a Spark DataFrame schema."""

    return [field.name for field in df.schema.fields if not isinstance(field.dataType, NumericType)]


def null_counts(df: DataFrame) -> dict[str, int]:
    """Count null values for every column in one Spark aggregation."""

    row = df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]).first()
    return {key: int(value or 0) for key, value in row.asDict().items()} if row else {}


def distribution_summary(df: DataFrame, columns: list[str], max_columns: int | None = None) -> dict[str, Any]:
    """Generate approximate numeric distribution summaries."""

    selected = columns[: max_columns or settings.quality_distribution_columns]
    if not selected:
        return {}
    quantile_rows = df.approxQuantile(selected, [0.25, 0.5, 0.75], 0.05)
    stats_exprs = []
    for column in selected:
        stats_exprs.extend(
            [
                F.min(F.col(column)).alias(f"{column}__min"),
                F.max(F.col(column)).alias(f"{column}__max"),
                F.avg(F.col(column)).alias(f"{column}__mean"),
                F.stddev(F.col(column)).alias(f"{column}__stddev"),
            ]
        )
    stats = df.select(*stats_exprs).first().asDict()
    summary: dict[str, Any] = {}
    for column, quantiles in zip(selected, quantile_rows):
        summary[column] = {
            "min": stats.get(f"{column}__min"),
            "max": stats.get(f"{column}__max"),
            "mean": stats.get(f"{column}__mean"),
            "stddev": stats.get(f"{column}__stddev"),
            "q1": quantiles[0] if len(quantiles) > 0 else None,
            "median": quantiles[1] if len(quantiles) > 1 else None,
            "q3": quantiles[2] if len(quantiles) > 2 else None,
        }
    return summary


def generate_quality_report(
    df: DataFrame,
    output_path: str | Path | None = None,
    row_count: int | None = None,
) -> dict[str, Any]:
    """Create and persist a data quality report."""

    total_rows = row_count if row_count is not None else df.count()
    nulls = null_counts(df)
    numeric = numeric_columns(df)
    report = {
        "row_count": total_rows,
        "column_count": len(df.columns),
        "schema": [{"name": field.name, "type": field.dataType.simpleString()} for field in df.schema.fields],
        "null_counts": nulls,
        "missing_percentages": {
            column: round((count / total_rows) * 100, 4) if total_rows else 0
            for column, count in nulls.items()
        },
        "distributions": distribution_summary(df, numeric),
        "profile_mode": "full",
    }
    save_quality_report(report, output_path)
    return report


def load_quality_report() -> dict[str, Any]:
    """Read the latest generated data quality report."""

    if not settings.quality_report_path.exists():
        return {}
    return json.loads(settings.quality_report_path.read_text(encoding="utf-8"))
