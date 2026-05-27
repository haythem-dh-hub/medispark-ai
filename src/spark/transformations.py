"""Reusable Spark SQL and DataFrame transformations."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.config.settings import settings
from src.spark.spark_session import get_spark


def optimize_partitions(df: DataFrame, target_partitions: int | None = None) -> DataFrame:
    """Reduce excessive partitions without forcing an avoidable shuffle."""

    partitions = target_partitions or settings.spark_shuffle_partitions
    current_partitions = df.rdd.getNumPartitions()
    if current_partitions > partitions:
        return df.coalesce(partitions)
    return df


def remove_duplicates(df: DataFrame) -> DataFrame:
    """Drop duplicate records using Spark's distributed distinct operation."""

    return df.dropDuplicates()


def iqr_filter(df: DataFrame, columns: list[str]) -> DataFrame:
    """Filter numeric outliers using approximate IQR bounds."""

    filtered = df
    for column in columns:
        q1, q3 = filtered.approxQuantile(column, [0.25, 0.75], 0.05)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        filtered = filtered.filter((F.col(column) >= lower) & (F.col(column) <= upper))
    return filtered


def sql_filter(query: str) -> DataFrame:
    """Run a Spark SQL query against the records temp view."""

    spark = get_spark()
    return spark.sql(query)


def paginated_records(
    columns: list[str] | None = None,
    where_sql: str | None = None,
    page: int = 1,
    page_size: int = 100,
) -> DataFrame:
    """Return a paginated Spark SQL result without collecting the full dataset."""

    safe_page = max(page, 1)
    safe_size = min(max(page_size, 1), settings.preview_limit)
    spark = get_spark()
    selected_columns = columns or spark.table("records").columns
    selected = ", ".join([f"`{col}`" for col in selected_columns])
    where_clause = f"WHERE {where_sql}" if where_sql else ""
    offset = (safe_page - 1) * safe_size
    query = f"""
        SELECT {selected}
        FROM (
            SELECT records.*, row_number() OVER (ORDER BY monotonically_increasing_id()) AS __row_num
            FROM records
            {where_clause}
        ) scoped_records
        WHERE __row_num > {offset} AND __row_num <= {offset + safe_size}
    """
    return sql_filter(query)


def basic_statistics(df: DataFrame, numeric_columns: list[str]) -> dict[str, dict[str, float]]:
    """Compute basic descriptive statistics for numeric columns."""

    if not numeric_columns:
        return {}
    row = df.select(
        *[
            agg(F.col(column)).alias(f"{column}_{name}")
            for column in numeric_columns
            for name, agg in {
                "avg": F.avg,
                "min": F.min,
                "max": F.max,
                "stddev": F.stddev,
            }.items()
        ]
    ).first()
    values = row.asDict() if row else {}
    return {
        column: {
            "avg": values.get(f"{column}_avg"),
            "min": values.get(f"{column}_min"),
            "max": values.get(f"{column}_max"),
            "stddev": values.get(f"{column}_stddev"),
        }
        for column in numeric_columns
    }
