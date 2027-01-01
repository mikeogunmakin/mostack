"""Shared pieces of the loaders: optional imports, conversion and date parsing."""

from __future__ import annotations

import importlib
import re

from mostack.ingest.env import get_spark

# Python date codes and their Spark equivalents
_SPARK_CODES = {"Y": "yyyy", "m": "MM", "d": "dd", "H": "HH", "M": "mm", "S": "ss"}


def require(module: str, package: str | None = None):
    """Import ``module``, naming the package to install if it is missing."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        package = package or module.split(".")[0]
        raise ImportError(
            f"This needs {package}, which is not installed. Install it with: pip install {package}"
        ) from error


def _wrap(df, engine: str, source: str):
    """Single exit point of every loader."""
    from mostack.dataframe import DataFrame  # imported here to avoid a cycle

    return DataFrame(df, engine, source)


def from_pandas(df, engine: str):
    """Convert a pandas DataFrame to the requested engine."""
    if engine == "polars":
        return require("polars").from_pandas(df)
    if engine == "spark":
        return get_spark().createDataFrame(df)
    return df


def from_spark(sdf, engine: str):
    """Convert a Spark DataFrame to the requested engine."""
    if engine == "polars":
        pl = require("polars")
        # toArrow() is missing on older Spark versions and Databricks runtimes
        if hasattr(sdf, "toArrow"):
            return pl.from_arrow(sdf.toArrow())
        return pl.from_pandas(sdf.toPandas())
    if engine == "pandas":
        return sdf.toPandas()
    return sdf


def _to_spark_format(date_format: str) -> str:
    parts = []
    for token in re.findall(r"%.|[A-Za-z]+|[^%A-Za-z]+", date_format):
        if token.startswith("%"):
            if token[1] not in _SPARK_CODES:
                supported = ", ".join(f"%{code}" for code in _SPARK_CODES)
                raise ValueError(f"With Spark, date_format supports only {supported}")
            parts.append(_SPARK_CODES[token[1]])
        elif token.isalpha():
            parts.append(f"'{token}'")  # literal letters must be quoted in Spark
        else:
            parts.append(token)
    return "".join(parts)


def parse_dates(df, date_columns: list[str] | None, date_format: str | None, engine: str):
    """Parse text columns as timestamps; columns that are already dates are left alone."""
    if not date_columns:
        return df

    if engine == "pandas":
        pd = require("pandas")
        df = df.copy()
        for name in date_columns:
            if not pd.api.types.is_datetime64_any_dtype(df[name]):
                df[name] = pd.to_datetime(df[name], format=date_format or "ISO8601")
        return df

    if engine == "polars":
        pl = require("polars")
        text = [name for name in date_columns if df.schema[name] == pl.String]
        return df.with_columns(pl.col(name).str.to_datetime(date_format) for name in text)

    functions = require("pyspark.sql.functions", "pyspark")
    types = dict(df.dtypes)
    spark_format = _to_spark_format(date_format) if date_format else None
    for name in date_columns:
        if types[name] == "string":
            parsed = (
                functions.to_timestamp(name, spark_format)
                if spark_format
                else functions.to_timestamp(name)
            )
            df = df.withColumn(name, parsed)
    return df
