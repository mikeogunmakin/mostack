"""Environment detection, engine choice and the Spark session."""

from __future__ import annotations

import os

ENGINES = ("pandas", "polars", "spark")

_MISSING_SPARK = (
    "Spark support needs PySpark, which is not installed.\n"
    "Install it with:\n"
    '    pip install "mostack[spark] @ git+https://github.com/mikeogunmakin/mostack.git"\n'
    "Running Spark locally also needs Java."
)


def is_databricks() -> bool:
    """Return True when running on a Databricks cluster.

    Examples
    --------
    >>> is_databricks()  # doctest: +SKIP
    False
    """
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def get_spark(can_switch_engine: bool = True):
    """Return the active Spark session (the notebook's, on Databricks) or create one.

    ``can_switch_engine`` controls whether the missing-PySpark error suggests
    another engine.

    Examples
    --------
    >>> spark = get_spark()  # doctest: +SKIP
    """
    try:
        from pyspark.sql import SparkSession
    except ImportError as error:
        message = _MISSING_SPARK
        if can_switch_engine:
            message += ' Or pass engine="polars" or engine="pandas".'
        raise ImportError(message) from error

    return SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()


def resolve_engine(engine: str = "auto") -> str:
    """Turn ``"auto"`` into ``"spark"`` on Databricks and ``"polars"`` elsewhere.

    Examples
    --------
    >>> resolve_engine("pandas")
    'pandas'
    """
    if engine == "auto":
        return "spark" if is_databricks() else "polars"
    if engine not in ENGINES:
        raise ValueError(f"engine must be 'auto' or one of {ENGINES}, not {engine!r}")
    return engine
