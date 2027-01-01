"""Column health, missing values and duplicate keys."""

from __future__ import annotations

from typing import Any

from mostack.dataframe import DataFrame
from mostack.eda._helpers import report
from mostack.wrangle._helpers import as_list, check_columns, quote

_TYPES = {
    "column": "str",
    "dtype": "str",
    "nulls": "int",
    "null_pct": "float",
    "unique": "int",
    "sample_value": "str",
}


def _profile_pandas(df: DataFrame):
    for name in df.columns:
        values = df.native[name].dropna()
        try:
            unique = values.nunique()
        except TypeError:  # unhashable values such as lists
            unique = None
        sample = values.iloc[0] if len(values) else None
        yield len(df.native) - len(values), unique, sample


def _profile_polars(df: DataFrame):
    schema = df.schema
    for name in df.columns:
        values = df.native[name]
        if schema[name] == "float":
            values = values.fill_nan(None)
        present = values.drop_nulls()
        sample = present[0] if len(present) else None
        yield values.null_count(), present.n_unique(), sample


def _profile_spark(df: DataFrame):
    from pyspark.sql import functions as F

    schema = df.schema
    expressions = [F.count(F.lit(1))]
    for name, dtype in df.native.dtypes:
        column = F.col(quote(name))
        if schema[name] == "float":
            column = F.when(~F.isnan(column), column)
        distinct = F.lit(None) if dtype.startswith("map") else F.count_distinct(column)
        expressions += [F.count(column), distinct, F.first(column, ignorenulls=True)]
    # one pass over the data for every column
    row = df.native.agg(*[e.alias(f"c{i}") for i, e in enumerate(expressions)]).collect()[0]
    total = row[0]
    for i in range(1, len(expressions), 3):
        yield total - row[i], row[i + 1], row[i + 2]


def _health(df: DataFrame) -> dict[str, list]:
    profile = {"pandas": _profile_pandas, "polars": _profile_polars, "spark": _profile_spark}
    rows = df.shape[0]
    data: dict[str, list] = {name: [] for name in _TYPES}
    for (name, dtype), (nulls, unique, sample) in zip(
        df.schema.items(), profile[df.engine](df)
    ):
        data["column"].append(str(name))
        data["dtype"].append(dtype)
        data["nulls"].append(int(nulls))
        data["null_pct"].append(round(100 * nulls / rows, 2) if rows else 0.0)
        data["unique"].append(None if unique is None else int(unique))
        data["sample_value"].append(None if sample is None else str(sample))
    return data


def inspect(df: DataFrame) -> DataFrame:
    """Print where the data came from, then show and return a health report.

    One row per column: dtype, nulls, null percentage (0-100), distinct values and
    an example value.

    Examples
    --------
    >>> inspect(df)  # doctest: +SKIP
    """
    rows, cols = df.shape
    print(f"source:  {df.source}")
    print(f"engine:  {df.engine}")
    print(f"shape:   {rows:,} x {cols}")
    print("history: " + (" -> ".join(df.history) or "(none)"))
    result = report(_health(df), _TYPES, df, "inspect()")
    result.preview(cols)
    return result


def missing(df: DataFrame) -> DataFrame:
    """Return the columns that have missing values, worst first.

    Examples
    --------
    >>> missing(df)  # doctest: +SKIP
    """
    health = _health(df)
    order = sorted(
        (i for i, nulls in enumerate(health["nulls"]) if nulls),
        key=lambda i: -health["null_pct"][i],
    )
    names = ["column", "dtype", "nulls", "null_pct"]
    data = {name: [health[name][i] for i in order] for name in names}
    return report(data, _TYPES, df, "missing()")


def duplicates(df: DataFrame, on: str | list[str]) -> dict[str, Any]:
    """Count rows that repeat the key ``on``.

    ``duplicate_rows`` is the number of rows beyond the first for each key.

    Examples
    --------
    >>> duplicates(df, "order_id")  # doctest: +SKIP
    {'total_rows': 100, 'unique_keys': 98, 'duplicate_rows': 2, 'duplicate_pct': 2.0}
    """
    keys = as_list(on)
    check_columns(df, keys)
    total = df.shape[0]
    if df.engine == "pandas":
        unique = len(df.native.drop_duplicates(subset=keys))
    elif df.engine == "polars":
        unique = df.native.select(keys).unique().height
    else:
        unique = df.native.select(*[quote(name) for name in keys]).distinct().count()
    extra = total - unique
    return {
        "total_rows": total,
        "unique_keys": unique,
        "duplicate_rows": extra,
        "duplicate_pct": round(100 * extra / total, 2) if total else 0.0,
    }
