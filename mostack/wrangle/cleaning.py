"""Column names, types, missing values and duplicates."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from mostack.wrangle._helpers import as_list, check_columns, quote

if TYPE_CHECKING:
    from mostack.dataframe import DataFrame

_TYPES = ("str", "int", "float", "bool", "date", "datetime")
_TRUE = ["true", "t", "yes", "y", "1"]
_FALSE = ["false", "f", "no", "n", "0"]


def _snake_case(name: str) -> str:
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", str(name))
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name = re.sub(r"[\W_]+", "_", name.lower()).strip("_")
    return name or "column"


def _set_names(df: DataFrame, names: list[str]):
    if df.engine == "pandas":
        return df.native.set_axis(names, axis=1)
    if df.engine == "polars":
        return df.native.rename(dict(zip(df.columns, names)))
    return df.native.toDF(*names)


def clean_columns(df: DataFrame) -> DataFrame:
    """Make column names lowercase snake_case.

    ``"Order ID"`` and ``"orderID"`` both become ``order_id``. Symbols are removed,
    and names that end up identical are numbered ``_2``, ``_3``.

    Examples
    --------
    >>> df.clean_columns()  # doctest: +SKIP
    """
    names: list[str] = []
    for column in df.columns:
        base = name = _snake_case(column)
        number = 2
        while name in names:
            name = f"{base}_{number}"
            number += 1
        names.append(name)
    return df._new(_set_names(df, names), "clean_columns()")


def rename(df: DataFrame, mapping: dict[str, str]) -> DataFrame:
    """Rename columns with ``{old: new}``.

    Examples
    --------
    >>> df.rename({"amt": "amount"})  # doctest: +SKIP
    """
    check_columns(df, mapping)
    names = [mapping.get(name, name) for name in df.columns]
    if len(set(names)) != len(names):
        raise ValueError(f"rename would create duplicate column names: {names}")
    return df._new(_set_names(df, names), f"rename({mapping})")


def _cast_pandas(series, target: str, source: str):
    import numpy as np
    import pandas as pd

    if target == "str":
        text = series.astype("string")
        return text.str.lower() if source == "bool" else text
    if target in ("int", "float"):
        numbers = pd.to_numeric(series)
        if target == "float":
            return numbers.astype("Float64").astype("float64")
        if source != "str":
            numbers = np.trunc(numbers.astype("Float64"))
        return numbers.astype("Int64")
    if target == "bool":
        if source != "str":
            return series.astype("boolean")
        text = series.astype("string").str.strip().str.lower()
        invalid = text.notna() & ~text.isin(_TRUE + _FALSE)
        if invalid.any():
            raise ValueError(f"Not boolean values: {sorted(text[invalid].unique())[:5]}")
        return text.isin(_TRUE).astype("boolean").mask(text.isna())
    parsed = pd.to_datetime(series, format="ISO8601" if source == "str" else None)
    return parsed.dt.date if target == "date" else parsed


def _cast_polars(name: str, target: str, source: str):
    import polars as pl

    column = pl.col(name)
    if source == "str" and target == "bool":
        text = column.str.strip_chars().str.to_lowercase()
        words = _TRUE + _FALSE
        meanings = [word in _TRUE for word in words]
        return text.replace_strict(words, meanings, return_dtype=pl.Boolean)
    if source == "str" and target == "date":
        return column.str.to_date()
    if source == "str" and target == "datetime":
        return column.str.to_datetime()
    types = {
        "str": pl.String,
        "int": pl.Int64,
        "float": pl.Float64,
        "bool": pl.Boolean,
        "date": pl.Date,
        "datetime": pl.Datetime,
    }
    if source == "float" and target == "int":
        column = column.fill_nan(None)
    return column.cast(types[target])


def cast(df: DataFrame, dtypes: dict[str, str]) -> DataFrame:
    """Change column types: ``str``, ``int``, ``float``, ``bool``, ``date`` or ``datetime``.

    Text dates must be ISO formatted. Casting a float to int drops the decimals.

    Examples
    --------
    >>> df.cast({"id": "str", "order_date": "date"})  # doctest: +SKIP
    """
    check_columns(df, dtypes)
    unknown = sorted(set(dtypes.values()) - set(_TYPES))
    if unknown:
        raise ValueError(f"Unknown types {unknown}; use one of {_TYPES}")
    schema = df.schema

    if df.engine == "pandas":
        native = df.native.assign(
            **{
                name: _cast_pandas(df.native[name], target, schema[name])
                for name, target in dtypes.items()
            }
        )
    elif df.engine == "polars":
        native = df.native.with_columns(
            _cast_polars(name, target, schema[name]) for name, target in dtypes.items()
        )
    else:
        names = {"str": "string", "int": "bigint", "float": "double", "bool": "boolean",
                 "date": "date", "datetime": "timestamp"}
        native = df.native
        for name, target in dtypes.items():
            native = native.withColumn(name, native[quote(name)].cast(names[target]))
    return df._new(native, f"cast({dtypes})")


def fill_missing(df: DataFrame, values: dict[str, Any]) -> DataFrame:
    """Replace nulls (and NaN) with ``{column: value}``.

    Examples
    --------
    >>> df.fill_missing({"amount": 0, "status": "unknown"})  # doctest: +SKIP
    """
    check_columns(df, values)

    if df.engine == "pandas":
        native = df.native.fillna(values)
    elif df.engine == "polars":
        import polars as pl

        schema = df.schema
        expressions = []
        for name, value in values.items():
            column = pl.col(name)
            if schema[name] == "float":
                column = column.fill_nan(None)
            expressions.append(column.fill_null(value))
        native = df.native.with_columns(expressions)
    else:
        from pyspark.sql import functions as F

        schema = df.schema
        native = df.native
        for name, value in values.items():
            column = F.col(quote(name))
            missing = column.isNull()
            if schema[name] == "float":
                missing = missing | F.isnan(column)
            native = native.withColumn(name, F.when(missing, F.lit(value)).otherwise(column))
    return df._new(native, f"fill_missing({values})")


def drop_missing(df: DataFrame, subset: str | list[str] | None = None) -> DataFrame:
    """Drop rows with a null (or NaN) in ``subset``, or in any column.

    Examples
    --------
    >>> df.drop_missing("customer_id")  # doctest: +SKIP
    """
    columns = as_list(subset) if subset is not None else df.columns
    check_columns(df, columns)

    if df.engine == "pandas":
        native = df.native.dropna(subset=columns)
    elif df.engine == "polars":
        import polars as pl

        schema = df.schema
        conditions = []
        for name in columns:
            conditions.append(pl.col(name).is_not_null())
            if schema[name] == "float":
                conditions.append(pl.col(name).is_not_nan())
        native = df.native.filter(conditions)
    else:
        native = df.native.dropna(subset=columns)
    return df._new(native, f"drop_missing({subset!r})")


def drop_duplicates(
    df: DataFrame,
    on: str | list[str] | None = None,
    order_by: str | None = None,
    keep: str = "first",
) -> DataFrame:
    """Keep one row for each distinct value of ``on`` (all columns by default).

    With ``order_by``, ``keep="first"`` keeps the lowest value and ``keep="last"``
    the highest; rows where it is null are chosen only if there is no other, and
    ties are settled by the remaining columns. Without ``order_by``, the current row
    order decides. Spark has no reliable row order, so it needs ``order_by``
    whenever ``on`` is a subset of the columns.

    Examples
    --------
    >>> df.drop_duplicates("id", order_by="updated_at", keep="last")  # doctest: +SKIP
    """
    if keep not in ("first", "last"):
        raise ValueError(f"keep must be 'first' or 'last', not {keep!r}")
    keys = as_list(on) if on is not None else df.columns
    check_columns(df, keys + ([order_by] if order_by else []))
    step = f"drop_duplicates(on={on!r}, order_by={order_by!r}, keep={keep!r})"

    order: list[str] = []
    descending: list[bool] = []
    if order_by:
        schema = df.schema
        ties = [name for name in df.columns if name != order_by and schema[name] != "other"]
        order = [order_by, *ties]
        descending = [keep == "last"] + [False] * len(ties)

    if df.engine == "pandas":
        if order_by:
            ranked = df.native.reset_index(drop=True).sort_values(
                order, ascending=[not d for d in descending], na_position="last", kind="stable"
            )
            positions = ranked.drop_duplicates(subset=keys).index.sort_values()
            native = df.native.iloc[positions]
        else:
            native = df.native.drop_duplicates(subset=keys, keep=keep)
    elif df.engine == "polars":
        import polars as pl

        if order_by:
            schema = df.schema
            sort_keys = [
                pl.col(name).fill_nan(None) if schema[name] == "float" else pl.col(name)
                for name in order
            ]
            native = (
                df.native.with_row_index("__row")
                .sort(sort_keys, descending=descending, nulls_last=True, maintain_order=True)
                .unique(subset=keys, keep="first", maintain_order=True)
                .sort("__row")
                .drop("__row")
            )
        else:
            native = df.native.unique(subset=keys, keep=keep, maintain_order=True)
    elif order_by:
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        ordering = [
            F.col(quote(name)).desc_nulls_last() if down else F.col(quote(name)).asc_nulls_last()
            for name, down in zip(order, descending)
        ]
        window = Window.partitionBy(*[F.col(quote(name)) for name in keys]).orderBy(*ordering)
        native = (
            df.native.withColumn("__row", F.row_number().over(window))
            .filter("__row = 1")
            .drop("__row")
        )
    elif set(keys) == set(df.columns):
        native = df.native.dropDuplicates()
    else:
        raise ValueError("Spark needs order_by to decide which row to keep for each key")
    return df._new(native, step)
