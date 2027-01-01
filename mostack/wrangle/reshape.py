"""Selecting, filtering, joining, aggregating and sorting."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mostack.wrangle._helpers import as_list, check_columns, quote

if TYPE_CHECKING:
    from mostack.dataframe import DataFrame

_JOINS = ("inner", "left", "right", "full", "semi", "anti")
_AGGREGATIONS = ("sum", "mean", "min", "max", "median", "count", "nunique")


def select(df: DataFrame, columns: list[str]) -> DataFrame:
    """Keep only ``columns``, in that order.

    Examples
    --------
    >>> df.select(["id", "amount"])  # doctest: +SKIP
    """
    columns = as_list(columns)
    check_columns(df, columns)
    if df.engine == "pandas":
        native = df.native[columns]
    elif df.engine == "polars":
        native = df.native.select(columns)
    else:
        native = df.native.select(*[quote(name) for name in columns])
    return df._new(native, f"select({columns})")


def drop(df: DataFrame, columns: list[str]) -> DataFrame:
    """Remove ``columns``.

    Examples
    --------
    >>> df.drop(["internal_note"])  # doctest: +SKIP
    """
    columns = as_list(columns)
    check_columns(df, columns)
    if df.engine == "pandas":
        native = df.native.drop(columns=columns)
    elif df.engine == "polars":
        native = df.native.drop(columns)
    else:
        native = df.native.drop(*columns)
    return df._new(native, f"drop({columns})")


def _evaluate_on_pandas(frame, expr: str):
    """Evaluate a SQL expression on a pandas DataFrame with Polars' SQL engine."""
    import polars as pl

    expression = pl.sql_expr(expr)
    # a column used twice is listed twice, so keep one of each
    names = list(dict.fromkeys(expression.meta.root_names())) or list(frame.columns[:1])
    # only the columns used are converted, so other column types cannot get in the way
    used = pl.from_pandas(frame[names])
    result = used.with_columns(expression.alias("__result"))["__result"].to_pandas()
    result.index = frame.index
    return result


def filter(df: DataFrame, expr: str) -> DataFrame:
    """Keep the rows that match a SQL condition.

    Stick to common SQL (``=``, ``AND``, ``OR``, ``IN``, ``IS NULL``), which all
    three engines read the same way.

    Examples
    --------
    >>> df.filter("amount > 0 AND status = 'paid'")  # doctest: +SKIP
    """
    if df.engine == "pandas":
        mask = _evaluate_on_pandas(df.native, expr)
        native = df.native[mask.fillna(False).astype(bool).to_numpy()]
    elif df.engine == "polars":
        import polars as pl

        native = df.native.filter(pl.sql_expr(expr))
    else:
        native = df.native.filter(expr)
    return df._new(native, f"filter({expr!r})")


def add_column(df: DataFrame, name: str, expr: str) -> DataFrame:
    """Add or replace a column, calculated with a SQL expression.

    Examples
    --------
    >>> df.add_column("total", "price * quantity")  # doctest: +SKIP
    """
    if df.engine == "pandas":
        native = df.native.assign(**{name: _evaluate_on_pandas(df.native, expr)})
    elif df.engine == "polars":
        import polars as pl

        native = df.native.with_columns(pl.sql_expr(expr).alias(name))
    else:
        from pyspark.sql import functions as F

        native = df.native.withColumn(name, F.expr(expr))
    return df._new(native, f"add_column({name!r}, {expr!r})")


def _join_pandas(left, right, keys: list[str], how: str):
    """Join pandas frames, matching rows with Polars so that null keys never match."""
    import pandas as pd
    import polars as pl

    left = left.reset_index(drop=True)
    right = right.reset_index(drop=True)
    left_keys = pl.from_pandas(left[keys]).with_row_index("__left")
    right_keys = pl.from_pandas(right[keys]).with_row_index("__right")

    if how in ("semi", "anti"):
        rows = left_keys.join(right_keys, on=keys, how=how)["__left"].sort()
        return left.iloc[rows.to_numpy()].reset_index(drop=True)

    pairs = left_keys.join(right_keys, on=keys, how=how, coalesce=True)
    pairs = pairs.sort(["__left", "__right"], nulls_last=True)
    left_rows = pairs["__left"].cast(pl.Int64).fill_null(-1).to_numpy()
    right_rows = pairs["__right"].cast(pl.Int64).fill_null(-1).to_numpy()

    # row -1 does not exist, so reindex fills those rows with nulls
    result = left.reindex(left_rows).reset_index(drop=True)
    other = right.reindex(right_rows).reset_index(drop=True)
    if how in ("right", "full"):
        for key in keys:
            result[key] = result[key].where(left_rows >= 0, other[key])
    return pd.concat([result, other.drop(columns=keys)], axis=1)


def join(
    df: DataFrame,
    other: DataFrame,
    on: str | list[str] | dict[str, str],
    how: str = "left",
) -> DataFrame:
    """Join to ``other``, which is converted to this DataFrame's engine if needed.

    ``on`` is a column name, a list of names, or ``{left_name: right_name}``. Key
    columns appear once, under the left names. Other columns present on both sides
    get ``_right`` on the right one. Null keys never match.

    Examples
    --------
    >>> orders.join(customers, on="customer_id")  # doctest: +SKIP
    >>> orders.join(customers, on={"customer_id": "id"}, how="inner")  # doctest: +SKIP
    """
    if how not in _JOINS:
        raise ValueError(f"how must be one of {_JOINS}, not {how!r}")
    pairs = on if isinstance(on, dict) else {name: name for name in as_list(on)}
    check_columns(df, pairs.keys())
    check_columns(other, pairs.values())
    other = other._to(df.engine)

    right_to_left = {right: left for left, right in pairs.items()}
    names = {}
    for column in other.columns:
        if column in right_to_left:
            names[column] = right_to_left[column]
        elif column in df.columns or column in pairs:
            names[column] = f"{column}_right"
        else:
            names[column] = column
    if len(set(names.values())) != len(names) or set(names.values()) & (
        set(df.columns) - set(pairs)
    ):
        raise ValueError("join would create duplicate column names; rename them first")

    keys = list(pairs)
    extra = [name for name in names.values() if name not in keys]
    ordered = df.columns if how in ("semi", "anti") else df.columns + extra

    if df.engine == "pandas":
        right = other.native.set_axis(list(names.values()), axis=1)
        native = _join_pandas(df.native, right, keys, how)[ordered]
    elif df.engine == "polars":
        right = other.native.rename(names)
        coalesce = {} if how in ("semi", "anti") else {"coalesce": True}
        native = df.native.join(right, on=keys, how=how, **coalesce).select(ordered)
    else:
        right = other.native.toDF(*names.values())
        spark_how = {"semi": "left_semi", "anti": "left_anti"}.get(how, how)
        native = df.native.join(right, on=keys, how=spark_how)
        native = native.select(*[quote(name) for name in ordered])
    return df._new(native, f"join(on={on!r}, how={how!r})")


def _metric_specs(metrics: dict, by: list[str]) -> dict[str, tuple[str, str]]:
    specs = {}
    for name, value in metrics.items():
        column, function = (name, value) if isinstance(value, str) else value
        if function not in _AGGREGATIONS:
            raise ValueError(f"Unknown aggregation {function!r}; use one of {_AGGREGATIONS}")
        if name in by:
            raise ValueError(f"{name!r} is a group column; name it ('new': ({column!r}, ...))")
        specs[name] = (column, function)
    return specs


def _aggregate_pandas(frame, by, specs):
    import pandas as pd

    groups = frame.groupby(by, dropna=False, sort=False, observed=True)
    results = {}
    for name, (column, function) in specs.items():
        if function == "sum":
            results[name] = groups[column].sum(min_count=1)
        else:
            results[name] = getattr(groups[column], function)()
    return pd.DataFrame(results).reset_index()


def _aggregate_polars(df, by, specs):
    import polars as pl

    schema = df.schema
    expressions = []
    for name, (column, function) in specs.items():
        values = pl.col(column)
        if schema[column] == "float":
            values = values.fill_nan(None)
        if function == "sum":
            result = pl.when(values.count() > 0).then(values.sum())
        elif function == "count":
            result = values.count().cast(pl.Int64)
        elif function == "nunique":
            result = values.drop_nulls().n_unique().cast(pl.Int64)
        else:
            result = getattr(values, function)()
        expressions.append(result.alias(name))
    return df.native.group_by(by, maintain_order=True).agg(expressions)


def _aggregate_spark(df, by, specs):
    from pyspark.sql import functions as F

    schema = df.schema
    expressions = []
    for name, (column, function) in specs.items():
        values = F.col(quote(column))
        if schema[column] == "float":
            values = F.when(~F.isnan(values), values)
        if function == "median":
            result = F.percentile_approx(values, 0.5, 1_000_000)
            if hasattr(F, "median"):
                result = F.median(values)
        elif function == "nunique":
            result = F.count_distinct(values)
        else:
            result = getattr(F, "avg" if function == "mean" else function)(values)
        expressions.append(result.alias(name))
    return df.native.groupBy(*[quote(key) for key in by]).agg(*expressions)


def group_agg(
    df: DataFrame,
    by: str | list[str],
    metrics: dict[str, str | tuple[str, str]],
) -> DataFrame:
    """Group by ``by`` and aggregate.

    ``{"amount": "sum"}`` keeps the column name and ``{"total": ("amount", "sum")}``
    renames it. Functions: sum, mean, min, max, median, count, nunique. Nulls are
    ignored, null groups are kept, and the sum of only nulls is null.

    Examples
    --------
    >>> df.group_agg("country", {"amount": "sum", "id": "count"})  # doctest: +SKIP
    """
    by = as_list(by)
    specs = _metric_specs(metrics, by)
    check_columns(df, by + [column for column, _ in specs.values()])

    if df.engine == "pandas":
        native = _aggregate_pandas(df.native, by, specs)
    elif df.engine == "polars":
        native = _aggregate_polars(df, by, specs)
    else:
        native = _aggregate_spark(df, by, specs)
    return df._new(native, f"group_agg(by={by}, metrics={metrics})")


def sort(df: DataFrame, by: str | list[str], descending: bool = False) -> DataFrame:
    """Sort by one or more columns, with nulls last.

    Examples
    --------
    >>> df.sort("amount", descending=True)  # doctest: +SKIP
    """
    columns = as_list(by)
    check_columns(df, columns)
    if df.engine == "pandas":
        native = df.native.sort_values(
            columns, ascending=not descending, na_position="last", kind="stable"
        )
    elif df.engine == "polars":
        native = df.native.sort(
            columns, descending=descending, nulls_last=True, maintain_order=True
        )
    else:
        from pyspark.sql import functions as F

        native = df.native.orderBy(
            *[
                F.col(quote(name)).desc_nulls_last()
                if descending
                else F.col(quote(name)).asc_nulls_last()
                for name in columns
            ]
        )
    return df._new(native, f"sort({columns}, descending={descending})")
