"""Summary statistics and correlations of numeric columns."""

from __future__ import annotations

from mostack.dataframe import DataFrame
from mostack.eda._helpers import number, report
from mostack.wrangle._helpers import quote

_STATS = ["count", "mean", "std", "min", "p25", "median", "p75", "max"]


def _numeric_columns(df: DataFrame) -> list[str]:
    return [name for name, dtype in df.schema.items() if dtype in ("int", "float")]


def _spark_number(name: str):
    from pyspark.sql import functions as F

    column = F.col(quote(name)).cast("double")
    return F.when(~F.isnan(column), column)


def _column_stats(df: DataFrame, columns: list[str]):
    if df.engine == "spark":
        from pyspark.sql import functions as F

        expressions = []
        for name in columns:
            value = _spark_number(name)
            quantiles = [
                F.percentile_approx(value, q, 1_000_000) for q in (0.25, 0.5, 0.75)
            ]
            if hasattr(F, "percentile"):  # exact, and interpolated like pandas
                quantiles = [F.percentile(value, q) for q in (0.25, 0.5, 0.75)]
            expressions += [
                F.count(value), F.avg(value), F.stddev_samp(value), F.min(value),
                *quantiles, F.max(value),
            ]
        if not expressions:
            return
        row = df.native.agg(*[e.alias(f"c{i}") for i, e in enumerate(expressions)]).collect()[0]
        for i in range(len(columns)):
            yield [row[i * len(_STATS) + j] for j in range(len(_STATS))]
        return

    for name in columns:
        if df.engine == "pandas":
            values = df.native[name].dropna().astype("float64")
            quantiles = [values.quantile(q) for q in (0.25, 0.5, 0.75)]
        else:
            values = df.native[name].cast(float).fill_nan(None).drop_nulls()
            quantiles = [values.quantile(q, "linear") for q in (0.25, 0.5, 0.75)]
        yield [len(values), values.mean(), values.std(), values.min(), *quantiles, values.max()]


def summarize(df: DataFrame) -> DataFrame:
    """One row of statistics for each numeric column.

    ``std`` is the sample standard deviation; percentiles are interpolated. Spark
    versions before 3.5 give approximate percentiles.

    Examples
    --------
    >>> summarize(df)  # doctest: +SKIP
    """
    columns = _numeric_columns(df)
    data: dict[str, list] = {name: [] for name in ["column", *_STATS]}
    for name, stats in zip(columns, _column_stats(df, columns)):
        data["column"].append(name)
        for stat, value in zip(_STATS, stats):
            data[stat].append(int(value) if stat == "count" else number(value))
    types = {"column": "str", **{stat: "float" for stat in _STATS}, "count": "int"}
    return report(data, types, df, "summarize()")


def _pair_correlations(df: DataFrame, pairs: list[tuple[str, str]]) -> list[float | None]:
    if df.engine == "spark":
        from pyspark.sql import functions as F

        expressions = []
        for i, (a, b) in enumerate(pairs):
            x, y = _spark_number(a), _spark_number(b)
            both = x.isNotNull() & y.isNotNull()
            expressions.append(F.corr(F.when(both, x), F.when(both, y)).alias(f"c{i}"))
        if not expressions:
            return []
        return [number(value) for value in df.native.agg(*expressions).collect()[0]]

    results = []
    for a, b in pairs:
        if df.engine == "pandas":
            x = df.native[a].astype("float64")
            results.append(number(x.corr(df.native[b].astype("float64"))))
        else:
            import polars as pl

            x, y = pl.col(a).cast(float).fill_nan(None), pl.col(b).cast(float).fill_nan(None)
            both = df.native.select(x.alias("x"), y.alias("y")).drop_nulls()
            value = both.select(pl.corr("x", "y")).item() if both.height > 1 else None
            results.append(number(value))
    return results


def correlations(df: DataFrame, target: str | None = None) -> DataFrame:
    """Pearson correlations between numeric columns.

    Without ``target``, returns the full matrix. With it, returns the other columns
    ordered from the strongest relationship to the weakest, either sign.

    Examples
    --------
    >>> correlations(df, target="revenue")  # doctest: +SKIP
    """
    columns = _numeric_columns(df)
    if target is None:
        pairs = [(a, b) for i, a in enumerate(columns) for b in columns[i:]]
        values = dict(zip(pairs, _pair_correlations(df, pairs)))
        data = {"column": columns}
        for b in columns:
            data[b] = [values.get((a, b), values.get((b, a))) for a in columns]
        types = {"column": "str", **{name: "float" for name in columns}}
        return report(data, types, df, "correlations()")

    if target not in columns:
        raise ValueError(f"target {target!r} is not a numeric column. Numeric: {columns}")
    others = [name for name in columns if name != target]
    values = _pair_correlations(df, [(name, target) for name in others])
    ranked = sorted(
        zip(others, values), key=lambda item: -1 if item[1] is None else abs(item[1]), reverse=True
    )
    data = {"column": [n for n, _ in ranked], "correlation": [v for _, v in ranked]}
    types = {"column": "str", "correlation": "float"}
    return report(data, types, df, f"correlations(target={target!r})")
