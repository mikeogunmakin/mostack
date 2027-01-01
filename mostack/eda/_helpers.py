from __future__ import annotations

from mostack.dataframe import DataFrame


def report(data: dict[str, list], types: dict[str, str], like: DataFrame, step: str) -> DataFrame:
    """Build a result table in the same engine as the DataFrame it describes."""
    import polars as pl

    dtypes = {"str": pl.String, "int": pl.Int64, "float": pl.Float64}
    table = pl.DataFrame(data, schema={name: dtypes[types[name]] for name in data})
    result = DataFrame(table, "polars")._to(like.engine)
    return DataFrame(result.native, like.engine, like.source, [*like.history, step])


def number(value) -> float | None:
    """A float, or None for null and NaN."""
    if value is None or value != value:
        return None
    return float(value)
