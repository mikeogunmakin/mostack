"""The ``DataFrame`` adapter around a pandas, Polars or PySpark DataFrame."""

from __future__ import annotations

import builtins
import sys
from typing import Any, Callable

from mostack.ingest.env import get_spark, is_databricks
from mostack.wrangle import cleaning, reshape

_SPARK_TYPES = {
    "tinyint": "int",
    "smallint": "int",
    "int": "int",
    "bigint": "int",
    "float": "float",
    "double": "float",
    "string": "str",
    "boolean": "bool",
    "date": "date",
    "timestamp": "datetime",
    "timestamp_ntz": "datetime",
}
_PANDAS_OBJECT_TYPES = {
    "string": "str",
    "empty": "str",
    "integer": "int",
    "floating": "float",
    "decimal": "float",
    "boolean": "bool",
    "date": "date",
    "datetime": "datetime",
}


def _pandas_type(series) -> str:
    import pandas as pd

    types = pd.api.types
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return _PANDAS_OBJECT_TYPES.get(types.infer_dtype(dtype.categories), "other")
    if types.is_bool_dtype(dtype):
        return "bool"
    if types.is_integer_dtype(dtype):
        return "int"
    if types.is_float_dtype(dtype):
        return "float"
    if types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if types.is_object_dtype(dtype) or types.is_string_dtype(dtype):
        return _PANDAS_OBJECT_TYPES.get(types.infer_dtype(series, skipna=True), "other")
    return "other"


def _polars_type(dtype) -> str:
    import polars as pl

    if dtype.is_integer():
        return "int"
    if dtype.is_float() or dtype.is_decimal():
        return "float"
    if dtype in (pl.String, pl.Categorical, pl.Enum):
        return "str"
    if dtype == pl.Boolean:
        return "bool"
    if dtype == pl.Date:
        return "date"
    if dtype == pl.Datetime:
        return "datetime"
    return "other"


def _polars_to_spark(frame):
    spark = get_spark()
    if int(spark.version.split(".")[0]) >= 4:
        return spark.createDataFrame(frame.to_arrow())
    # Spark 3 cannot take Arrow; rows keep nulls as nulls, unlike pandas NaN
    names = {"int": "bigint", "float": "double", "str": "string", "bool": "boolean",
             "date": "date", "datetime": "timestamp"}
    schema = ", ".join(
        f"`{name}` {names.get(_polars_type(dtype), 'string')}"
        for name, dtype in frame.schema.items()
    )
    return spark.createDataFrame(frame.rows(), schema)


class DataFrame:
    """A pandas, Polars or PySpark DataFrame with a shared set of methods.

    Transformations return a new ``DataFrame``; the one you call them on is never
    changed. Use ``native`` to work with the underlying library directly.

    Examples
    --------
    >>> df = wrap(raw).clean_columns().filter("amount > 0")  # doctest: +SKIP
    >>> df.native  # the pandas, Polars or PySpark object  # doctest: +SKIP
    """

    def __init__(
        self,
        native: Any,
        engine: str,
        source: str | None = None,
        history: list[str] | None = None,
    ):
        self.native = native
        self.engine = engine
        self.source = source
        self.history = list(history or [])

    def _new(self, native, step: str, engine: str | None = None) -> DataFrame:
        return DataFrame(native, engine or self.engine, self.source, [*self.history, step])

    def __repr__(self) -> str:
        return f"DataFrame(engine={self.engine!r}, source={self.source!r}, columns={self.columns})"

    # metadata ---------------------------------------------------------------

    @property
    def columns(self) -> list[str]:
        """Current column names."""
        return list(self.native.columns)

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, columns)``. On Spark this runs a count."""
        if self.engine == "spark":
            return self.native.count(), len(self.columns)
        return tuple(self.native.shape)

    @property
    def schema(self) -> dict[str, str]:
        """Column types as str, int, float, bool, date, datetime or other."""
        if self.engine == "pandas":
            return {name: _pandas_type(self.native[name]) for name in self.columns}
        if self.engine == "polars":
            return {name: _polars_type(dtype) for name, dtype in self.native.schema.items()}
        return {
            name: "float" if dtype.startswith("decimal") else
            "str" if dtype.startswith(("varchar", "char")) else
            _SPARK_TYPES.get(dtype, "other")
            for name, dtype in self.native.dtypes
        }

    # inspection -------------------------------------------------------------

    def pipe(self, func: Callable, *args, **kwargs):
        """Return ``func(self, *args, **kwargs)``, to use your own functions mid-chain."""
        return func(self, *args, **kwargs)

    def preview(self, n: int = 5) -> DataFrame:
        """Show the first ``n`` rows and return ``self``, so a chain can continue."""
        head = self.native.limit(n) if self.engine == "spark" else self.native.head(n)
        display = getattr(builtins, "display", None)
        if is_databricks() and display:
            display(head)
        elif self.engine == "spark":
            head.show(n, truncate=False)
        elif self.engine == "polars":
            import polars as pl

            # some Windows consoles cannot print Polars' box-drawing characters
            plain = not (sys.stdout.encoding or "").lower().startswith("utf")
            with pl.Config(tbl_rows=n, tbl_cols=-1, ascii_tables=plain):
                print(head)
        else:
            print(head.to_string())
        return self

    def log_shape(self, label: str = "") -> DataFrame:
        """Print ``[label] rows x cols`` and return ``self``."""
        rows, cols = self.shape
        prefix = f"[{label}] " if label else ""
        print(f"{prefix}{rows:,} x {cols}")
        return self

    # engine conversion ------------------------------------------------------

    def to_pandas(self) -> DataFrame:
        """Convert to a pandas-backed DataFrame."""
        if self.engine == "pandas":
            return self
        if self.engine == "spark":
            native = self.native.toPandas()
        else:
            native = self.native.to_pandas(date_as_object=True)  # dates stay dates
        return self._new(native, "to_pandas()", "pandas")

    def to_polars(self) -> DataFrame:
        """Convert to a Polars-backed DataFrame."""
        if self.engine == "polars":
            return self
        import polars as pl

        if self.engine == "pandas":
            native = pl.from_pandas(self.native)
        elif hasattr(self.native, "toArrow"):
            native = pl.from_arrow(self.native.toArrow())
        else:
            native = pl.from_pandas(self.native.toPandas())
        return self._new(native, "to_polars()", "polars")

    def to_spark(self) -> DataFrame:
        """Convert to a Spark-backed DataFrame. The data must fit in memory."""
        if self.engine == "spark":
            return self
        native = _polars_to_spark(self.to_polars().native)
        return self._new(native, "to_spark()", "spark")

    def _to(self, engine: str) -> DataFrame:
        return getattr(self, f"to_{engine}")()

    # wrangling, shared with mostack.wrangle ---------------------------------

    clean_columns = cleaning.clean_columns
    rename = cleaning.rename
    cast = cleaning.cast
    fill_missing = cleaning.fill_missing
    drop_missing = cleaning.drop_missing
    drop_duplicates = cleaning.drop_duplicates
    select = reshape.select
    drop = reshape.drop
    filter = reshape.filter
    add_column = reshape.add_column
    join = reshape.join
    group_agg = reshape.group_agg
    sort = reshape.sort


def wrap(data: Any, source: str | None = None) -> DataFrame:
    """Wrap a pandas, Polars or PySpark DataFrame.

    Examples
    --------
    >>> df = wrap(pandas_df, source="sales.csv")  # doctest: +SKIP
    """
    if isinstance(data, DataFrame):
        if source is None:
            return data
        return DataFrame(data.native, data.engine, source, data.history)

    library = type(data).__module__.split(".")[0]
    engine = {"pandas": "pandas", "polars": "polars", "pyspark": "spark"}.get(library)
    if engine is None or type(data).__name__ != "DataFrame":
        raise TypeError(
            f"Expected a pandas, Polars or PySpark DataFrame, not {type(data).__name__}. "
            "Call .collect() on a Polars LazyFrame first."
        )
    return DataFrame(data, engine, source)


def concat(dfs: list[DataFrame]) -> DataFrame:
    """Stack DataFrames by column name, in the engine of the first one.

    Columns missing from some inputs are filled with nulls.

    Examples
    --------
    >>> year = concat([january, february])  # doctest: +SKIP
    """
    if not dfs:
        raise ValueError("concat needs at least one DataFrame")
    engine = dfs[0].engine
    natives = [df._to(engine).native for df in dfs]

    if engine == "pandas":
        import pandas as pd

        native = pd.concat(natives, ignore_index=True)
    elif engine == "polars":
        import polars as pl

        native = pl.concat(natives, how="diagonal_relaxed")
    else:
        native = natives[0]
        for other in natives[1:]:
            native = native.unionByName(other, allowMissingColumns=True)

    sources = {df.source for df in dfs}
    source = sources.pop() if len(sources) == 1 else None
    return DataFrame(native, engine, source, [*dfs[0].history, f"concat({len(dfs)} frames)"])
