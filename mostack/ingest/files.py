"""File loaders for local paths, Databricks Volumes and DBFS, and cloud storage.

Paths are always plain strings: ``pathlib.Path`` would turn ``s3://bucket`` into
``s3:/bucket`` and break the readers.
"""

from __future__ import annotations

from mostack.ingest._helpers import _wrap, from_pandas, from_spark, parse_dates, require
from mostack.ingest.env import get_spark, is_databricks, resolve_engine

_CLOUD_PREFIXES = ("s3://", "s3a://", "abfs://", "abfss://", "wasbs://", "gs://")


def _is_cloud(path: str) -> bool:
    return path.startswith(_CLOUD_PREFIXES)


def _local_path(path: str) -> str:
    """Translate ``dbfs:/`` to the ``/dbfs/`` mount that pandas and Polars can open."""
    if is_databricks() and path.startswith("dbfs:/"):
        return "/dbfs/" + path.removeprefix("dbfs:/").lstrip("/")
    return path


def _read_engine(path: str, engine: str, kwargs: dict) -> str:
    """Pick the engine that does the reading.

    On Databricks, cloud paths are read by Spark even for pandas or Polars, so that
    Unity Catalog permissions apply.
    """
    if engine != "spark" and is_databricks() and _is_cloud(path):
        if kwargs:
            raise ValueError(
                f"{sorted(kwargs)} cannot be used here: Databricks reads cloud paths with "
                "Spark. Use engine='spark' to pass Spark reader options."
            )
        return "spark"
    return engine


def _finish(df, path, read_engine, engine, columns, limit, date_columns, date_format=None):
    """Select columns, apply the row limit, convert, parse dates and wrap."""
    if read_engine == "spark":
        if columns:
            df = df.select(*columns)
        if limit is not None:
            df = df.limit(limit)
        df = from_spark(df, engine)
    else:
        if columns:
            df = df[columns] if read_engine == "pandas" else df.select(columns)
        if limit is not None:
            df = df.head(limit)
    return _wrap(parse_dates(df, date_columns, date_format, engine), engine, path)


def _number_columns(df, engine: str):
    """Name the columns of a headerless file ``column_1``, ``column_2``... on every engine."""
    names = [f"column_{i}" for i in range(1, len(df.columns) + 1)]
    if engine == "spark":
        return df.toDF(*names)
    if engine == "pandas":
        return df.set_axis(names, axis=1)
    return df.rename(dict(zip(df.columns, names)))


def from_csv(
    path: str,
    engine: str = "auto",
    header: bool = True,
    sep: str = ",",
    columns: list[str] | None = None,
    null_values: str | list[str] | None = None,
    encoding: str = "utf-8",
    date_columns: list[str] | None = None,
    date_format: str | None = None,
    limit: int | None = None,
    **kwargs,
):
    """Read a CSV file.

    With ``header=False`` the columns are named ``column_1``, ``column_2`` and so on.
    Spark accepts only one value in ``null_values``. Extra keyword arguments go to
    the engine's own reader.

    Examples
    --------
    >>> from_csv("data/sales.csv", date_columns=["order_date"])  # doctest: +SKIP
    >>> from_csv("sales.csv", sep=";", null_values="n/a", limit=100)  # doctest: +SKIP
    """
    engine = resolve_engine(engine)
    read_engine = _read_engine(path, engine, kwargs)
    if isinstance(null_values, str):
        null_values = [null_values]

    if read_engine == "spark":
        if null_values and len(null_values) > 1:
            raise ValueError("Spark accepts only one value in null_values")
        options = {"header": header, "sep": sep, "inferSchema": True, "encoding": encoding}
        if null_values:
            options["nullValue"] = null_values[0]
        df = get_spark().read.options(**(options | kwargs)).csv(path)
    elif read_engine == "pandas":
        options = {
            "header": 0 if header else None,
            "sep": sep,
            "usecols": columns if header else None,
            "na_values": null_values,
            "encoding": encoding,
            "nrows": limit,
        }
        df = require("pandas").read_csv(_local_path(path), **(options | kwargs))
    else:
        options = {
            "has_header": header,
            "separator": sep,
            "columns": columns if header else None,
            "null_values": null_values,
            "encoding": "utf8" if encoding.lower() == "utf-8" else encoding,
            "n_rows": limit,
            # infer types from the whole file, as the other engines do
            "infer_schema_length": None,
        }
        df = require("polars").read_csv(_local_path(path), **(options | kwargs))

    if not header:
        df = _number_columns(df, read_engine)
    return _finish(df, path, read_engine, engine, columns, limit, date_columns, date_format)


def from_parquet(
    path: str,
    engine: str = "auto",
    columns: list[str] | None = None,
    date_columns: list[str] | None = None,
    limit: int | None = None,
    **kwargs,
):
    """Read a Parquet file or folder.

    Examples
    --------
    >>> from_parquet("/Volumes/main/raw_data/landing/events.parquet")  # doctest: +SKIP
    >>> from_parquet("s3://bucket/events.parquet", columns=["id"])  # doctest: +SKIP
    """
    engine = resolve_engine(engine)
    read_engine = _read_engine(path, engine, kwargs)

    if read_engine == "spark":
        df = get_spark().read.options(**kwargs).parquet(path)
    elif read_engine == "pandas":
        df = require("pandas").read_parquet(_local_path(path), columns=columns, **kwargs)
    else:
        options = {"columns": columns, "n_rows": limit}
        df = require("polars").read_parquet(_local_path(path), **(options | kwargs))

    return _finish(df, path, read_engine, engine, columns, limit, date_columns)


def from_json(
    path: str,
    engine: str = "auto",
    lines: bool = False,
    columns: list[str] | None = None,
    date_columns: list[str] | None = None,
    date_format: str | None = None,
    limit: int | None = None,
    **kwargs,
):
    """Read a JSON file: an array of records, or one object per line with ``lines=True``.

    Examples
    --------
    >>> from_json("data/users.json")  # doctest: +SKIP
    >>> from_json("logs.json", lines=True, date_columns=["ts"])  # doctest: +SKIP
    """
    engine = resolve_engine(engine)
    read_engine = _read_engine(path, engine, kwargs)

    if read_engine == "spark":
        df = get_spark().read.options(**({"multiLine": not lines} | kwargs)).json(path)
    elif read_engine == "pandas":
        # dtype=False: dates are parsed only when asked for, as on the other engines
        options = {"lines": lines, "dtype": False}
        df = require("pandas").read_json(_local_path(path), **(options | kwargs))
    else:
        pl = require("polars")
        reader = pl.read_ndjson if lines else pl.read_json
        df = reader(_local_path(path), **kwargs)

    return _finish(df, path, read_engine, engine, columns, limit, date_columns, date_format)


def from_excel(
    path: str,
    engine: str = "auto",
    sheet_name: int | str = 0,
    header: bool = True,
    columns: list[str] | None = None,
    date_columns: list[str] | None = None,
    date_format: str | None = None,
    limit: int | None = None,
    **kwargs,
):
    """Read one sheet of an Excel file. ``sheet_name`` is a name or a 0-based position.

    With Spark the sheet is read with pandas and converted, so the path must be a
    local, Volumes or DBFS path.

    Examples
    --------
    >>> from_excel("budget.xlsx", sheet_name="2026")  # doctest: +SKIP
    """
    engine = resolve_engine(engine)
    if _is_cloud(path) and (is_databricks() or engine == "spark"):
        raise ValueError("Excel cannot be read from a cloud URI here; copy it to a Volume first")

    if engine == "polars":
        pl = require("polars")
        require("fastexcel")
        sheet = {"sheet_name": sheet_name}
        if isinstance(sheet_name, int):
            sheet = {"sheet_id": sheet_name + 1}
        df = pl.read_excel(_local_path(path), has_header=header, **sheet, **kwargs)
    else:
        require("openpyxl")
        options = {"sheet_name": sheet_name, "header": 0 if header else None, "nrows": limit}
        df = require("pandas").read_excel(_local_path(path), **(options | kwargs))

    read_engine = "polars" if engine == "polars" else "pandas"
    if not header:
        df = _number_columns(df, read_engine)
    if engine == "spark":
        # select and limit while still in pandas, then hand over to Spark
        if columns:
            df = df[columns]
        if limit is not None:
            df = df.head(limit)
        spark_df = from_pandas(df, "spark")
        return _wrap(parse_dates(spark_df, date_columns, date_format, engine), engine, path)
    return _finish(df, path, read_engine, engine, columns, limit, date_columns, date_format)


def from_delta(
    path: str,
    engine: str = "auto",
    columns: list[str] | None = None,
    version: int | None = None,
    date_columns: list[str] | None = None,
    limit: int | None = None,
    **kwargs,
):
    """Read a Delta folder, optionally as it was at an earlier ``version``.

    For a table registered in a catalog, use ``from_table``.

    Examples
    --------
    >>> from_delta("abfss://lake@account.dfs.core.windows.net/sales")  # doctest: +SKIP
    >>> from_delta("data/sales_delta", version=3)  # doctest: +SKIP
    """
    engine = resolve_engine(engine)
    read_engine = _read_engine(path, engine, kwargs)

    if read_engine == "spark":
        options = dict(kwargs)
        if version is not None:
            options["versionAsOf"] = version
        df = get_spark().read.format("delta").options(**options).load(path)
    else:
        # pandas goes through Polars too: deltalake's own pandas reader is deprecated
        pl = require("polars")
        require("deltalake")
        df = pl.read_delta(_local_path(path), version=version, columns=columns, **kwargs)
        if read_engine == "pandas":
            df = df.to_pandas(date_as_object=True)

    return _finish(df, path, read_engine, engine, columns, limit, date_columns)


_READERS = {
    "csv": from_csv,
    "parquet": from_parquet,
    "json": from_json,
    "xlsx": from_excel,
    "delta": from_delta,
}


def from_file(path: str, engine: str = "auto", **kwargs):
    """Read a file, choosing the reader from its extension.

    Takes the arguments of that reader. Delta folders usually have no extension,
    so use ``from_delta`` for them.

    Examples
    --------
    >>> from_file("data/sales.csv", limit=10)  # doctest: +SKIP
    """
    name = path.rstrip("/").rsplit("/", 1)[-1]
    extension = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if extension not in _READERS:
        supported = ", ".join(f".{item}" for item in _READERS)
        raise ValueError(
            f"Cannot tell the file type of {path!r}. Supported: {supported}. "
            "For a Delta folder, use from_delta."
        )
    return _READERS[extension](path, engine=engine, **kwargs)
