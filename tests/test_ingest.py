import builtins
import datetime as dt
import json
import sys
from unittest.mock import MagicMock

import pandas as pd
import polars as pl
import pytest

from mostack import ingest
from mostack.ingest import apis, env, files, sql, tables
from mostack.ingest.env import resolve_engine

LOCAL_ENGINES = ["pandas", "polars"]


@pytest.fixture(autouse=True)
def local_environment(monkeypatch):
    monkeypatch.delenv("DATABRICKS_RUNTIME_VERSION", raising=False)


@pytest.fixture
def databricks(monkeypatch):
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "16.4")


@pytest.fixture
def spark(monkeypatch):
    """A stand-in Spark session used by every loader."""
    session = MagicMock()
    for module in (files, tables, sql):
        monkeypatch.setattr(module, "get_spark", lambda *a, **k: session)
    return session


def rows(df) -> list[dict]:
    df = df.native
    return df.to_dict("records") if isinstance(df, pd.DataFrame) else df.to_dicts()


# environment ----------------------------------------------------------------


def test_resolve_engine_locally():
    assert resolve_engine() == "polars"
    assert resolve_engine("pandas") == "pandas"
    assert not ingest.is_databricks()


def test_resolve_engine_on_databricks(databricks):
    assert resolve_engine("auto") == "spark"
    assert resolve_engine("polars") == "polars"


def test_resolve_engine_rejects_unknown():
    with pytest.raises(ValueError, match="engine must be"):
        resolve_engine("dask")


def test_missing_pyspark_message(monkeypatch):
    real_import = builtins.__import__

    def no_pyspark(name, *args, **kwargs):
        if name.startswith("pyspark"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pyspark)
    with pytest.raises(ImportError, match=r"mostack\[spark\].*(.|\n)*engine=\"polars\""):
        env.get_spark()
    with pytest.raises(ImportError) as error:
        ingest.from_table("a.b.c")
    assert "engine=" not in str(error.value)


def test_missing_package_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "polars", None)
    with pytest.raises(ImportError, match="pip install polars"):
        ingest.from_csv("any.csv")


# files ----------------------------------------------------------------------


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text("id;day;amount\n1;31/01/2026;10\n2;01/02/2026;n/a\n3;02/02/2026;7.5\n")
    return str(path)


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_from_csv_arguments(csv_path, engine):
    df = ingest.from_csv(
        csv_path,
        engine=engine,
        sep=";",
        columns=["day", "id"],
        date_columns=["day"],
        date_format="%d/%m/%Y",
        limit=2,
    )

    assert list(df.columns) == ["day", "id"]
    assert rows(df) == [
        {"day": dt.datetime(2026, 1, 31), "id": 1},
        {"day": dt.datetime(2026, 2, 1), "id": 2},
    ]


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_from_csv_null_values(csv_path, engine):
    df = ingest.from_csv(csv_path, engine=engine, sep=";", null_values="n/a")

    assert df.native["amount"].sum() == 17.5
    amount = df.native["amount"]
    assert (amount.isna().sum() if engine == "pandas" else amount.null_count()) == 1


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_from_csv_without_header(tmp_path, engine):
    path = tmp_path / "plain.csv"
    path.write_text("1,a\n2,b\n")

    df = ingest.from_csv(str(path), engine=engine, header=False, columns=["column_2"])

    assert rows(df) == [{"column_2": "a"}, {"column_2": "b"}]


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_from_parquet(tmp_path, engine):
    path = str(tmp_path / "events.parquet")
    pl.DataFrame({"id": [1, 2, 3], "day": ["2026-01-01"] * 3}).write_parquet(path)

    df = ingest.from_parquet(path, engine=engine, columns=["day"], date_columns=["day"], limit=1)

    assert isinstance(df.native, pd.DataFrame if engine == "pandas" else pl.DataFrame)
    assert rows(df) == [{"day": dt.datetime(2026, 1, 1)}]


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
@pytest.mark.parametrize("lines", [False, True])
def test_from_json(tmp_path, engine, lines):
    records = [{"id": 1, "created_at": "2026-03-04T05:06:07"}, {"id": 2, "created_at": None}]
    path = tmp_path / "users.json"
    text = "\n".join(map(json.dumps, records)) if lines else json.dumps(records)
    path.write_text(text)

    df = ingest.from_json(
        str(path), engine=engine, lines=lines, date_columns=["created_at"], limit=1
    )

    assert rows(df) == [{"id": 1, "created_at": dt.datetime(2026, 3, 4, 5, 6, 7)}]


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_from_json_leaves_dates_alone_unless_asked(tmp_path, engine):
    path = tmp_path / "users.json"
    path.write_text(json.dumps([{"created_at": "2026-03-04"}]))

    assert rows(ingest.from_json(str(path), engine=engine)) == [{"created_at": "2026-03-04"}]


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_from_excel(tmp_path, engine):
    path = str(tmp_path / "budget.xlsx")
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"x": [0]}).to_excel(writer, sheet_name="first", index=False)
        pd.DataFrame({"team": ["a", "b"], "cost": [1, 2]}).to_excel(
            writer, sheet_name="costs", index=False
        )

    for sheet in (1, "costs"):
        df = ingest.from_excel(path, engine=engine, sheet_name=sheet, columns=["cost"], limit=1)
        assert rows(df) == [{"cost": 1}]
    assert rows(ingest.from_file(path, engine=engine)) == [{"x": 0}]


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_from_delta_versions(tmp_path, engine):
    path = str(tmp_path / "table")
    pl.DataFrame({"id": [1]}).write_delta(path)
    pl.DataFrame({"id": [2]}).write_delta(path, mode="append")

    assert ingest.from_delta(path, engine=engine).shape == (2, 1)
    assert rows(ingest.from_delta(path, engine=engine, version=0)) == [{"id": 1}]


def test_from_file_detects_extension(csv_path):
    assert ingest.from_file(csv_path, sep=";").shape == (3, 3)
    with pytest.raises(ValueError, match="from_delta"):
        ingest.from_file("/Volumes/main/raw/folder/")


@pytest.mark.parametrize(
    "path",
    [
        "s3://bucket/events.parquet",
        "abfss://c@account.dfs.core.windows.net/events.parquet",
        "dbfs:/tmp/events.parquet",
        "/Volumes/main/raw_data/landing/events.parquet",
    ],
)
def test_spark_receives_path_unchanged(databricks, spark, path):
    result = ingest.from_file(path)

    reader = spark.read.options.return_value
    reader.parquet.assert_called_once_with(path)
    assert result.native is reader.parquet.return_value
    assert result.source == path


def test_dbfs_is_translated_for_local_readers(databricks, monkeypatch):
    read = MagicMock(return_value=pd.DataFrame({"a": [1]}))
    monkeypatch.setattr(pd, "read_parquet", read)

    ingest.from_parquet("dbfs:/tmp/x.parquet", engine="pandas")

    assert read.call_args.args[0] == "/dbfs/tmp/x.parquet"


def test_cloud_path_on_databricks_is_read_by_spark(databricks, spark):
    sdf = spark.read.options.return_value.parquet.return_value
    sdf.select.return_value.toPandas.return_value = pd.DataFrame({"id": [1]})

    df = ingest.from_parquet("s3://bucket/x.parquet", engine="pandas", columns=["id"])

    assert rows(df) == [{"id": 1}]


# tables and SQL -------------------------------------------------------------


def test_from_table_on_databricks(databricks, spark):
    table = spark.table.return_value

    result = ingest.from_table("main.sales.t", where="amount > 1", columns=["id"], limit=5)

    spark.table.assert_called_once_with("main.sales.t")
    table.filter.assert_called_once_with("amount > 1")
    table.filter.return_value.select.assert_called_once_with("id")
    selected = table.filter.return_value.select.return_value
    selected.limit.assert_called_once_with(5)
    assert result.native is selected.limit.return_value
    assert result.source == "main.sales.t"


def test_from_table_to_polars_uses_arrow(databricks, spark):
    spark.table.return_value.toArrow.return_value = pl.DataFrame({"id": [1]}).to_arrow()

    df = ingest.from_table("main.sales.t", engine="polars")

    assert rows(df) == [{"id": 1}]
    spark.table.return_value.toPandas.assert_not_called()


def test_from_table_to_polars_without_arrow(databricks, spark):
    old = MagicMock(spec=["toPandas"])
    old.toPandas.return_value = pd.DataFrame({"id": [1]})
    spark.table.return_value = old

    assert rows(ingest.from_table("main.sales.t", engine="polars")) == [{"id": 1}]


def test_from_sql_on_databricks(databricks, spark):
    assert ingest.from_sql("select 1").native is spark.sql.return_value
    spark.sql.assert_called_once_with("select 1")

    ingest.from_sql("select :n", params={"n": 2})
    spark.sql.assert_called_with("select :n", args={"n": 2})


def test_from_sql_needs_conn_locally():
    with pytest.raises(ValueError, match="conn is required"):
        ingest.from_sql("select 1")


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_from_sql_with_sqlite(tmp_path, engine):
    conn = f"sqlite:///{(tmp_path / 'shop.db').as_posix()}"

    df = ingest.from_sql(
        "select :id as id, '2026-05-06' as day",
        conn=conn,
        engine=engine,
        params={"id": 7},
        date_columns=["day"],
    )

    assert rows(df) == [{"id": 7, "day": dt.datetime(2026, 5, 6)}]


# REST API -------------------------------------------------------------------


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_from_api(monkeypatch, engine):
    payload = {"data": {"items": [{"id": 1, "user": {"name": "a"}}]}}
    monkeypatch.setattr(apis, "_fetch_json", lambda *args: payload)

    df = ingest.from_api("https://example.com", record_path="data.items", engine=engine)

    assert rows(df) == [{"id": 1, "user.name": "a"}]


def test_from_api_bad_record_path(monkeypatch):
    monkeypatch.setattr(apis, "_fetch_json", lambda *args: {"data": []})

    with pytest.raises(KeyError, match="no key 'items'"):
        ingest.from_api("https://example.com", record_path="items")
