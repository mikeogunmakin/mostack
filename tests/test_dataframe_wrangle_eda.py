import datetime as dt
import importlib.util
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import polars as pl
import pytest

from mostack import dataframe, eda, wrangle

HAS_SPARK = importlib.util.find_spec("pyspark") is not None
ENGINES = [
    "pandas",
    "polars",
    pytest.param("spark", marks=pytest.mark.skipif(not HAS_SPARK, reason="no pyspark")),
]

ORDERS = {
    "Order ID": [1, 2, 2, 3, 4],
    "customerID": [10, 20, 20, None, 99],
    "Amount ($)": [5.0, 7.0, 9.0, -1.0, None],
    "Status": ["paid", "paid", "paid", "open", "paid"],
}
CUSTOMERS = {"id": [10, 20, None, 30], "Status": ["gold", "new", "lost", "new"]}


@pytest.fixture(scope="session")
def spark_session():
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.sql import SparkSession

    session = SparkSession.builder.master("local[1]").getOrCreate()
    yield session
    session.stop()


@pytest.fixture(params=ENGINES)
def engine(request):
    if request.param == "spark":
        request.getfixturevalue("spark_session")
    return request.param


def make(data: dict, engine: str, source: str | None = None):
    return dataframe.wrap(pl.DataFrame(data, strict=False), source=source)._to(engine)


def records(df, by: str | list[str] | None = None) -> list[dict]:
    """Rows as plain dicts, with NaN and NaT as None, optionally sorted."""
    if df.engine == "pandas":
        rows = df.native.astype(object).where(df.native.notna(), None).to_dict("records")
    elif df.engine == "polars":
        rows = df.native.to_dicts()
    else:
        rows = [row.asDict() for row in df.native.collect()]
    if by:
        keys = [by] if isinstance(by, str) else by
        rows.sort(key=lambda r: [(r[k] is None, r[k] if r[k] is not None else 0) for k in keys])
    return rows


def column(df, name: str, by: str | None = None) -> list:
    return [row[name] for row in records(df, by)]


# dataframe ------------------------------------------------------------------


def test_metadata(engine):
    df = make(
        {"i": [1], "f": [1.5], "s": ["a"], "b": [True], "d": [dt.date(2026, 1, 2)],
         "t": [dt.datetime(2026, 1, 2, 3)]},
        engine,
    )

    assert df.engine == engine
    assert df.shape == (1, 6)
    assert df.schema == {
        "i": "int", "f": "float", "s": "str", "b": "bool", "d": "date", "t": "datetime"
    }
    assert dataframe.wrap(df.native).engine == engine
    assert dataframe.wrap(df) is df


def test_wrap_rejects_other_types():
    with pytest.raises(TypeError):
        dataframe.wrap([1, 2])
    with pytest.raises(TypeError, match="collect"):
        dataframe.wrap(pl.DataFrame({"a": [1]}).lazy())


def test_chain_tracks_lineage_without_mutating(engine, capsys):
    orders = make(ORDERS, engine, source="orders.csv")
    before = orders.columns
    history = list(orders.history)

    result = (
        orders.clean_columns()
        .preview(2)
        .filter("amount > 0 AND status = 'paid'")
        .drop_duplicates("order_id", order_by="amount", keep="last")
        .join(make(CUSTOMERS, engine).clean_columns(), on={"customer_id": "id"})
        .log_shape("joined")
    )

    assert result.columns == ["order_id", "customer_id", "amount", "status", "status_right"]
    assert records(result, "order_id") == [
        {"order_id": 1, "customer_id": 10, "amount": 5.0, "status": "paid",
         "status_right": "gold"},
        {"order_id": 2, "customer_id": 20, "amount": 9.0, "status": "paid",
         "status_right": "new"},
    ]
    assert result.source == "orders.csv"
    added = result.history[len(history):]
    assert [step.split("(")[0] for step in added] == [
        "clean_columns", "filter", "drop_duplicates", "join"
    ]
    assert orders.columns == before and orders.history == history
    assert "[joined] 2 x 5" in capsys.readouterr().out


def test_functional_style(engine):
    cleaned = wrangle.clean_columns(make(ORDERS, engine))
    assert cleaned.columns == ["order_id", "customer_id", "amount", "status"]
    assert column(wrangle.filter(cleaned, "status = 'open'"), "order_id") == [3]
    assert cleaned.pipe(lambda df, n: df.shape[0] + n, 1) == 6


def test_clean_column_names(engine):
    df = make({"A b": [1], "a_B": [2], "  %% ": [3], "HTTPCode": [4]}, engine)

    assert df.clean_columns().columns == ["a_b", "a_b_2", "column", "http_code"]


def test_concat(engine):
    first = make({"a": [1], "b": ["x"]}, engine, source="one")
    second = make({"a": [2]}, "polars", source="two")

    result = dataframe.concat([first, second])

    assert records(result, "a") == [{"a": 1, "b": "x"}, {"a": 2, "b": None}]
    assert result.source is None


# cleaning -------------------------------------------------------------------


def test_cast(engine):
    df = make({"n": ["1", "0", None], "d": ["2026-01-02", None, None], "x": [1.9, -1.9, None]},
              engine)

    result = df.cast({"n": "bool", "d": "date", "x": "int"})

    assert column(result, "n") == [True, False, None]
    assert column(result, "d") == [dt.date(2026, 1, 2), None, None]
    assert column(result, "x") == [1, -1, None]
    assert result.schema == {"n": "bool", "d": "date", "x": "int"}
    assert column(result.cast({"n": "str"}), "n") == ["true", "false", None]


def test_missing_values(engine):
    df = make({"a": [1.0, None, float("nan")], "b": ["x", "y", None]}, engine)

    assert column(df.fill_missing({"a": 0.0, "b": "?"}), "a") == [1.0, 0.0, 0.0]
    assert column(df.fill_missing({"b": "?"}), "b") == ["x", "y", "?"]
    assert df.drop_missing().shape == (1, 2)
    assert df.drop_missing("b").shape == (2, 2)


def test_drop_duplicates(engine):
    df = make({"id": [1, 1, 1, 2], "at": [2, 3, None, 1], "v": ["b", "c", "z", "a"]}, engine)

    first = df.drop_duplicates("id", order_by="at")
    last = df.drop_duplicates("id", order_by="at", keep="last")

    assert column(first, "v", "id") == ["b", "a"]
    assert column(last, "v", "id") == ["c", "a"]
    assert dataframe.concat([df, df]).drop_duplicates().shape == (4, 3)
    if engine == "spark":
        with pytest.raises(ValueError, match="order_by"):
            df.drop_duplicates("id")
    else:
        assert column(df.drop_duplicates("id"), "v") == ["b", "a"]
        assert column(df.drop_duplicates("id", keep="last"), "v") == ["z", "a"]


# reshape --------------------------------------------------------------------


def test_select_drop_rename_sort(engine):
    df = make({"a": [2, None, 1], "b": [1, 2, 3]}, engine)

    assert df.select(["b"]).columns == ["b"]
    assert df.drop(["b"]).columns == ["a"]
    assert df.rename({"a": "b", "b": "a"}).columns == ["b", "a"]
    assert column(df.sort("a"), "a") == [1, 2, None]
    assert column(df.sort("a", descending=True), "a") == [2, 1, None]
    with pytest.raises(KeyError):
        df.select(["zzz"])


def test_add_column(engine):
    df = make({"price": [2.0, 3.0], "qty": [3, 4]}, engine)

    result = df.add_column("total", "price * qty").add_column("big", "total > 10")

    assert column(result, "total") == [6.0, 12.0]
    assert column(result, "big") == [False, True]


@pytest.mark.parametrize(
    "how, expected",
    [
        ("inner", [(1, "a", "A")]),
        ("left", [(1, "a", "A"), (2, "b", None), (None, "n", None)]),
        ("right", [(1, "a", "A"), (3, None, "C"), (None, None, "N")]),
        ("full", [(1, "a", "A"), (2, "b", None), (3, None, "C"), (None, "n", None),
                  (None, None, "N")]),
        ("semi", [(1, "a")]),
        ("anti", [(2, "b"), (None, "n")]),
    ],
)
def test_join_is_the_same_on_every_engine(engine, how, expected):
    left = make({"k": [1, 2, None], "l": ["a", "b", "n"]}, engine)
    right = make({"key": [1, 3, None], "r": ["A", "C", "N"]}, "polars")

    result = left.join(right, on={"k": "key"}, how=how)

    rows = [tuple(row.values()) for row in records(result)]
    assert sorted(rows, key=repr) == sorted(expected, key=repr)


def test_group_agg(engine):
    df = make({"g": ["a", "a", "b", None], "x": [1.0, 3.0, None, 5.0], "id": [1, 1, 2, 3]}, engine)

    result = df.group_agg(
        "g",
        {"x": "sum", "avg": ("x", "mean"), "mid": ("x", "median"), "id": "count",
         "ids": ("id", "nunique")},
    )

    assert records(result, "g") == [
        {"g": "a", "x": 4.0, "avg": 2.0, "mid": 2.0, "id": 2, "ids": 1},
        {"g": "b", "x": None, "avg": None, "mid": None, "id": 1, "ids": 1},
        {"g": None, "x": 5.0, "avg": 5.0, "mid": 5.0, "id": 1, "ids": 1},
    ]


def test_filter_using_a_column_twice(engine):
    df = make({"s": ["x", None, "y"]}, engine)

    assert column(df.filter("s = 'x' OR s IS NULL"), "s") == ["x", None]


def test_preview_on_a_non_utf8_console(engine, monkeypatch):
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    df = make({"a": [1]}, engine)

    assert df.preview() is df


# eda ------------------------------------------------------------------------


def test_inspect(engine, capsys):
    orders = make(ORDERS, engine, source="orders.csv").clean_columns()

    result = eda.inspect(orders)

    printed = capsys.readouterr().out
    assert "orders.csv" in printed and "5 x 4" in printed and "clean_columns()" in printed
    assert result.engine == engine and result.source == "orders.csv"
    health = {row["column"]: row for row in records(result)}
    assert health["amount"] == {
        "column": "amount", "dtype": "float", "nulls": 1, "null_pct": 20.0, "unique": 4,
        "sample_value": "5.0",
    }
    assert health["status"]["unique"] == 2


def test_missing(engine):
    df = make({"a": [1, None, None], "b": [None, 1, 1], "c": [1, 1, 1]}, engine)

    result = eda.missing(df)

    assert column(result, "column") == ["a", "b"]
    assert column(result, "null_pct") == [66.67, 33.33]
    assert eda.missing(df.select(["c"])).shape[0] == 0


def test_duplicates(engine):
    orders = make(ORDERS, engine).clean_columns()

    assert eda.duplicates(orders, "order_id") == {
        "total_rows": 5, "unique_keys": 4, "duplicate_rows": 1, "duplicate_pct": 20.0
    }


def test_summarize(engine):
    df = make({"x": [1.0, 2.0, 3.0, 4.0, None], "s": ["a"] * 5}, engine)

    [row] = records(eda.summarize(df))

    assert row["column"] == "x" and row["count"] == 4
    assert [row[k] for k in ("mean", "min", "p25", "median", "p75", "max")] == [
        2.5, 1.0, 1.75, 2.5, 3.25, 4.0
    ]
    assert row["std"] == pytest.approx(1.2909944)


def test_correlations(engine):
    df = make({"x": [1, 2, 3, 4], "y": [2, 4, 6, None], "z": [4, 1, 3, 2]}, engine)

    matrix = {row["column"]: row for row in records(eda.correlations(df))}
    ranked = eda.correlations(df, target="x")

    assert matrix["x"]["y"] == pytest.approx(1.0)
    assert matrix["y"]["x"] == pytest.approx(1.0)
    assert column(ranked, "column") == ["y", "z"]
    assert column(ranked, "correlation") == pytest.approx([1.0, -0.4])


def test_plot_distributions(engine):
    df = make({"x": list(range(100)), "c": ["a", "b"] * 50}, engine)

    figure = eda.plots.plot_distributions(df, max_sample=20)

    assert [axis.get_title() for axis in figure.axes] == ["x", "c"]
    assert sum(patch.get_height() for patch in figure.axes[0].patches) <= 20


def test_conversions(engine):
    df = make({"a": [1, None], "s": ["x", None]}, engine)

    for target in ["pandas", "polars"]:
        converted = df._to(target)
        assert converted.engine == target
        assert converted.shape == (2, 2)
    assert isinstance(df.to_pandas().native, pd.DataFrame)


def test_importing_does_not_import_engines():
    code = (
        "import sys; from mostack import dataframe, eda, ingest, wrangle; "
        "loaded = [m for m in ('pandas', 'polars', 'pyspark') if m in sys.modules]; "
        "assert not loaded, loaded"
    )
    import subprocess

    subprocess.run([sys.executable, "-c", code], check=True)
