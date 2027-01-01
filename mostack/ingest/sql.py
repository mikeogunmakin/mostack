"""SQL query loader: Spark SQL on Databricks, SQLAlchemy elsewhere."""

from __future__ import annotations

from mostack.ingest._helpers import _wrap, from_pandas, from_spark, parse_dates, require
from mostack.ingest.env import get_spark, is_databricks, resolve_engine


def from_sql(
    query: str,
    conn: str | None = None,
    engine: str = "auto",
    params: dict | None = None,
    date_columns: list[str] | None = None,
    **kwargs,
):
    """Run a SQL query.

    Without ``conn``, the query runs on Databricks with Spark SQL. With ``conn``, a
    SQLAlchemy connection string, it runs against that database. Write parameters as
    ``:name`` and give their values in ``params``. Extra keyword arguments go to
    ``pandas.read_sql`` and so need ``conn``.

    Examples
    --------
    >>> from_sql("select * from main.sales.transactions")  # doctest: +SKIP
    >>> from_sql(  # doctest: +SKIP
    ...     "select * from orders where id = :id",
    ...     conn="sqlite:///shop.db",
    ...     params={"id": 1},
    ... )
    """
    engine = resolve_engine(engine)

    if conn is None:
        if not is_databricks():
            raise ValueError("conn is required outside Databricks, e.g. 'sqlite:///shop.db'")
        if kwargs:
            raise ValueError(f"{sorted(kwargs)} can only be used with conn")
        spark = get_spark()
        sdf = spark.sql(query, args=params) if params else spark.sql(query)
        df = from_spark(sdf, engine)
    else:
        sqlalchemy = require("sqlalchemy")
        database = sqlalchemy.create_engine(conn)
        try:
            with database.connect() as connection:
                result = require("pandas").read_sql(
                    sqlalchemy.text(query), connection, params=params, **kwargs
                )
        finally:
            database.dispose()
        df = from_pandas(result, engine)

    return _wrap(parse_dates(df, date_columns, None, engine), engine, query)
