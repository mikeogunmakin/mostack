"""Unity Catalog and Hive table loader."""

from __future__ import annotations

from mostack.ingest._helpers import _wrap, from_spark, parse_dates
from mostack.ingest.env import get_spark, resolve_engine


def from_table(
    table_name: str,
    where: str | None = None,
    columns: list[str] | None = None,
    engine: str = "auto",
    date_columns: list[str] | None = None,
    limit: int | None = None,
):
    """Read a catalog table through Spark.

    The filter, column selection and limit are applied in Spark, before any data is
    converted to pandas or Polars. ``where`` is a SQL condition and may use columns
    that are not in ``columns``.

    Examples
    --------
    >>> from_table("main.sales.transactions")  # doctest: +SKIP
    >>> from_table(  # doctest: +SKIP
    ...     "main.sales.transactions",
    ...     where="amount > 100",
    ...     columns=["id", "amount"],
    ...     engine="polars",
    ... )
    """
    engine = resolve_engine(engine)
    sdf = get_spark(can_switch_engine=False).table(table_name)
    if where:
        sdf = sdf.filter(where)
    if columns:
        sdf = sdf.select(*columns)
    if limit is not None:
        sdf = sdf.limit(limit)
    df = parse_dates(from_spark(sdf, engine), date_columns, None, engine)
    return _wrap(df, engine, table_name)
