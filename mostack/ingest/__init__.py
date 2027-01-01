"""Load data from files, tables, SQL and REST APIs, locally or on Databricks."""

from mostack.ingest.apis import from_api
from mostack.ingest.env import is_databricks
from mostack.ingest.files import (
    from_csv,
    from_delta,
    from_excel,
    from_file,
    from_json,
    from_parquet,
)
from mostack.ingest.sql import from_sql
from mostack.ingest.tables import from_table

__all__ = [
    "from_table",
    "from_sql",
    "from_api",
    "from_file",
    "from_csv",
    "from_parquet",
    "from_json",
    "from_excel",
    "from_delta",
    "is_databricks",
]
