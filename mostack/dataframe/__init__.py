"""One DataFrame interface over pandas, Polars and PySpark."""

from mostack.dataframe.core import DataFrame, concat, wrap

__all__ = ["DataFrame", "wrap", "concat"]
