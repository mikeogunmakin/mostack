"""Read-only inspection and diagnostics. Nothing here changes your data."""

from mostack.eda import plots
from mostack.eda.inspect import duplicates, inspect, missing
from mostack.eda.stats import correlations, summarize

__all__ = ["inspect", "missing", "duplicates", "summarize", "correlations", "plots"]
