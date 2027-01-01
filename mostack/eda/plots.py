"""Quick distribution plots with matplotlib."""

from __future__ import annotations

import math

from mostack.dataframe import DataFrame
from mostack.wrangle._helpers import as_list, check_columns, quote


def _sample(df: DataFrame, columns: list[str], max_sample: int):
    """At most ``max_sample`` rows of ``columns``, as pandas."""
    if df.engine == "spark":
        data = df.native.select(*[quote(name) for name in columns])
        total = data.count()
        if total > max_sample:
            # sample slightly too many, then cap, so the result is not short
            fraction = min(1.0, 1.1 * max_sample / total)
            data = data.sample(fraction=fraction, seed=0).limit(max_sample)
        return data.toPandas()
    if df.engine == "polars":
        data = df.native.select(columns)
        if data.height > max_sample:
            data = data.sample(max_sample, seed=0)
        return data.to_pandas()
    data = df.native[columns]
    return data.sample(max_sample, random_state=0) if len(data) > max_sample else data


def plot_distributions(
    df: DataFrame, columns: list[str] | None = None, max_sample: int = 50_000
):
    """Histograms for numeric columns and bar charts of the top values for the rest.

    Returns the matplotlib figure.

    Examples
    --------
    >>> figure = plot_distributions(df, ["amount", "country"])  # doctest: +SKIP
    """
    import matplotlib.pyplot as plt

    columns = as_list(columns) if columns is not None else df.columns
    check_columns(df, columns)
    if not columns:
        raise ValueError("There are no columns to plot")
    schema = df.schema
    data = _sample(df, columns, max_sample)

    across = min(3, len(columns))
    down = math.ceil(len(columns) / across)
    figure, axes = plt.subplots(down, across, figsize=(5 * across, 3.5 * down), squeeze=False)
    for axis, name in zip(axes.flat, columns):
        values = data[name].dropna()
        if schema[name] in ("int", "float"):
            axis.hist(values.astype("float64"), bins=30)
        else:
            counts = values.astype(str).value_counts().head(20)
            axis.bar(counts.index, counts.to_numpy())
            axis.tick_params(axis="x", rotation=45)
        axis.set_title(name)
    for axis in axes.flat[len(columns):]:
        axis.remove()
    figure.tight_layout()
    return figure
