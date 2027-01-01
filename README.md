# mostack
Personal utility package to accelerate analytical workflows, on your machine or on Databricks.

| Module | What it is for |
|---|---|
| `mostack.ingest` | Load files, tables, SQL results and API responses |
| `mostack.dataframe` / `mostack.wrangle` | Clean and reshape data with one set of methods for pandas, Polars and PySpark |
| `mostack.eda` | Inspect data without changing it |
| `mostack.checklists` | Questions to work through at key steps of an ML project |

## Installation
```bash
pip install git+https://github.com/mikeogunmakin/mostack.git
```

Python 3.10 or later is needed.

**Spark outside Databricks:** install the extra (Java is also needed).

```bash
pip install "mostack[spark] @ git+https://github.com/mikeogunmakin/mostack.git"
```

**Databricks:** Spark is already there, so do not add the extra. In a notebook:

```
%pip install git+https://github.com/mikeogunmakin/mostack.git
dbutils.library.restartPython()
```

This has not yet been tested on a cluster. The install can change versions of packages the
cluster already has, such as pandas.

## Quick start
```python
from mostack import eda, ingest

df = ingest.from_csv("orders.csv")
clean = df.clean_columns().filter("amount > 0 AND status = 'paid'")
eda.inspect(clean)
```

## Loading data
Every loader returns a `mostack` DataFrame.

| Function | Loads | Main arguments |
|---|---|---|
| `from_csv` | CSV file | `sep`, `header`, `columns`, `null_values`, `encoding` |
| `from_parquet` | Parquet file or folder | `columns` |
| `from_json` | JSON file | `lines=True` for one object per line, `columns` |
| `from_excel` | One Excel sheet | `sheet_name`, `header`, `columns` |
| `from_delta` | Delta folder | `columns`, `version` for an earlier version |
| `from_file` | Any of the above, chosen by file extension | those of the matching function |
| `from_table` | Catalog table (needs Spark) | `where`, `columns` |
| `from_sql` | SQL query | `conn`, `params` (`conn` is not needed on Databricks) |
| `from_api` | JSON from a REST API | `record_path`, `params`, `headers`, `timeout`, `retries` |

- All take `engine` and `date_columns`.
- All except `from_sql` and `from_api` take `limit`.
- CSV, JSON, Excel and API loaders take `date_format`, for dates that are not ISO formatted.

```python
from mostack import ingest

ingest.from_csv("orders.csv", date_columns=["Updated At"], date_format="%d/%m/%Y")
ingest.from_parquet("/Volumes/main/raw_data/landing/events.parquet")
ingest.from_table("main.sales.transactions", where="amount > 100")
ingest.from_sql("select * from orders where id = :id", conn="sqlite:///shop.db", params={"id": 1})
ingest.from_api("https://example.com/items", record_path="data.items")
```

`engine` is `"pandas"`, `"polars"` or `"spark"`. By default it is Spark on Databricks and
Polars elsewhere.

## Wrangling
The same methods work on all three engines. Each returns a new DataFrame, so your data is
never changed in place.

| Method | What it does |
|---|---|
| `clean_columns()` | Lowercase snake_case names: `customerID` becomes `customer_id` |
| `rename({old: new})` | Rename columns |
| `cast({column: type})` | Change types: `str`, `int`, `float`, `bool`, `date`, `datetime` |
| `fill_missing({column: value})` | Replace nulls |
| `drop_missing(subset)` | Drop rows with nulls |
| `drop_duplicates(on, order_by, keep)` | Keep one row per key; Spark needs `order_by` when `on` is given |
| `select(columns)` / `drop(columns)` | Keep or remove columns |
| `filter(expr)` | Keep rows matching a SQL condition |
| `add_column(name, expr)` | Add or replace a column using a SQL expression |
| `join(other, on, how)` | `inner`, `left`, `right`, `full`, `semi` or `anti` |
| `group_agg(by, metrics)` | `sum`, `mean`, `min`, `max`, `median`, `count`, `nunique` |
| `sort(by, descending)` | Sort, with nulls last |

Chain them, or call the same functions from `wrangle`:

```python
from mostack import ingest, wrangle

orders = ingest.from_csv("orders.csv").clean_columns()
customers = ingest.from_csv("customers.csv").clean_columns()

latest = wrangle.drop_duplicates(orders, on="order_id", order_by="updated_at", keep="last")
summary = (
    latest.join(customers, on="customer_id")
    .add_column("amount_with_tax", "amount * 1.2")
    .group_agg("country", {"total": ("amount_with_tax", "sum"), "order_id": "count"})
    .sort("total", descending=True)
    .preview()
)
```

Write `filter` and `add_column` expressions in common SQL (`=`, `AND`, `OR`, `IN`, `IS NULL`);
functions specific to one engine may not work on the others.

Also on every DataFrame:

- `preview(n)` and `log_shape(label)` show progress in the middle of a chain.
- `columns`, `shape` and `schema` describe it. On Spark, `shape` runs a count.
- `source` says where it came from, and `history` lists the steps taken.
- `pipe(func)` applies your own function.
- `to_pandas()`, `to_polars()` and `to_spark()` change engine.

Use `dataframe.concat([df1, df2])` to stack DataFrames.

## Using other libraries
`.native` is the underlying pandas, Polars or PySpark object. Wrap a result to get the
`mostack` methods back.

```python
from mostack import dataframe, ingest

df = ingest.from_csv("orders.csv", engine="pandas")
raw = df.native                                   # a pandas DataFrame
again = dataframe.wrap(raw, source=df.source)
```

## EDA
None of these change your data.

| Function | What it gives |
|---|---|
| `eda.inspect(df)` | Source, history and one row per column: type, nulls, distinct values, example |
| `eda.missing(df)` | Columns with missing values, worst first |
| `eda.duplicates(df, on)` | Counts of repeated keys |
| `eda.summarize(df)` | Count, mean, spread and percentiles of numeric columns |
| `eda.correlations(df, target)` | Correlation matrix, or columns ranked against `target` |
| `eda.plots.plot_distributions(df, columns)` | Histograms and bar charts, sampling large data |

```python
from mostack import eda, ingest

df = ingest.from_csv("orders.csv").clean_columns()
eda.missing(df).preview()
eda.duplicates(df, "order_id")
eda.summarize(df).preview()
eda.correlations(df, target="amount").preview()
eda.plots.plot_distributions(df, ["amount", "status"])
```

On large Spark tables, `inspect` can be slow because it counts distinct values in every column.

## Checklists
Checklists for key steps in analytical and ML work.

```python
from mostack.checklists import machine_learning as ml

ml.problem_scoping()
ml.problem_framing()
ml.data_preparation()
```

In Jupyter this shows a formatted checklist. In a script, use `print(ml.problem_scoping())`.
To get the questions for one consideration:

```python
ml.problem_scoping().considerations["Data"]
```

To look at the mental model only (one fundamental question per consideration):

```python
ml.problem_scoping().mental_model
```

`problem_framing()` works the same way:

```python
ml.problem_framing().considerations["Input and output definition"]
```
