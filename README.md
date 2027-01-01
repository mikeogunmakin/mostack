# mostack
personal utility package to accelerate analytical workflows

## Installation
```bash
pip install git+https://github.com/mikeogunmakin/mostack.git
```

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

## Loading data
Every loader returns a `mostack` DataFrame (see below).
`mostack.ingest` loads data the same way locally, in Colab and on Databricks.

```python
from mostack import ingest

ingest.from_table("main.sales.transactions", where="amount > 100")
ingest.from_parquet("/Volumes/main/raw_data/landing/events.parquet")
ingest.from_csv("sales.csv", date_columns=["order_date"], date_format="%d/%m/%Y")
ingest.from_sql("select * from orders", conn="sqlite:///shop.db")
ingest.from_api("https://example.com/items", record_path="data.items")
```

Also available: `from_json`, `from_excel`, `from_delta` and `from_file`, which picks the
reader from the file extension.

`engine` is `"pandas"`, `"polars"` or `"spark"`. By default it is Spark on Databricks and
Polars elsewhere.

Databricks already includes Spark. To use Spark elsewhere, install the extra (Java is also
needed):

```bash
pip install "mostack[spark] @ git+https://github.com/mikeogunmakin/mostack.git"
```

## Wrangling and EDA
The same methods work on pandas, Polars and PySpark. Your data is never changed in place.

```python
from mostack import dataframe, eda, ingest, wrangle

df = ingest.from_csv("sales.csv")
clean = df.clean_columns().filter("amount > 0 AND status = 'paid'")
clean = wrangle.drop_duplicates(clean, on="id", order_by="updated_at", keep="last")
eda.inspect(clean)

raw = clean.native                               # the pandas, Polars or PySpark object
again = dataframe.wrap(raw, source=clean.source)
```

`ingest` records where the data came from in `.source`, and `.history` lists the steps taken.
Pass `.native` to libraries and to the funnel and experiment functions.

- Methods and `wrangle`: `clean_columns`, `rename`, `cast`, `fill_missing`, `drop_missing`,
  `drop_duplicates`, `select`, `drop`, `filter`, `add_column`, `join`, `group_agg`, `sort`.
- `eda`: `inspect`, `missing`, `duplicates`, `summarize`, `correlations`,
  `plots.plot_distributions`.
