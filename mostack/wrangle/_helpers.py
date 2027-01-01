from __future__ import annotations


def as_list(value) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def check_columns(df, columns) -> None:
    missing = [name for name in columns if name not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}. Available: {df.columns}")


def quote(name: str) -> str:
    """Quote a Spark column name, so that dots are not read as nested fields."""
    return "`" + name.replace("`", "``") + "`"
