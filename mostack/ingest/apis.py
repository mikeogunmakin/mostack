"""REST API loader."""

from __future__ import annotations

from mostack.ingest._helpers import _wrap, from_pandas, parse_dates, require
from mostack.ingest.env import resolve_engine

_RETRY_STATUSES = (429, 500, 502, 503, 504)


def _fetch_json(url, params, headers, timeout, retries):
    requests = require("requests")
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    retry = Retry(total=retries, backoff_factor=0.5, status_forcelist=_RETRY_STATUSES)
    with requests.Session() as session:
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        response = session.get(url, params=params, headers=headers, timeout=timeout)
        response.raise_for_status()
        return response.json()


def _extract(payload, record_path: str | None):
    if record_path:
        for key in record_path.split("."):
            if not isinstance(payload, dict) or key not in payload:
                raise KeyError(f"record_path {record_path!r}: no key {key!r} in the response")
            payload = payload[key]
    return payload if isinstance(payload, list) else [payload]


def from_api(
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    record_path: str | None = None,
    engine: str = "auto",
    date_columns: list[str] | None = None,
    date_format: str | None = None,
    timeout: float = 30,
    retries: int = 3,
):
    """GET JSON from a REST API and turn its records into a DataFrame.

    ``record_path`` is a dot-separated path to the records, such as ``"data.items"``.
    Nested objects become columns such as ``user.name``. One request is made, so
    paginated results need one call per page.

    Examples
    --------
    >>> from_api(  # doctest: +SKIP
    ...     "https://example.com/orders",
    ...     headers={"Authorization": "Bearer <token>"},
    ...     record_path="data.items",
    ... )
    """
    engine = resolve_engine(engine)
    records = _extract(_fetch_json(url, params, headers, timeout, retries), record_path)
    df = from_pandas(require("pandas").json_normalize(records), engine)
    # the query string is left out of the source, as it can hold tokens
    return _wrap(parse_dates(df, date_columns, date_format, engine), engine, url.split("?")[0])
