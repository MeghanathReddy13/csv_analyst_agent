"""Fixed analysis tools for the csv-analyst agent.

The agent has exactly four tools: load a CSV, describe its columns, filter
rows, and compute group-by aggregates. There is no sandbox and no arbitrary
code execution: every answer the agent gives comes from these functions.
"""

import io
import math
from typing import Annotated, Any

import pandas as pd
from mistralai import agents
from pydantic import Field

MAX_PREVIEW_ROWS = 20
MAX_GROUPS = 50
MAX_ROWS = 200_000

AGG_OPS = ("count", "sum", "mean", "median", "min", "max", "std", "nunique")
FILTER_OPS = ("eq", "ne", "gt", "ge", "lt", "le", "contains", "startswith", "endswith", "in", "isnull", "notnull")

_datasets: dict[str, pd.DataFrame] = {}
_current: list[str] = []


def _get(filename: str | None) -> pd.DataFrame:
    name = filename or (_current[-1] if _current else None)
    if name is None:
        raise agents.ToolError(
            "No CSV file is loaded in this session yet. Ask the user for a "
            "Google Drive link, read it with the Google Drive connector, and "
            "call load_csv first."
        )
    if name not in _datasets:
        raise agents.ToolError(
            f"No loaded file named '{name}'. Loaded files: {sorted(_datasets)}. "
            "Call load_csv for the file the user means."
        )
    return _datasets[name]


def _clean_value(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _records(df: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    return [
        {k: _clean_value(v) for k, v in row.items()}
        for row in df.head(limit).to_dict(orient="records")
    ]


def _coerce(df: pd.DataFrame, column: str, value: Any) -> Any:
    dtype = df[column].dtype
    if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
        return pd.Series([value]).astype(dtype, errors="ignore").iloc[0]
    return value


def _apply_conditions(df: pd.DataFrame, conditions: list[dict[str, Any]]) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    for cond in conditions:
        if "column" not in cond or "op" not in cond:
            raise agents.ToolError(
                "Each condition needs a 'column' and an 'op'. "
                f"Supported ops: {', '.join(FILTER_OPS)}."
            )
        column, op = cond["column"], cond["op"]
        if column not in df.columns:
            raise agents.ToolError(
                f"Column '{column}' does not exist. Available columns: {list(df.columns)}."
            )
        if op not in FILTER_OPS:
            raise agents.ToolError(
                f"Unsupported op '{op}'. Supported ops: {', '.join(FILTER_OPS)}."
            )
        value = cond.get("value")
        col = df[column]
        if op in ("isnull", "notnull"):
            keep = col.isna() if op == "isnull" else col.notna()
        elif op == "in":
            if not isinstance(value, list):
                raise agents.ToolError("The 'in' op needs 'value' to be a list.")
            keep = col.isin([_coerce(df, column, v) for v in value])
        else:
            if value is None:
                raise agents.ToolError(f"The '{op}' op needs a 'value'.")
            value = _coerce(df, column, value)
            if op == "eq":
                keep = col == value
            elif op == "ne":
                keep = col != value
            elif op == "gt":
                keep = col > value
            elif op == "ge":
                keep = col >= value
            elif op == "lt":
                keep = col < value
            elif op == "le":
                keep = col <= value
            elif op == "contains":
                keep = col.astype(str).str.contains(str(value), case=False, na=False)
            elif op == "startswith":
                keep = col.astype(str).str.startswith(str(value), na=False)
            elif op == "endswith":
                keep = col.astype(str).str.endswith(str(value), na=False)
        mask &= keep.fillna(False)
    return df[mask]


@agents.tool
async def load_csv(
    filename: Annotated[str, Field(description="Short name for the file, e.g. 'sales.csv'")],
    csv_content: Annotated[str, Field(description="The full text content of the CSV file, obtained by reading the file from Google Drive with the google_drive_mcp connector tools")],
) -> dict[str, Any]:
    """Load a CSV file into the session. Call this once, with the CSV text you
    read from the user's Google Drive. Later questions about that file are
    answered with describe_columns, filter_rows and groupby_aggregate."""
    try:
        df = pd.read_csv(io.StringIO(csv_content))
    except pd.errors.EmptyDataError:
        raise agents.ToolError("The CSV content is empty: no data to load.")
    except pd.errors.ParserError as exc:
        raise agents.ToolError(f"Could not parse the CSV: {exc}")
    if df.empty:
        raise agents.ToolError("The CSV parsed to zero rows.")
    if len(df) > MAX_ROWS:
        raise agents.ToolError(
            f"The file has {len(df)} rows, more than the {MAX_ROWS}-row limit. "
            "Ask the user for a smaller file."
        )
    _datasets[filename] = df
    if _current == [filename]:
        _current.clear()
    _current.append(filename)
    return {
        "filename": filename,
        "rows": int(len(df)),
        "columns": list(df.columns),
    }


@agents.tool
async def describe_columns(
    filename: Annotated[str, Field(description="Name of the loaded file; omit to use the most recently loaded one")] = "",
) -> dict[str, Any]:
    """Describe every column of a loaded CSV: inferred type, non-null count,
    unique count, and for numeric columns the min, max, mean and median."""
    df = _get(filename or None)
    columns = []
    for name in df.columns:
        col = df[name]
        info: dict[str, Any] = {
            "name": name,
            "dtype": str(col.dtype),
            "non_null": int(col.count()),
            "unique": int(col.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
            info["min"] = _clean_value(col.min())
            info["max"] = _clean_value(col.max())
            info["mean"] = _clean_value(col.mean())
            info["median"] = _clean_value(col.median())
        else:
            top = col.value_counts(dropna=True).head(3)
            info["top_values"] = {str(k): int(v) for k, v in top.items()}
        columns.append(info)
    return {"filename": filename or _current[-1], "rows": int(len(df)), "columns": columns}


@agents.tool
async def filter_rows(
    conditions: Annotated[list[dict[str, Any]], Field(description="Row conditions, all of which must hold. Each item is a dict with keys 'column' (a column of the loaded CSV), 'op' (one of eq, ne, gt, ge, lt, le, contains, startswith, endswith, in, isnull, notnull) and 'value' (omit for isnull/notnull; a list for 'in')")],
    filename: Annotated[str, Field(description="Name of the loaded file; omit to use the most recently loaded one")] = "",
    preview_rows: Annotated[int, Field(description="How many matching rows to preview, at most 20; default 10")] = 10,
) -> dict[str, Any]:
    """Filter the rows of a loaded CSV: return how many rows match all the
    conditions, plus a preview of the matching rows."""
    df = _get(filename or None)
    result = _apply_conditions(df, conditions)
    return {
        "filename": filename or _current[-1],
        "matching_rows": int(len(result)),
        "total_rows": int(len(df)),
        "preview": _records(result, min(preview_rows, MAX_PREVIEW_ROWS)),
    }


@agents.tool
async def groupby_aggregate(
    group_by: Annotated[list[str], Field(description="Column name or names to group the rows by")],
    aggregations: Annotated[list[dict[str, Any]], Field(description="Aggregations to compute per group. Each item is a dict with keys 'column' (a numeric column, or null/omitted for 'count' of rows) and 'op' (one of count, sum, mean, median, min, max, std, nunique)")],
    filename: Annotated[str, Field(description="Name of the loaded file; omit to use the most recently loaded one")] = "",
    conditions: Annotated[list[dict[str, Any]], Field(description="Optional row filters applied before grouping, same format as filter_rows conditions")] = [],
    order_by: Annotated[str, Field(description="Optional aggregation alias to sort groups by, descending, e.g. 'sum_revenue'")] = "",
) -> dict[str, Any]:
    """Group the rows of a loaded CSV and compute aggregates per group, such
    as the total or average of a numeric column. Returns one row per group."""
    df = _get(filename or None)
    for column in group_by:
        if column not in df.columns:
            raise agents.ToolError(
                f"Group-by column '{column}' does not exist. Available columns: {list(df.columns)}."
            )
    frame = _apply_conditions(df, conditions or [])
    grouped = frame.groupby(group_by, dropna=False)
    rows = []
    for key, sub in grouped:
        key_values = key if isinstance(key, tuple) else (key,)
        row: dict[str, Any] = {c: _clean_value(v) for c, v in zip(group_by, key_values)}
        for agg in aggregations:
            op = agg.get("op")
            if op not in AGG_OPS:
                raise agents.ToolError(
                    f"Unsupported op '{op}'. Supported ops: {', '.join(AGG_OPS)}."
                )
            column = agg.get("column")
            if op == "count" and column is None:
                alias, value = "count", int(len(sub))
            else:
                if column not in frame.columns:
                    raise agents.ToolError(
                        f"Aggregation column '{column}' does not exist. "
                        f"Available columns: {list(frame.columns)}."
                    )
                series = sub[column]
                if op == "count":
                    alias, value = f"count_{column}", int(series.count())
                elif op == "sum":
                    alias, value = f"sum_{column}", _clean_value(series.sum())
                elif op == "mean":
                    alias, value = f"mean_{column}", _clean_value(series.mean())
                elif op == "median":
                    alias, value = f"median_{column}", _clean_value(series.median())
                elif op == "min":
                    alias, value = f"min_{column}", _clean_value(series.min())
                elif op == "max":
                    alias, value = f"max_{column}", _clean_value(series.max())
                elif op == "std":
                    alias, value = f"std_{column}", _clean_value(series.std())
                else:
                    alias, value = f"nunique_{column}", int(series.nunique(dropna=True))
            row[alias] = value
        rows.append(row)
    if order_by and rows:
        if order_by not in rows[0]:
            raise agents.ToolError(
                f"order_by '{order_by}' is not an aggregation alias of this result."
            )
        rows.sort(key=lambda r: (r[order_by] is None, r[order_by]), reverse=True)
    truncated = len(rows) > MAX_GROUPS
    return {
        "filename": filename or _current[-1],
        "groups": rows[:MAX_GROUPS],
        "total_groups": int(len(rows)),
        "truncated": truncated,
    }
