"""Excel to Parquet ingestion layer."""

from __future__ import annotations

import datetime as dt
import zipfile
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path

import openpyxl
import polars as pl
from polars.datatypes import DataTypeClass

from rosettabular.ir.diagnostics import ParseError, RosettabularError, make_diagnostic
from rosettabular.ir.etl_ir import DataType

_POLARS_TYPE_MAP: dict[DataType, pl.DataType | DataTypeClass] = {
    "int64": pl.Int64,
    "float64": pl.Float64,
    "decimal": pl.Decimal(18, 4),
    "string": pl.String,
    "bool": pl.Boolean,
    "date": pl.Date,
    "datetime": pl.Datetime,
}


def _to_polars_dtype(data_type: DataType) -> pl.DataType | DataTypeClass:
    return _POLARS_TYPE_MAP[data_type]


def _coerce_value(
    value: object,
    data_type: DataType,
    *,
    source: str,
    row_num: int,
    col_num: int,
    column_name: str,
) -> object:
    if value is None:
        return None
    try:
        if data_type == "int64":
            if isinstance(value, bool):
                raise ValueError("boolean value cannot be converted to int64")
            if isinstance(value, int):
                return value
            if isinstance(value, float):
                if not value.is_integer():
                    raise ValueError(f"non-integer float {value!r}")
                return int(value)
            if isinstance(value, str):
                return int(value.strip())
            raise ValueError(f"unsupported value {value!r}")
        if data_type == "float64":
            if isinstance(value, bool):
                raise ValueError("boolean value cannot be converted to float64")
            if isinstance(value, (int, float, Decimal)):
                return float(value)
            if isinstance(value, str):
                return float(value.strip())
            raise ValueError(f"unsupported value {value!r}")
        if data_type == "decimal":
            if isinstance(value, bool):
                raise ValueError("boolean value cannot be converted to decimal")
            if isinstance(value, Decimal):
                return value
            if isinstance(value, (int, float)):
                return Decimal(str(value))
            if isinstance(value, str):
                return Decimal(value.strip())
            raise ValueError(f"unsupported value {value!r}")
        if data_type == "string":
            return str(value)
        if data_type == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in {"true", "1", "yes"}:
                    return True
                if lowered in {"false", "0", "no"}:
                    return False
            raise ValueError(f"unsupported boolean value {value!r}")
        if data_type == "date":
            if isinstance(value, dt.datetime):
                return value.date()
            if isinstance(value, dt.date):
                return value
            if isinstance(value, str):
                return dt.date.fromisoformat(value.strip())
            raise ValueError(f"unsupported date value {value!r}")
        if data_type == "datetime":
            if isinstance(value, dt.datetime):
                return value
            if isinstance(value, dt.date):
                return dt.datetime(value.year, value.month, value.day)
            if isinstance(value, str):
                return dt.datetime.fromisoformat(value.strip())
            raise ValueError(f"unsupported datetime value {value!r}")
    except (ValueError, InvalidOperation) as exc:
        raise RosettabularError(
            make_diagnostic(
                "IO_TYPE_CONVERSION_ERROR",
                f"Column '{column_name}' value {value!r} cannot be converted to '{data_type}': {exc}",
                source=source,
                line=row_num,
                column=col_num,
            )
        ) from exc
    return value


def _infer_column_dtype(values: list[object]) -> DataType:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "string"
    if all(isinstance(v, bool) for v in non_null):
        return "bool"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "int64"
    if all((isinstance(v, (int, float)) and not isinstance(v, bool)) for v in non_null):
        return "float64"
    if all(isinstance(v, Decimal) for v in non_null):
        return "decimal"
    if all(isinstance(v, dt.date) and not isinstance(v, dt.datetime) for v in non_null):
        return "date"
    if all(isinstance(v, dt.date) for v in non_null):
        return "datetime"
    return "string"


def excel_to_parquet(
    excel_path: Path | str,
    parquet_path: Path | str,
    *,
    sheet: str | int = 0,
    schema: Mapping[str, DataType] | None = None,
) -> Path:
    """Read an Excel worksheet and write it to Parquet with inferred or explicit schema."""
    src_path = Path(excel_path)
    dst_path = Path(parquet_path)
    src_label = str(src_path)

    if not src_path.exists():
        raise RosettabularError(
            make_diagnostic(
                "IO_FILE_NOT_FOUND",
                f"Excel file not found: {src_path}",
                source=src_label,
                line=1,
                column=1,
            )
        )

    try:
        workbook = openpyxl.load_workbook(src_path, data_only=True, read_only=True)
    except (zipfile.BadZipFile, OSError, KeyError, ValueError) as exc:
        raise ParseError(
            make_diagnostic(
                "EXCEL_READ_ERROR",
                f"Failed to read Excel workbook '{src_path}': {exc}",
                source=src_label,
                line=1,
                column=1,
            )
        ) from exc
    try:
        if isinstance(sheet, int):
            if sheet < 0 or sheet >= len(workbook.sheetnames):
                raise RosettabularError(
                    make_diagnostic(
                        "IO_SHEET_NOT_FOUND",
                        f"Sheet index {sheet} out of range (available: {workbook.sheetnames})",
                        source=src_label,
                        line=1,
                        column=1,
                    )
                )
            worksheet = workbook.worksheets[sheet]
        elif sheet in workbook.sheetnames:
            worksheet = workbook[sheet]
        elif sheet.isascii() and sheet.isdigit():
            idx = int(sheet)
            if idx < 0 or idx >= len(workbook.sheetnames):
                raise RosettabularError(
                    make_diagnostic(
                        "IO_SHEET_NOT_FOUND",
                        f"Sheet '{sheet}' not found (available: {workbook.sheetnames})",
                        source=src_label,
                        line=1,
                        column=1,
                    )
                )
            worksheet = workbook.worksheets[idx]
        else:
            raise RosettabularError(
                make_diagnostic(
                    "IO_SHEET_NOT_FOUND",
                    f"Sheet '{sheet}' not found (available: {workbook.sheetnames})",
                    source=src_label,
                    line=1,
                    column=1,
                )
            )

        rows_iter = worksheet.iter_rows(values_only=True)
        header_row = next(rows_iter, None)
        if header_row is None or all(cell is None for cell in header_row):
            raise RosettabularError(
                make_diagnostic(
                    "IO_EMPTY_SHEET",
                    f"Sheet '{worksheet.title}' is empty or missing a header row",
                    source=src_label,
                    line=1,
                    column=1,
                )
            )

        headers: list[str] = []
        seen_headers: set[str] = set()
        for col_idx, raw_header in enumerate(header_row, start=1):
            if raw_header is None or str(raw_header).strip() == "":
                raise RosettabularError(
                    make_diagnostic(
                        "IO_INVALID_HEADER",
                        f"Header cell at column {col_idx} is empty",
                        source=src_label,
                        line=1,
                        column=col_idx,
                    )
                )
            name = str(raw_header).strip()
            if name in seen_headers:
                raise RosettabularError(
                    make_diagnostic(
                        "IO_DUPLICATE_HEADER",
                        f"Duplicate column header '{name}'",
                        source=src_label,
                        line=1,
                        column=col_idx,
                    )
                )
            seen_headers.add(name)
            headers.append(name)

        if schema is not None:
            missing_cols = [col for col in schema if col not in seen_headers]
            if missing_cols:
                raise RosettabularError(
                    make_diagnostic(
                        "IO_SCHEMA_MISMATCH",
                        f"Schema specifies missing column(s): {', '.join(missing_cols)}",
                        source=src_label,
                        line=1,
                        column=1,
                    )
                )

        column_values: dict[str, list[object]] = {name: [] for name in headers}
        raw_rows: list[tuple[int, tuple[object, ...]]] = []
        for row_idx, row in enumerate(rows_iter, start=2):
            if all(cell is None for cell in row):
                continue
            raw_rows.append((row_idx, row))
            for col_idx, name in enumerate(headers):
                cell = row[col_idx] if col_idx < len(row) else None
                column_values[name].append(cell)
    finally:
        workbook.close()

    series_list: list[pl.Series] = []
    for col_idx, name in enumerate(headers, start=1):
        target_type: DataType = (
            schema[name]
            if schema is not None and name in schema
            else _infer_column_dtype(column_values[name])
        )
        coerced: list[object] = []
        for row_idx, raw_row in raw_rows:
            raw_cell = raw_row[col_idx - 1] if col_idx - 1 < len(raw_row) else None
            coerced.append(
                _coerce_value(
                    raw_cell,
                    target_type,
                    source=src_label,
                    row_num=row_idx,
                    col_num=col_idx,
                    column_name=name,
                )
            )
        series_list.append(
            pl.Series(name=name, values=coerced, dtype=_to_polars_dtype(target_type), strict=True)
        )

    df = pl.DataFrame(series_list)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(dst_path)
    return dst_path
