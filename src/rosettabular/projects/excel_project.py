"""Multi-sheet Excel workbook (.xlsx) project reader and writer."""

from __future__ import annotations

import datetime as dt
import re
import tempfile
import zipfile
from decimal import Decimal
from pathlib import Path

import duckdb
import openpyxl
import polars as pl

from rosettabular.emitters import compile_malloy, emit_m, emit_malloy
from rosettabular.ir import (
    DataType,
    EtlIR,
    ProjectIR,
    RosettabularError,
    SemanticIR,
    TableIR,
    make_diagnostic,
)
from rosettabular.parsers import parse_m
from rosettabular.projects.bundle import (
    ProjectBundle,
    ensure_bundle_layers,
    infer_table_ir_from_df,
    ir_dtype_to_polars,
)
from rosettabular.projects.datamashup import embed_m_into_xlsx, extract_m_from_xlsx
from rosettabular.projects.pbix_project import read_pbix

_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _quote_malloy_ident(name: str) -> str:
    if _SIMPLE_IDENT_RE.match(name):
        return name
    return f"`{name}`"


def _infer_dtype(values: list[object]) -> DataType:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "string"
    if all(isinstance(v, bool) for v in non_null):
        return "bool"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "int64"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "float64"
    if all(isinstance(v, Decimal) for v in non_null):
        return "decimal"
    if all(isinstance(v, dt.datetime) for v in non_null):
        return "datetime"
    if all(isinstance(v, dt.date) for v in non_null):
        return "date"
    return "string"


def _has_powerpivot_model(xlsx_path: Path) -> bool:
    with zipfile.ZipFile(xlsx_path, mode="r") as zf:
        return "xl/model/item.data" in zf.namelist()


def read_excel_project(xlsx_path: Path | str) -> ProjectBundle:
    """Read a multi-sheet ``.xlsx`` workbook (plus optional DataMashup/PowerPivot) into ProjectBundle."""
    path = Path(xlsx_path)
    if not path.exists():
        raise RosettabularError(
            make_diagnostic(
                "IO_FILE_NOT_FOUND",
                f"Excel file not found: {path}",
                source=str(path),
                line=1,
                column=1,
            )
        )

    data_tables: dict[str, pl.DataFrame] = {}
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        for ws in wb.worksheets:
            rows_iter = ws.iter_rows(values_only=True)
            header_row = next(rows_iter, None)
            if header_row is None or all(cell is None for cell in header_row):
                continue
            headers = [str(cell).strip() if cell is not None else "" for cell in header_row]
            # Skip generated Summary sheets when reading data tables back.
            if ws.title == "Summary" and headers == ["table", "measure", "value"]:
                continue
            if any(h == "" for h in headers):
                continue
            raw_rows = [row for row in rows_iter if not all(cell is None for cell in row)]
            series_list: list[pl.Series] = []
            for idx, name in enumerate(headers):
                col_vals: list[object] = [row[idx] if idx < len(row) else None for row in raw_rows]
                dtype = _infer_dtype(col_vals)
                series_list.append(
                    pl.Series(name=name, values=col_vals, dtype=ir_dtype_to_polars(dtype))
                )
            data_tables[ws.title] = pl.DataFrame(series_list)
    finally:
        wb.close()

    etl_ir = EtlIR()
    m_code = extract_m_from_xlsx(path)
    if m_code is not None and m_code.strip():
        etl_ir = parse_m(m_code, source_name=f"{path}:DataMashup")

    semantic_ir = SemanticIR()
    if _has_powerpivot_model(path):
        pp_bundle = read_pbix(path)
        semantic_ir = pp_bundle.ir.semantic
        if not etl_ir.pipelines and pp_bundle.ir.etl.pipelines:
            etl_ir = pp_bundle.ir.etl
    else:
        tables = tuple(
            infer_table_ir_from_df(name, df, f"data/{name}.parquet")
            for name, df in sorted(data_tables.items())
        )
        semantic_ir = SemanticIR(tables=tables)

    return ProjectBundle(
        ir=ProjectIR(name=path.stem, etl=etl_ir, semantic=semantic_ir),
        data_tables=data_tables,
    )


def _compute_summary_rows(bundle: ProjectBundle) -> list[tuple[str, str, object]]:
    tables_with_measures = [t for t in bundle.ir.semantic.tables if t.measures]
    if not tables_with_measures or not bundle.data_tables:
        return []

    rows: list[tuple[str, str, object]] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        abs_paths: dict[str, Path] = {}
        for tname, df in bundle.data_tables.items():
            pq = tmp / f"{tname}.parquet"
            df.write_parquet(pq)
            abs_paths[tname] = pq

        # Build a SemanticIR pointing to the temporary Parquet files.
        remapped_tables: list[TableIR] = []
        for tbl in bundle.ir.semantic.tables:
            src = str(abs_paths[tbl.name]) if tbl.name in abs_paths else tbl.source_path
            remapped_tables.append(
                TableIR(
                    name=tbl.name,
                    source_path=src,
                    columns=tbl.columns,
                    primary_key=tbl.primary_key,
                    dimensions=tbl.dimensions,
                    measures=tbl.measures,
                )
            )
        remapped_ir = SemanticIR(
            tables=tuple(remapped_tables),
            relationships=bundle.ir.semantic.relationships,
        )
        malloy_code = emit_malloy(remapped_ir)

        con = duckdb.connect()
        try:
            for tbl in tables_with_measures:
                if tbl.name not in abs_paths:
                    continue
                measure_names = [_quote_malloy_ident(m.name) for m in tbl.measures]
                query = (
                    f"{_quote_malloy_ident(tbl.name)} -> {{ aggregate: {' '.join(measure_names)} }}"
                )
                sql = compile_malloy(malloy_code, query=query, workdir=tmp)
                cur = con.execute(sql)
                assert cur.description is not None
                cols = [str(d[0]) for d in cur.description]
                row = cur.fetchone()
                if row is None:
                    continue
                for col_name, val in zip(cols, row, strict=True):
                    rows.append((tbl.name, col_name, val))
        finally:
            con.close()
    return rows


def write_excel_project(bundle: ProjectBundle, xlsx_path: Path | str) -> Path:
    """Write a ProjectBundle as a multi-sheet ``.xlsx`` with optional Summary sheet and DataMashup M."""
    out = Path(xlsx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    normalized = ensure_bundle_layers(bundle, data_dir_prefix="data")

    wb = openpyxl.Workbook()
    default_ws = wb.active
    first_sheet_used = False

    for table_name, df in normalized.data_tables.items():
        if not first_sheet_used and default_ws is not None:
            ws = default_ws
            ws.title = table_name
            first_sheet_used = True
        else:
            ws = wb.create_sheet(title=table_name)
        ws.append(list(df.columns))
        for row in df.iter_rows():
            ws.append(list(row))

    summary_rows = _compute_summary_rows(normalized)
    if summary_rows:
        if not first_sheet_used and default_ws is not None:
            sum_ws = default_ws
            sum_ws.title = "Summary"
            first_sheet_used = True
        else:
            sum_ws = wb.create_sheet(title="Summary")
        sum_ws.append(["table", "measure", "value"])
        for tname, mname, val in summary_rows:
            sum_ws.append([tname, mname, val])

    if not first_sheet_used and default_ws is not None:
        default_ws.title = "Data"

    wb.save(out)
    wb.close()

    if normalized.ir.etl.pipelines:
        embed_m_into_xlsx(out, emit_m(normalized.ir.etl))

    return out
