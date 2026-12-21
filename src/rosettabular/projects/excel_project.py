"""Multi-sheet Excel workbook (.xlsx) project reader and writer."""

from __future__ import annotations

import datetime as dt
import os
import re
import tempfile
import warnings
import zipfile
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path, PureWindowsPath

import duckdb
import openpyxl
import polars as pl
from openpyxl.utils import get_column_letter, range_boundaries
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.worksheet.worksheet import Worksheet

from rosettabular.emitters import (
    compile_malloy,
    emit_excel_aggregate_formula,
    emit_excel_row_formula,
    emit_m,
    emit_malloy,
)
from rosettabular.io.excel_to_parquet import _coerce_value
from rosettabular.ir import (
    AddColumnStep,
    BinaryExpr,
    CastExpr,
    ColumnRefExpr,
    DataType,
    Diagnostic,
    EmitError,
    EtlExpr,
    EtlIR,
    EtlPipeline,
    FuncCallExpr,
    IfExpr,
    IsNullExpr,
    LiteralExpr,
    LiteralTableStep,
    MeasureIR,
    ParseError,
    ProjectIR,
    RosettabularError,
    SemanticExpr,
    SemanticIR,
    SourceStep,
    TableIR,
    UnaryExpr,
    make_diagnostic,
)
from rosettabular.parsers import (
    parse_excel_aggregate_formula,
    parse_excel_row_formula,
    parse_m,
)
from rosettabular.parsers.excel_formula_parser import EXCEL_TABLE_NAME_RE
from rosettabular.projects.bundle import (
    ProjectBundle,
    ensure_bundle_layers,
    infer_table_ir_from_df,
    ir_dtype_to_polars,
    safe_child_path,
)
from rosettabular.projects.datamashup import embed_m_into_xlsx, extract_m_from_xlsx
from rosettabular.projects.pbix_project import read_pbix

_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INVALID_EXCEL_SHEET_CHARS_RE = re.compile(r"[\\/*?:\[\]]")
_MALLOY_RESERVED_KEYWORDS: frozenset[str] = frozenset(
    {
        "accept",
        "aggregate",
        "all",
        "and",
        "as",
        "asc",
        "avg",
        "boolean",
        "by",
        "connection",
        "count",
        "date",
        "day",
        "days",
        "declare",
        "desc",
        "dimension",
        "else",
        "except",
        "extend",
        "false",
        "from",
        "group_by",
        "having",
        "hour",
        "hours",
        "import",
        "is",
        "join_cross",
        "join_many",
        "join_one",
        "limit",
        "max",
        "measure",
        "min",
        "minute",
        "minutes",
        "month",
        "months",
        "nest",
        "not",
        "now",
        "null",
        "number",
        "on",
        "or",
        "order",
        "order_by",
        "pick",
        "primary_key",
        "project",
        "quarter",
        "quarters",
        "query",
        "rename",
        "run",
        "second",
        "seconds",
        "select",
        "source",
        "sql",
        "string",
        "sum",
        "table",
        "then",
        "timestamp",
        "timezone",
        "top",
        "true",
        "view",
        "week",
        "weeks",
        "when",
        "where",
        "with",
        "year",
        "years",
    }
)


def _quote_malloy_ident(name: str) -> str:
    if _SIMPLE_IDENT_RE.match(name) and name.lower() not in _MALLOY_RESERVED_KEYWORDS:
        return name
    return f"`{name}`"


def _collect_etl_column_refs(expr: EtlExpr) -> set[str]:
    if isinstance(expr, ColumnRefExpr):
        return {expr.name}
    if isinstance(expr, LiteralExpr):
        return set()
    if isinstance(expr, BinaryExpr):
        return _collect_etl_column_refs(expr.left) | _collect_etl_column_refs(expr.right)
    if isinstance(expr, UnaryExpr):
        return _collect_etl_column_refs(expr.operand)
    if isinstance(expr, IfExpr):
        return (
            _collect_etl_column_refs(expr.condition)
            | _collect_etl_column_refs(expr.then_expr)
            | _collect_etl_column_refs(expr.else_expr)
        )
    if isinstance(expr, (CastExpr, IsNullExpr)):
        return _collect_etl_column_refs(expr.expr)
    if isinstance(expr, FuncCallExpr):
        refs: set[str] = set()
        for arg in expr.args:
            refs |= _collect_etl_column_refs(arg)
        return refs
    return set()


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
    if all(isinstance(v, dt.date) and not isinstance(v, dt.datetime) for v in non_null):
        return "date"
    if all(isinstance(v, dt.date) for v in non_null):
        return "datetime"
    return "string"


def _has_powerpivot_model(xlsx_path: Path) -> bool:
    with zipfile.ZipFile(xlsx_path, mode="r") as zf:
        return "xl/model/item.data" in zf.namelist()


@dataclass(frozen=True)
class _ComputedColumn:
    """A calculated column detected inside a real Excel table (ListObject)."""

    sheet_title: str
    table_name: str
    column_index: int  # 1-based absolute sheet column
    column_name: str
    expr: EtlExpr


@dataclass(frozen=True)
class _SummaryMeasure:
    """A measure parsed from a live formula on the ``Summary`` sheet."""

    table_name: str
    measure_name: str
    expr: SemanticExpr


def _skip_diagnostic(exc: RosettabularError, context: str) -> Diagnostic:
    """Downgrade a formula parse failure to a warning diagnostic (read must not crash)."""
    orig = exc.diagnostic
    span = orig.span
    return make_diagnostic(
        orig.code,
        f"{context}: {orig.message}",
        severity="warning",
        source=span.source if span is not None else "",
        line=span.line if span is not None else None,
        column=span.column if span is not None else None,
        hint=orig.hint,
    )


@dataclass(frozen=True)
class _SheetTableMeta:
    """Metadata derived from ListObject tables on a single worksheet."""

    table_key: str
    totals_rows: frozenset[int]


def _scan_workbook_formulas(
    wb: openpyxl.Workbook,
) -> tuple[
    list[_ComputedColumn],
    list[_SummaryMeasure],
    dict[str, set[int]],
    dict[str, _SheetTableMeta],
    list[Diagnostic],
]:
    """Scan a formula-view workbook for tables, calculated columns, and Summary formulas.

    Returns ``(computed_columns, summary_measures, drop_columns, sheet_meta, diagnostics)``
    where ``drop_columns`` maps sheet titles to 1-based column indices that must be excluded
    from the static-value DataFrame (they are represented in the IR instead).
    Unparseable formulas are collected as warning diagnostics and skipped.
    """
    computed: list[_ComputedColumn] = []
    measures: list[_SummaryMeasure] = []
    drop_columns: dict[str, set[int]] = {}
    sheet_meta: dict[str, _SheetTableMeta] = {}
    diagnostics: list[Diagnostic] = []

    for ws in wb.worksheets:
        handled: set[tuple[int, int]] = set()
        totals_row_indices: set[int] = set()
        sheet_tables = list(ws.tables.values())
        primary_table_key = ws.title
        if len(sheet_tables) == 1:
            only_tbl = sheet_tables[0]
            only_bounds = range_boundaries(only_tbl.ref)
            only_min_row = only_bounds[1] or 1
            only_header_rows = only_tbl.headerRowCount if only_tbl.headerRowCount is not None else 1
            candidate_name = (only_tbl.displayName or only_tbl.name or "").strip()
            if only_min_row == 1 and only_header_rows == 1 and candidate_name:
                primary_table_key = candidate_name

        for tbl in sheet_tables:
            bounds = range_boundaries(tbl.ref)
            min_col = bounds[0] or 1
            min_row = bounds[1] or 1
            max_col = bounds[2] or min_col
            max_row = bounds[3] or min_row
            header_rows = tbl.headerRowCount if tbl.headerRowCount is not None else 1
            totals_rows = tbl.totalsRowCount if tbl.totalsRowCount is not None else 0
            table_name = tbl.displayName or tbl.name
            if min_row != 1 or header_rows != 1:
                diagnostics.append(
                    make_diagnostic(
                        "EXCEL_FORMULA_TABLE_LAYOUT_SKIPPED",
                        f"Table '{table_name}' on sheet '{ws.title}' does not start at row 1 "
                        "with a single header row; its formulas are not imported",
                        severity="warning",
                        source=f"{ws.title}!A1",
                        line=1,
                        column=1,
                    )
                )
                for r in range(min_row, max_row + 1):
                    for c in range(min_col, max_col + 1):
                        handled.add((r, c))
                continue
            headers = [
                str(ws.cell(row=1, column=c).value).strip()
                if ws.cell(row=1, column=c).value is not None
                else ""
                for c in range(min_col, max_col + 1)
            ]
            first_data_row = min_row + header_rows
            last_data_row = max_row - totals_rows
            if totals_rows > 0:
                for tr in range(max(first_data_row, last_data_row + 1), max_row + 1):
                    totals_row_indices.add(tr)
                    for c in range(min_col, max_col + 1):
                        handled.add((tr, c))
            for c in range(min_col, max_col + 1):
                data_rows = list(range(first_data_row, last_data_row + 1))
                cells = [ws.cell(row=r, column=c) for r in data_rows]
                formula_rows = [
                    r for r, cell in zip(data_rows, cells, strict=True) if cell.data_type == "f"
                ]
                for r in formula_rows:
                    handled.add((r, c))
                if not formula_rows:
                    continue
                col_name = headers[c - min_col]
                cell_ref = f"{ws.title}!{get_column_letter(c)}{first_data_row}"
                raw_texts = [ws.cell(row=r, column=c).value for r in formula_rows]
                str_texts = {t for t in raw_texts if isinstance(t, str)}
                if (
                    len(formula_rows) != len(cells)
                    or len(str_texts) != 1
                    or sum(1 for t in raw_texts if isinstance(t, str)) != len(raw_texts)
                ):
                    diagnostics.append(
                        make_diagnostic(
                            "EXCEL_FORMULA_MIXED_COLUMN",
                            f"Column '{col_name}' of table '{table_name}' mixes formula and "
                            "static cells (or differing formulas); read as static values",
                            severity="warning",
                            source=cell_ref,
                            line=1,
                            column=1,
                        )
                    )
                    continue
                formula = next(iter(str_texts))
                try:
                    row_expr = parse_excel_row_formula(
                        formula,
                        table_name=table_name,
                        known_columns=set(headers),
                        source_name=cell_ref,
                    )
                except RosettabularError as exc:
                    diagnostics.append(
                        _skip_diagnostic(exc, f"Calculated column '{col_name}' skipped")
                    )
                    continue
                computed.append(
                    _ComputedColumn(
                        sheet_title=ws.title,
                        table_name=table_name,
                        column_index=c,
                        column_name=col_name,
                        expr=row_expr,
                    )
                )
                drop_columns.setdefault(ws.title, set()).add(c)

        sheet_meta[ws.title] = _SheetTableMeta(
            table_key=primary_table_key,
            totals_rows=frozenset(totals_row_indices),
        )

        if ws.title == "Summary":
            header_values = [ws.cell(row=1, column=c).value for c in (1, 2, 3)]
            header = [str(v).strip() if v is not None else "" for v in header_values]
            if header == ["table", "measure", "value"]:
                for r in range(2, ws.max_row + 1):
                    table_val = ws.cell(row=r, column=1).value
                    measure_val = ws.cell(row=r, column=2).value
                    value_cell = ws.cell(row=r, column=3)
                    if table_val is None and measure_val is None and value_cell.value is None:
                        continue
                    handled.add((r, 3))
                    if value_cell.data_type != "f":
                        # Static fallback values are intentionally not imported into the IR.
                        continue
                    cell_ref = f"Summary!C{r}"
                    if table_val is None or measure_val is None:
                        diagnostics.append(
                            make_diagnostic(
                                "EXCEL_FORMULA_SUMMARY_ROW_SKIPPED",
                                "Summary row is missing a table or measure name; skipped",
                                severity="warning",
                                source=cell_ref,
                                line=1,
                                column=1,
                            )
                        )
                        continue
                    summary_formula = value_cell.value
                    if not isinstance(summary_formula, str):
                        diagnostics.append(
                            make_diagnostic(
                                "EXCEL_FORMULA_SUMMARY_ROW_SKIPPED",
                                "Summary value cell does not contain a plain formula; skipped",
                                severity="warning",
                                source=cell_ref,
                                line=1,
                                column=1,
                            )
                        )
                        continue
                    try:
                        measure_expr = parse_excel_aggregate_formula(
                            summary_formula,
                            table_name=str(table_val).strip(),
                            source_name=cell_ref,
                        )
                    except RosettabularError as exc:
                        diagnostics.append(
                            _skip_diagnostic(exc, f"Summary measure '{measure_val}' skipped")
                        )
                        continue
                    measures.append(
                        _SummaryMeasure(
                            table_name=str(table_val).strip(),
                            measure_name=str(measure_val).strip(),
                            expr=measure_expr,
                        )
                    )

        for r, row in enumerate(ws.iter_rows(), start=1):
            for c, cell in enumerate(row, start=1):
                if cell.data_type == "f" and (r, c) not in handled:
                    diagnostics.append(
                        make_diagnostic(
                            "EXCEL_FORMULA_NOT_IMPORTED",
                            f"Formula cell {cell.coordinate} is outside Excel tables and the "
                            "Summary sheet; not imported into the IR",
                            severity="warning",
                            source=f"{ws.title}!{cell.coordinate}",
                            line=1,
                            column=1,
                        )
                    )

    return (computed, measures, drop_columns, sheet_meta, diagnostics)


def _attach_computed_columns(
    etl_ir: EtlIR,
    computed: list[_ComputedColumn],
    diagnostics: list[Diagnostic],
) -> EtlIR:
    """Merge detected calculated columns into ETL pipelines as AddColumnStep steps."""
    if not computed:
        return etl_ir
    by_table: dict[str, list[_ComputedColumn]] = {}
    for col in computed:
        by_table.setdefault(col.table_name, []).append(col)

    new_pipelines: list[EtlPipeline] = list(etl_ir.pipelines)
    index = {p.name: i for i, p in enumerate(new_pipelines)}
    for table_name, cols in by_table.items():
        add_steps = [AddColumnStep(op="add_column", name=c.column_name, expr=c.expr) for c in cols]
        target = table_name if table_name in index else None
        if target is None:
            for sheet_title in {c.sheet_title for c in cols}:
                if sheet_title in index:
                    target = sheet_title
                    break
        if target is None:
            new_pipelines.append(
                EtlPipeline(
                    name=table_name,
                    steps=(
                        SourceStep(
                            op="source",
                            format="parquet",
                            path=f"data/{table_name}.parquet",
                        ),
                        *add_steps,
                    ),
                )
            )
            index[table_name] = len(new_pipelines) - 1
            continue
        pipe = new_pipelines[index[target]]
        existing = {s.name: s for s in pipe.steps if isinstance(s, AddColumnStep)}
        merged_steps = list(pipe.steps)
        for step in add_steps:
            existing_step = existing.get(step.name)
            if existing_step is not None:
                if existing_step.expr != step.expr:
                    diagnostics.append(
                        make_diagnostic(
                            "EXCEL_FORMULA_ETL_CONFLICT",
                            f"Calculated column '{step.name}' differs between the sheet formula "
                            f"and ETL pipeline '{pipe.name}'; keeping the pipeline definition",
                            severity="warning",
                            source=f"{cols[0].sheet_title}!A1",
                            line=1,
                            column=1,
                        )
                    )
                continue
            merged_steps.append(step)
        new_pipelines[index[target]] = EtlPipeline(name=pipe.name, steps=tuple(merged_steps))
    return EtlIR(pipelines=tuple(new_pipelines))


def _attach_summary_measures(
    tables: tuple[TableIR, ...],
    measures: list[_SummaryMeasure],
    diagnostics: list[Diagnostic],
) -> tuple[TableIR, ...]:
    """Attach Summary-sheet formula measures to their semantic tables."""
    if not measures:
        return tables
    by_name = {t.name: t for t in tables}
    additions: dict[str, list[MeasureIR]] = {}
    for measure in measures:
        table = by_name.get(measure.table_name)
        if table is None:
            diagnostics.append(
                make_diagnostic(
                    "EXCEL_FORMULA_UNKNOWN_TABLE",
                    f"Summary measure '{measure.measure_name}' references unknown table "
                    f"'{measure.table_name}'; skipped",
                    severity="warning",
                    source="Summary!A1",
                    line=1,
                    column=1,
                )
            )
            continue
        existing_names = {m.name for m in table.measures} | {
            m.name for m in additions.get(table.name, [])
        }
        if measure.measure_name in existing_names:
            diagnostics.append(
                make_diagnostic(
                    "EXCEL_FORMULA_DUPLICATE_MEASURE",
                    f"Duplicate Summary measure '{measure.measure_name}' on table "
                    f"'{table.name}'; keeping the first definition",
                    severity="warning",
                    source="Summary!B1",
                    line=1,
                    column=1,
                )
            )
            continue
        additions.setdefault(table.name, []).append(
            MeasureIR(name=measure.measure_name, expr=measure.expr)
        )
    if not additions:
        return tables
    return tuple(
        TableIR(
            name=t.name,
            source_path=t.source_path,
            columns=t.columns,
            primary_key=t.primary_key,
            dimensions=t.dimensions,
            measures=(*t.measures, *additions.get(t.name, [])),
        )
        for t in tables
    )


def _recover_anonymous_pipeline_name(etl_ir: EtlIR, data_tables: dict[str, pl.DataFrame]) -> EtlIR:
    """Recover the pipeline name of an anonymous single-let DataMashup query.

    ``emit_m`` renders a single pipeline as an anonymous ``let`` (no ``shared``
    name), which ``parse_m`` reads back as ``main``. When the query's source path
    clearly points at one of the workbook's data tables, restore that table name
    so single-table workbooks round-trip structurally.
    """
    if len(etl_ir.pipelines) != 1:
        return etl_ir
    pipe = etl_ir.pipelines[0]
    if pipe.name != "main":
        return etl_ir
    source_steps = [s for s in pipe.steps if isinstance(s, SourceStep)]
    if len(source_steps) == 1:
        stem = PureWindowsPath(source_steps[0].path).stem
        if stem in data_tables:
            return EtlIR(pipelines=(EtlPipeline(name=stem, steps=pipe.steps),))
    if (
        not source_steps
        and pipe.steps
        and isinstance(pipe.steps[0], LiteralTableStep)
        and len(data_tables) == 1
    ):
        only_table = next(iter(data_tables))
        return EtlIR(pipelines=(EtlPipeline(name=only_table, steps=pipe.steps),))
    return etl_ir


def read_excel_project(xlsx_path: Path | str) -> ProjectBundle:
    """Read a multi-sheet ``.xlsx`` workbook (plus optional DataMashup/PowerPivot) into ProjectBundle.

    Live formulas inside real Excel tables are imported as ETL calculated columns
    (``AddColumnStep``) and live ``Summary``-sheet aggregate formulas as semantic
    measures. Unparseable formulas are collected as warning diagnostics on
    ``ProjectIR.diagnostics`` and skipped; files without formulas keep the exact
    previous behavior.
    """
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

    diagnostics: list[Diagnostic] = []
    computed: list[_ComputedColumn] = []
    summary_measures: list[_SummaryMeasure] = []
    drop_columns: dict[str, set[int]] = {}
    sheet_meta: dict[str, _SheetTableMeta] = {}
    try:
        wb_formulas = openpyxl.load_workbook(path, data_only=False)
    except Exception as exc:
        raise ParseError(
            make_diagnostic(
                "EXCEL_READ_ERROR",
                f"Failed to read Excel workbook '{path}': {exc}",
                source=str(path),
                line=1,
                column=1,
            )
        ) from exc
    try:
        computed, summary_measures, drop_columns, sheet_meta, scan_diagnostics = (
            _scan_workbook_formulas(wb_formulas)
        )
        diagnostics.extend(scan_diagnostics)
    finally:
        wb_formulas.close()

    data_tables: dict[str, pl.DataFrame] = {}
    try:
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    except Exception as exc:
        raise ParseError(
            make_diagnostic(
                "EXCEL_READ_ERROR",
                f"Failed to read Excel workbook '{path}': {exc}",
                source=str(path),
                line=1,
                column=1,
            )
        ) from exc
    try:
        for ws in wb.worksheets:
            rows_iter = ws.iter_rows(values_only=True)
            header_row = next(rows_iter, None)
            if header_row is None or all(cell is None for cell in header_row):
                continue
            headers = [str(cell).strip() if cell is not None else "" for cell in header_row]
            while headers and headers[-1] == "":
                headers.pop()
            if not headers:
                continue
            # Skip generated Summary sheets when reading data tables back.
            if ws.title == "Summary" and headers == ["table", "measure", "value"]:
                continue
            if any(h == "" for h in headers):
                continue
            meta = sheet_meta.get(ws.title)
            totals_set = meta.totals_rows if meta is not None else frozenset()
            raw_rows: list[tuple[int, tuple[object, ...]]] = []
            for row_idx, row in enumerate(rows_iter, start=2):
                if row_idx in totals_set:
                    continue
                if all(cell is None for cell in row[: len(headers)]):
                    continue
                raw_rows.append((row_idx, row))
            drop = drop_columns.get(ws.title, set())
            series_list: list[pl.Series] = []
            for idx, name in enumerate(headers):
                if (idx + 1) in drop:
                    continue
                col_vals: list[object] = [
                    row[idx] if idx < len(row) else None for _, row in raw_rows
                ]
                dtype = _infer_dtype(col_vals)
                coerced = [
                    _coerce_value(
                        row[idx] if idx < len(row) else None,
                        dtype,
                        source=f"{path}:{ws.title}",
                        row_num=row_idx,
                        col_num=idx + 1,
                        column_name=name,
                    )
                    for row_idx, row in raw_rows
                ]
                series_list.append(
                    pl.Series(name=name, values=coerced, dtype=ir_dtype_to_polars(dtype))
                )
            table_key = meta.table_key if meta is not None else ws.title
            if table_key in data_tables:
                table_key = ws.title
            data_tables[table_key] = pl.DataFrame(series_list)
    finally:
        wb.close()

    etl_ir = EtlIR()
    m_code = extract_m_from_xlsx(path)
    if m_code is not None and m_code.strip():
        etl_ir = parse_m(m_code, source_name=f"{path}:DataMashup")
        etl_ir = _recover_anonymous_pipeline_name(etl_ir, data_tables)
    etl_ir = _attach_computed_columns(etl_ir, computed, diagnostics)

    try:
        has_pp = _has_powerpivot_model(path)
    except (zipfile.BadZipFile, OSError, KeyError) as exc:
        raise ParseError(
            make_diagnostic(
                "EXCEL_READ_ERROR",
                f"Failed to inspect Excel archive '{path}': {exc}",
                source=str(path),
                line=1,
                column=1,
            )
        ) from exc

    semantic_ir = SemanticIR()
    if has_pp:
        pp_bundle = read_pbix(path)
        for tname, pp_df in pp_bundle.data_tables.items():
            data_tables.setdefault(tname, pp_df)
        merged_tables = _attach_summary_measures(
            pp_bundle.ir.semantic.tables, summary_measures, diagnostics
        )
        semantic_ir = SemanticIR(
            tables=merged_tables,
            relationships=pp_bundle.ir.semantic.relationships,
        )
        if not etl_ir.pipelines and pp_bundle.ir.etl.pipelines:
            etl_ir = pp_bundle.ir.etl
        elif pp_bundle.ir.etl.pipelines:
            existing_pipe_names = {p.name for p in etl_ir.pipelines}
            extra_pipes = tuple(
                p for p in pp_bundle.ir.etl.pipelines if p.name not in existing_pipe_names
            )
            if extra_pipes:
                etl_ir = EtlIR(pipelines=(*etl_ir.pipelines, *extra_pipes))
    else:
        tables = tuple(
            infer_table_ir_from_df(name, df, f"data/{name}.parquet")
            for name, df in sorted(data_tables.items())
        )
        tables = _attach_summary_measures(tables, summary_measures, diagnostics)
        semantic_ir = SemanticIR(tables=tables)

    return ProjectBundle(
        ir=ProjectIR(
            name=path.stem,
            etl=etl_ir,
            semantic=semantic_ir,
            diagnostics=tuple(diagnostics),
        ),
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
            pq = safe_child_path(tmp, f"{tname}.parquet", label="table")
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


def _write_literal_cell(
    ws: Worksheet,
    row: int,
    column: int,
    value: object,
    *,
    sheet_name: str,
    col_name: str,
    tz_warned: set[tuple[str, str]],
    notes: list[Diagnostic],
) -> None:
    """Write a literal cell value, preserving leading '=' strings and normalizing tz-aware datetimes."""
    cell = ws.cell(row=row, column=column)
    if isinstance(value, dt.datetime) and value.tzinfo is not None:
        if (sheet_name, col_name) not in tz_warned:
            tz_warned.add((sheet_name, col_name))
            notes.append(
                make_diagnostic(
                    "EXCEL_TIMEZONE_NORMALIZED",
                    f"Timezone-aware datetime values in '{sheet_name}.{col_name}' were "
                    "normalized to naive UTC for Excel output",
                    severity="warning",
                    source=f"{sheet_name}.{col_name}",
                    line=1,
                    column=1,
                )
            )
        value = value.astimezone(dt.timezone.utc).replace(tzinfo=None)
    cell.value = value  # type: ignore[assignment]
    if isinstance(value, str) and value.startswith("="):
        cell.data_type = "s"


def _validate_excel_sheet_names(table_names: list[str], *, source: str) -> None:
    seen_lower: dict[str, str] = {}
    for table_name in table_names:
        if table_name.casefold() == "summary":
            raise EmitError(
                make_diagnostic(
                    "EXCEL_RESERVED_SHEET_NAME",
                    f"Data table name '{table_name}' collides with reserved 'Summary' worksheet",
                    source=source,
                    line=1,
                    column=1,
                )
            )
        if (
            not table_name
            or len(table_name) > 31
            or _INVALID_EXCEL_SHEET_CHARS_RE.search(table_name) is not None
        ):
            raise EmitError(
                make_diagnostic(
                    "EXCEL_INVALID_SHEET_NAME",
                    f"Invalid Excel worksheet name {table_name!r} "
                    "(must be 1..31 chars and cannot contain \\ / * ? : [ ])",
                    source=source,
                    line=1,
                    column=1,
                )
            )
        lowered = table_name.casefold()
        if lowered in seen_lower:
            raise EmitError(
                make_diagnostic(
                    "EXCEL_INVALID_SHEET_NAME",
                    f"Worksheet name collision between '{seen_lower[lowered]}' and '{table_name}'",
                    source=source,
                    line=1,
                    column=1,
                )
            )
        seen_lower[lowered] = table_name


def write_excel_project(
    bundle: ProjectBundle,
    xlsx_path: Path | str,
    *,
    diagnostics: list[Diagnostic] | None = None,
) -> Path:
    """Write a ProjectBundle as a multi-sheet ``.xlsx`` with live formulas and DataMashup M.

    Data sheets are defined as real Excel tables (ListObjects) so structured
    references resolve. ``Summary`` measures that map onto the formula safe subset
    are written as LIVE formulas (e.g. ``=SUM(sales[amount])``); measures outside
    the subset fall back to static precomputed values with a diagnostic note.
    ETL ``AddColumnStep``s are written as calculated-column formula cells.

    Fallback notes are appended to ``diagnostics`` when a list is passed;
    otherwise they are emitted as Python warnings.
    """
    out = Path(xlsx_path)
    normalized = ensure_bundle_layers(bundle, data_dir_prefix="data")
    _validate_excel_sheet_names(list(normalized.data_tables.keys()), source=str(out))
    notes: list[Diagnostic] = []
    tz_warned: set[tuple[str, str]] = set()

    def note(code: str, message: str, *, source: str = "") -> None:
        notes.append(
            make_diagnostic(code, message, severity="warning", source=source, line=1, column=1)
        )

    wb = openpyxl.Workbook()
    tmp_path: Path | None = None
    try:
        default_ws = wb.active
        first_sheet_used = False
        valid_table_names: set[str] = set()

        add_columns_by_table: dict[str, list[AddColumnStep]] = {}
        for pipe in normalized.ir.etl.pipelines:
            add_steps = [s for s in pipe.steps if isinstance(s, AddColumnStep)]
            if add_steps:
                add_columns_by_table.setdefault(pipe.name, []).extend(add_steps)

        for table_name, df in normalized.data_tables.items():
            if not first_sheet_used and default_ws is not None:
                ws = default_ws
                ws.title = table_name
                first_sheet_used = True
            else:
                ws = wb.create_sheet(title=table_name)
            col_names = list(df.columns)
            for c_idx, col_name in enumerate(col_names, start=1):
                _write_literal_cell(
                    ws,
                    1,
                    c_idx,
                    col_name,
                    sheet_name=table_name,
                    col_name=col_name,
                    tz_warned=tz_warned,
                    notes=notes,
                )
            for r_idx, row in enumerate(df.iter_rows(), start=2):
                for c_idx, (col_name, val) in enumerate(zip(col_names, row, strict=True), start=1):
                    _write_literal_cell(
                        ws,
                        r_idx,
                        c_idx,
                        val,
                        sheet_name=table_name,
                        col_name=col_name,
                        tz_warned=tz_warned,
                        notes=notes,
                    )

            has_rows = df.height >= 1
            valid_name = bool(EXCEL_TABLE_NAME_RE.match(table_name))
            if has_rows and not valid_name:
                note(
                    "EXCEL_TABLE_NAME_INVALID",
                    f"Table '{table_name}' is not a valid Excel table name; no ListObject is "
                    "defined and live formulas are disabled for this sheet",
                    source=table_name,
                )
            if has_rows and valid_name:
                total_cols = len(df.columns)
                written_names = set(df.columns)
                raw_steps = add_columns_by_table.get(table_name, [])
                last_idx_by_name = {step.name: idx for idx, step in enumerate(raw_steps)}
                deduped_steps = [
                    step for idx, step in enumerate(raw_steps) if last_idx_by_name[step.name] == idx
                ]
                for step in deduped_steps:
                    if step.name in written_names:
                        note(
                            "EXCEL_FORMULA_COLUMN_SKIPPED",
                            f"Calculated column '{step.name}' duplicates an existing column on "
                            f"table '{table_name}'; skipped",
                            source=table_name,
                        )
                        continue
                    missing_refs = sorted(
                        ref
                        for ref in _collect_etl_column_refs(step.expr)
                        if ref not in written_names
                    )
                    if missing_refs:
                        note(
                            "EXCEL_FORMULA_COLUMN_SKIPPED",
                            f"Calculated column '{step.name}' on table '{table_name}' references "
                            f"column(s) not present on the sheet ({', '.join(missing_refs)}); skipped",
                            source=table_name,
                        )
                        continue
                    try:
                        column_formula = emit_excel_row_formula(step.expr, table_name=table_name)
                    except RosettabularError as exc:
                        note(
                            "EXCEL_FORMULA_COLUMN_SKIPPED",
                            f"Calculated column '{step.name}' on table '{table_name}' is outside "
                            f"the formula safe subset and was not written: {exc.diagnostic.message}",
                            source=table_name,
                        )
                        continue
                    total_cols += 1
                    written_names.add(step.name)
                    _write_literal_cell(
                        ws,
                        1,
                        total_cols,
                        step.name,
                        sheet_name=table_name,
                        col_name=step.name,
                        tz_warned=tz_warned,
                        notes=notes,
                    )
                    for r in range(2, df.height + 2):
                        ws.cell(row=r, column=total_cols, value=column_formula)
                ref = f"A1:{get_column_letter(total_cols)}{df.height + 1}"
                excel_table = Table(displayName=table_name, ref=ref)
                excel_table.tableStyleInfo = TableStyleInfo(
                    name="TableStyleMedium9",
                    showFirstColumn=False,
                    showLastColumn=False,
                    showRowStripes=True,
                    showColumnStripes=False,
                )
                ws.add_table(excel_table)
                valid_table_names.add(table_name)
            elif add_columns_by_table.get(table_name):
                note(
                    "EXCEL_FORMULA_COLUMN_SKIPPED",
                    f"Calculated columns on table '{table_name}' were not written (the sheet has "
                    "no data rows or no valid Excel table name)",
                    source=table_name,
                )

        # Summary sheet: live formulas where possible, static values otherwise.
        pending: list[tuple[str, str, str | None, str]] = []
        for tbl in normalized.ir.semantic.tables:
            if not tbl.measures:
                continue
            column_types: dict[str, DataType] = {c.name: c.data_type for c in tbl.columns}
            for measure in tbl.measures:
                measure_formula: str | None = None
                reason = ""
                if tbl.name not in valid_table_names:
                    reason = f"table '{tbl.name}' has no Excel ListObject"
                else:
                    try:
                        measure_formula = emit_excel_aggregate_formula(
                            measure.expr,
                            table_name=tbl.name,
                            column_types=column_types,
                            valid_tables=valid_table_names,
                        )
                    except RosettabularError as exc:
                        reason = exc.diagnostic.message
                pending.append((tbl.name, measure.name, measure_formula, reason))

        summary_entries: list[tuple[str, str, object, bool]] = []
        if pending:
            static_map: dict[tuple[str, str], object] = {}
            if any(f is None for _, _, f, _ in pending) and normalized.data_tables:
                for tname, mname, val in _compute_summary_rows(normalized):
                    static_map[(tname, mname)] = val
            for tname, mname, measure_formula, reason in pending:
                if measure_formula is not None:
                    summary_entries.append((tname, mname, measure_formula, True))
                    continue
                note(
                    "EXCEL_MEASURE_STATIC_FALLBACK",
                    f"Measure '{mname}' on table '{tname}' is written as a static value ({reason})",
                    source="Summary",
                )
                if (tname, mname) in static_map:
                    summary_entries.append((tname, mname, static_map[(tname, mname)], False))
                else:
                    note(
                        "EXCEL_MEASURE_SKIPPED",
                        f"Measure '{mname}' on table '{tname}' has no computable static value; "
                        "Summary row skipped",
                        source="Summary",
                    )

        if summary_entries:
            if not first_sheet_used and default_ws is not None:
                sum_ws = default_ws
                sum_ws.title = "Summary"
                first_sheet_used = True
            else:
                sum_ws = wb.create_sheet(title="Summary")
            for c_idx, hdr in enumerate(("table", "measure", "value"), start=1):
                sum_ws.cell(row=1, column=c_idx, value=hdr)
            for r_idx, (tname, mname, value, is_formula) in enumerate(summary_entries, start=2):
                _write_literal_cell(
                    sum_ws,
                    r_idx,
                    1,
                    tname,
                    sheet_name="Summary",
                    col_name="table",
                    tz_warned=tz_warned,
                    notes=notes,
                )
                _write_literal_cell(
                    sum_ws,
                    r_idx,
                    2,
                    mname,
                    sheet_name="Summary",
                    col_name="measure",
                    tz_warned=tz_warned,
                    notes=notes,
                )
                if is_formula and isinstance(value, str):
                    sum_ws.cell(row=r_idx, column=3, value=value)
                else:
                    _write_literal_cell(
                        sum_ws,
                        r_idx,
                        3,
                        value,
                        sheet_name="Summary",
                        col_name="value",
                        tz_warned=tz_warned,
                        notes=notes,
                    )

        if not first_sheet_used and default_ws is not None:
            default_ws.title = "Data"

        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out.stem}_",
            suffix=".xlsx.tmp",
            dir=out.parent,
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        wb.save(tmp_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        wb.close()

    try:
        if normalized.ir.etl.pipelines:
            embed_m_into_xlsx(tmp_path, emit_m(normalized.ir.etl))
        os.replace(tmp_path, out)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    if diagnostics is not None:
        diagnostics.extend(notes)
    else:
        for diag in notes:
            warnings.warn(f"[{diag.code}] {diag.message}", stacklevel=2)

    return out
