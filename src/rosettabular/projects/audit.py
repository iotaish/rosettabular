"""Migration coverage and safe-subset audit diagnostics across all project formats."""

from __future__ import annotations

import json
import re
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import openpyxl
from openpyxl.utils import get_column_letter, range_boundaries
from pydantic import BaseModel, ConfigDict

from rosettabular.ir import Diagnostic, ParseError, RosettabularError, make_diagnostic
from rosettabular.parsers import (
    parse_dax,
    parse_excel_aggregate_formula,
    parse_excel_row_formula,
    parse_m,
    parse_malloy,
    parse_polars,
    parse_tmdl,
)
from rosettabular.parsers.tmdl_parser import parse_tmdl_partitions
from rosettabular.projects.datamashup import decode_datamashup_bytes, extract_m_from_xlsx
from rosettabular.projects.pbip_project import _parse_expressions_tmdl
from rosettabular.projects.pbit_project import _TMSL_TYPE_TO_IR, _decode_pbit_text, _join_expr
from rosettabular.projects.pbix_project import (
    _frame_to_records,
    _is_m_query_expression,
    _is_system_table,
)
from rosettabular.projects.python_project import _has_executable_python

AuditCategory = Literal["etl", "dimension", "measure", "relationship"]
ProjectFormatName = Literal["excel", "pbip", "pbit", "pbix", "python"]


class AuditItem(BaseModel):
    """Result of auditing a single ETL query, dimension, measure, or relationship."""

    model_config = ConfigDict(frozen=True)

    category: AuditCategory
    name: str
    supported: bool
    diagnostic: Diagnostic | None = None


class AuditSummary(BaseModel):
    """Aggregate coverage summary for a report or single category."""

    model_config = ConfigDict(frozen=True)

    total: int
    supported: int
    unsupported: int
    coverage_ratio: float


class AuditReport(BaseModel):
    """Structured safe-subset coverage report for a project file or directory."""

    model_config = ConfigDict(frozen=True)

    source: str
    format: str
    summary: AuditSummary
    by_category: dict[str, AuditSummary]
    error_code_counts: dict[str, int]
    items: tuple[AuditItem, ...]


def detect_project_format(input_path: Path) -> ProjectFormatName:
    """Detect project format from path extension or directory layout."""
    if input_path.is_dir():
        if list(input_path.glob("*.pbip")) or list(input_path.glob("*.SemanticModel")):
            return "pbip"
        if (input_path / "pyproject.toml").exists() or (
            input_path / "semantic" / "model.malloy"
        ).exists():
            return "python"
        raise ValueError(f"Cannot detect project format for directory '{input_path}'.")
    suffix = input_path.suffix.lower()
    if suffix == ".xlsx":
        return "excel"
    if suffix == ".pbip":
        return "pbip"
    if suffix == ".pbit":
        return "pbit"
    if suffix == ".pbix":
        return "pbix"
    raise ValueError(f"Cannot detect project format for '{input_path}'.")


def _summarize(items: list[AuditItem]) -> AuditSummary:
    total = len(items)
    supported = sum(1 for item in items if item.supported)
    unsupported = total - supported
    ratio = round(supported / total, 4) if total > 0 else 1.0
    return AuditSummary(
        total=total,
        supported=supported,
        unsupported=unsupported,
        coverage_ratio=ratio,
    )


def _build_report(source: str, fmt: str, items: list[AuditItem]) -> AuditReport:
    by_cat: dict[str, AuditSummary] = {}
    for cat in ("etl", "dimension", "measure", "relationship"):
        cat_items = [item for item in items if item.category == cat]
        if cat_items:
            by_cat[cat] = _summarize(cat_items)

    codes = Counter(
        item.diagnostic.code for item in items if not item.supported and item.diagnostic is not None
    )
    return AuditReport(
        source=source,
        format=fmt,
        summary=_summarize(items),
        by_category=by_cat,
        error_code_counts=dict(sorted(codes.items(), key=lambda kv: (-kv[1], kv[0]))),
        items=tuple(items),
    )


def _audit_dax_item(
    category: AuditCategory,
    table_name: str,
    item_name: str,
    expr: str,
    *,
    known_columns: frozenset[str],
    known_measures: frozenset[str],
    source_name: str,
) -> AuditItem:
    qualified = f"{table_name}.{item_name}"
    try:
        parse_dax(
            expr,
            table_name=table_name,
            known_columns=known_columns,
            known_measures=known_measures,
            source_name=f"{source_name}:{qualified}",
        )
        return AuditItem(category=category, name=qualified, supported=True)
    except RosettabularError as exc:
        return AuditItem(
            category=category,
            name=qualified,
            supported=False,
            diagnostic=exc.diagnostic,
        )


def _audit_m_item(name: str, expr: str, *, source_name: str) -> AuditItem:
    try:
        parse_m(expr, pipeline_name=name, source_name=f"{source_name}:etl.{name}")
        return AuditItem(category="etl", name=name, supported=True)
    except RosettabularError as exc:
        return AuditItem(
            category="etl",
            name=name,
            supported=False,
            diagnostic=exc.diagnostic,
        )


def _audit_relationship(
    name: str,
    cross_filter: str,
    cardinality: str,
    *,
    source_name: str,
) -> AuditItem:
    cf_norm = cross_filter.lower()
    if cf_norm not in {"onedirection", "singledirection", "single"}:
        return AuditItem(
            category="relationship",
            name=name,
            supported=False,
            diagnostic=make_diagnostic(
                "UNSUPPORTED_CROSS_FILTER",
                f"Unsupported cross-filtering behavior '{cross_filter}'",
                source=source_name,
                line=1,
                column=1,
            ),
        )
    card_norm = cardinality.lower()
    if card_norm not in {"m:1", "manytoone", "many_to_one", "many-to-one"}:
        return AuditItem(
            category="relationship",
            name=name,
            supported=False,
            diagnostic=make_diagnostic(
                "UNSUPPORTED_CARDINALITY",
                f"Only many-to-one relationships are supported (got '{cardinality}')",
                source=source_name,
                line=1,
                column=1,
            ),
        )
    return AuditItem(category="relationship", name=name, supported=True)


def audit_pbixray_model(
    model: object,
    *,
    source_name: str,
    fmt: str = "pbix",
) -> AuditReport:
    """Audit safe-subset coverage of a PBIXRay instance without aborting on errors."""
    items: list[AuditItem] = []

    schema_records = _frame_to_records(getattr(model, "schema", None))
    calc_records = _frame_to_records(getattr(model, "dax_columns", None))
    measure_records = _frame_to_records(getattr(model, "dax_measures", None))
    rel_records = _frame_to_records(getattr(model, "relationships", None))
    pq_records = _frame_to_records(getattr(model, "power_query", None))

    cols_by_table: dict[str, set[str]] = {}
    for rec in schema_records:
        tname = str(rec.get("TableName") or "")
        cname = str(rec.get("ColumnName") or "")
        if tname and cname and not _is_system_table(tname):
            cols_by_table.setdefault(tname, set()).add(cname)
    for rec in calc_records:
        tname = str(rec.get("TableName") or "")
        cname = str(rec.get("ColumnName") or rec.get("Name") or "")
        if tname and cname and not _is_system_table(tname):
            cols_by_table.setdefault(tname, set()).add(cname)

    measures_by_table: dict[str, set[str]] = {}
    for rec in measure_records:
        tname = str(rec.get("TableName") or "")
        mname = str(rec.get("Name") or "")
        if tname and mname and not _is_system_table(tname):
            measures_by_table.setdefault(tname, set()).add(mname)

    seen_pq_names: set[str] = set()
    for rec in pq_records:
        tname = str(rec.get("TableName") or "")
        expr = str(rec.get("Expression") or "")
        if not tname or _is_system_table(tname) or not expr.strip():
            continue
        items.append(_audit_m_item(tname, expr, source_name=source_name))
        seen_pq_names.add(tname)

    m_param_records = _frame_to_records(getattr(model, "m_parameters", None))
    for rec in m_param_records:
        pname = str(rec.get("ParameterName") or rec.get("Name") or "")
        expr = str(rec.get("Expression") or "")
        if (
            not pname
            or _is_system_table(pname)
            or pname in seen_pq_names
            or not _is_m_query_expression(expr)
        ):
            continue
        items.append(_audit_m_item(pname, expr, source_name=source_name))
        seen_pq_names.add(pname)

    for rec in calc_records:
        tname = str(rec.get("TableName") or "")
        cname = str(rec.get("ColumnName") or rec.get("Name") or "")
        expr = str(rec.get("Expression") or "")
        if not tname or not cname or not expr or _is_system_table(tname):
            continue
        items.append(
            _audit_dax_item(
                "dimension",
                tname,
                cname,
                expr,
                known_columns=frozenset(cols_by_table.get(tname, set())),
                known_measures=frozenset(measures_by_table.get(tname, set())),
                source_name=source_name,
            )
        )

    for rec in measure_records:
        tname = str(rec.get("TableName") or "")
        mname = str(rec.get("Name") or "")
        expr = str(rec.get("Expression") or "")
        if not tname or not mname or not expr or _is_system_table(tname):
            continue
        items.append(
            _audit_dax_item(
                "measure",
                tname,
                mname,
                expr,
                known_columns=frozenset(cols_by_table.get(tname, set())),
                known_measures=frozenset(measures_by_table.get(tname, set())),
                source_name=source_name,
            )
        )

    for rec in rel_records:
        from_t = str(rec.get("FromTableName") or "")
        from_c = str(rec.get("FromColumnName") or "")
        to_t = str(rec.get("ToTableName") or "")
        to_c = str(rec.get("ToColumnName") or "")
        if _is_system_table(from_t) or _is_system_table(to_t):
            continue
        is_active = rec.get("IsActive", True)
        if is_active is not None and not bool(is_active):
            continue
        rel_name = f"{from_t}.{from_c} -> {to_t}.{to_c}"
        items.append(
            _audit_relationship(
                rel_name,
                str(rec.get("CrossFilteringBehavior") or "OneDirection"),
                str(rec.get("Cardinality") or "M:1"),
                source_name=source_name,
            )
        )

    return _build_report(source_name, fmt, items)


def _audit_pbix(path: Path) -> AuditReport:
    from pbixray import PBIXRay  # pyright: ignore[reportMissingTypeStubs]

    try:
        model: Any = PBIXRay(str(path))
    except Exception as exc:
        raise ParseError(
            make_diagnostic(
                "PBIX_READ_ERROR",
                f"Failed to read PBIX file '{path}': {exc}",
                source=str(path),
                line=1,
                column=1,
            )
        ) from exc
    try:
        return audit_pbixray_model(model, source_name=str(path), fmt="pbix")
    finally:
        close_fn = getattr(model, "close", None)
        if callable(close_fn):
            close_fn()


def _audit_pbit(path: Path) -> AuditReport:
    items: list[AuditItem] = []
    source_name = str(path)
    try:
        with zipfile.ZipFile(path, mode="r") as zf:
            names = set(zf.namelist())
            if "DataModelSchema" not in names:
                raise ParseError(
                    make_diagnostic(
                        "PBIT_MISSING_SCHEMA",
                        "PBIT archive does not contain DataModelSchema",
                        source=source_name,
                        line=1,
                        column=1,
                    )
                )
            schema_bytes = zf.read("DataModelSchema")
            mashup_raw = zf.read("DataMashup") if "DataMashup" in names else None
    except ParseError:
        raise
    except (zipfile.BadZipFile, OSError, KeyError, zlib.error) as exc:
        raise ParseError(
            make_diagnostic(
                "PBIT_BAD_ZIP",
                f"Failed to read PBIT archive '{path}': {exc}",
                source=source_name,
                line=1,
                column=1,
            )
        ) from exc

    schema_text = _decode_pbit_text(schema_bytes, source_name=f"{source_name}:DataModelSchema")
    try:
        schema = json.loads(schema_text)
    except json.JSONDecodeError as exc:
        raise ParseError(
            make_diagnostic(
                "PBIT_INVALID_JSON",
                f"Failed to parse DataModelSchema JSON: {exc.msg}",
                source=f"{source_name}:DataModelSchema",
                line=exc.lineno,
                column=exc.colno,
            )
        ) from exc
    if not isinstance(schema, dict):
        raise ParseError(
            make_diagnostic(
                "PBIT_INVALID_SCHEMA",
                "DataModelSchema root must be a JSON object",
                source=f"{source_name}:DataModelSchema",
                line=1,
                column=1,
            )
        )
    model = schema.get("model", {})
    if not isinstance(model, dict):
        raise ParseError(
            make_diagnostic(
                "PBIT_INVALID_SCHEMA",
                "DataModelSchema 'model' field must be a JSON object",
                source=f"{source_name}:DataModelSchema",
                line=1,
                column=1,
            )
        )

    partition_tables: set[str] = set()
    for tbl in model.get("tables", []):
        if not isinstance(tbl, dict):
            continue
        tname = str(tbl.get("name", ""))
        if not tname or _is_system_table(tname):
            continue
        known_cols = frozenset(
            str(c.get("name", "")) for c in tbl.get("columns", []) if c.get("name")
        )
        measure_names = frozenset(str(m.get("name", "")) for m in tbl.get("measures", []))
        for col in tbl.get("columns", []):
            cname = str(col.get("name", ""))
            if col.get("type") == "calculated":
                items.append(
                    _audit_dax_item(
                        "dimension",
                        tname,
                        cname,
                        _join_expr(col.get("expression")),
                        known_columns=known_cols,
                        known_measures=measure_names,
                        source_name=source_name,
                    )
                )
            else:
                dt_raw = str(col.get("dataType", "string"))
                if dt_raw not in _TMSL_TYPE_TO_IR:
                    items.append(
                        AuditItem(
                            category="dimension",
                            name=f"{tname}.{cname}",
                            supported=False,
                            diagnostic=make_diagnostic(
                                "PBIT_UNSUPPORTED_TYPE",
                                f"Unsupported TMSL dataType '{dt_raw}' on {tname}.{cname}",
                                source=f"{source_name}:DataModelSchema",
                                line=1,
                                column=1,
                            ),
                        )
                    )
        for measure in tbl.get("measures", []):
            items.append(
                _audit_dax_item(
                    "measure",
                    tname,
                    str(measure.get("name", "")),
                    _join_expr(measure.get("expression")),
                    known_columns=known_cols,
                    known_measures=measure_names,
                    source_name=source_name,
                )
            )
        for part in tbl.get("partitions", []):
            src = part.get("source", {})
            if src.get("type") == "m":
                m_text = _join_expr(src.get("expression"))
                if m_text.strip():
                    partition_tables.add(tname)
                    items.append(_audit_m_item(tname, m_text, source_name=source_name))

    if mashup_raw is not None:
        if not partition_tables:
            try:
                m_text = decode_datamashup_bytes(
                    mashup_raw, source_name=f"{source_name}:DataMashup"
                )
                items.append(_audit_m_item("DataMashup", m_text, source_name=source_name))
            except RosettabularError as exc:
                items.append(
                    AuditItem(
                        category="etl",
                        name="DataMashup",
                        supported=False,
                        diagnostic=exc.diagnostic,
                    )
                )
        else:
            try:
                m_text = decode_datamashup_bytes(
                    mashup_raw, source_name=f"{source_name}:DataMashup"
                )
                if re.search(r"\bshared\b", m_text):
                    parsed_mashup = parse_m(m_text, source_name=f"{source_name}:DataMashup")
                    for pipe in parsed_mashup.pipelines:
                        if pipe.name not in partition_tables:
                            items.append(AuditItem(category="etl", name=pipe.name, supported=True))
            except RosettabularError as exc:
                items.append(
                    AuditItem(
                        category="etl",
                        name="DataMashup",
                        supported=False,
                        diagnostic=exc.diagnostic,
                    )
                )

    for rel in model.get("relationships", []):
        if not isinstance(rel, dict):
            continue
        is_active = rel.get("isActive", True)
        if is_active is not None and not bool(is_active):
            continue
        from_t = str(rel.get("fromTable") or "")
        from_c = str(rel.get("fromColumn") or "")
        to_t = str(rel.get("toTable") or "")
        to_c = str(rel.get("toColumn") or "")
        if _is_system_table(from_t) or _is_system_table(to_t):
            continue
        rel_name = f"{from_t}.{from_c} -> {to_t}.{to_c}"
        from_card = str(rel.get("fromCardinality", "many")).lower()
        to_card = str(rel.get("toCardinality", "one")).lower()
        card_str = (
            "M:1"
            if from_card == "many" and to_card == "one"
            else f"{rel.get('fromCardinality', 'many')}:{rel.get('toCardinality', 'one')}"
        )
        items.append(
            _audit_relationship(
                rel_name,
                str(rel.get("crossFilteringBehavior", "oneDirection")),
                card_str,
                source_name=source_name,
            )
        )

    return _build_report(source_name, "pbit", items)


def _audit_pbip(path: Path) -> AuditReport:
    if path.is_file() and path.suffix.lower() == ".pbip":
        project_root = path.parent
        project_name = path.stem
    else:
        project_root = path
        pbip_files = sorted(
            p for p in project_root.iterdir() if p.is_file() and p.suffix.lower() == ".pbip"
        )
        project_name = pbip_files[0].stem if pbip_files else project_root.name

    sem_dirs = sorted(project_root.glob("*.SemanticModel"))
    if not sem_dirs:
        return _build_report(
            str(path),
            "pbip",
            [
                AuditItem(
                    category="measure",
                    name=str(path),
                    supported=False,
                    diagnostic=make_diagnostic(
                        "PBIP_MISSING_SEMANTIC_MODEL",
                        f"No *.SemanticModel directory found under {project_root}",
                        source=str(path),
                        line=1,
                        column=1,
                    ),
                )
            ],
        )
    preferred_dir = project_root / f"{project_name}.SemanticModel"
    model_dir = preferred_dir if preferred_dir in sem_dirs else sem_dirs[0]
    def_dir = model_dir / "definition"
    if not def_dir.exists():
        return _build_report(
            str(path),
            "pbip",
            [
                AuditItem(
                    category="measure",
                    name=str(def_dir),
                    supported=False,
                    diagnostic=make_diagnostic(
                        "PBIP_MISSING_DEFINITION",
                        f"Missing definition directory: {def_dir}",
                        source=str(def_dir),
                        line=1,
                        column=1,
                    ),
                )
            ],
        )
    items: list[AuditItem] = []

    tables_dir = def_dir / "tables"
    if tables_dir.exists():
        for tmdl_file in sorted(tables_dir.glob("*.tmdl")):
            text = tmdl_file.read_text(encoding="utf-8-sig")
            try:
                sem = parse_tmdl(text, source_name=str(tmdl_file))
                for tbl in sem.tables:
                    for dim in tbl.dimensions:
                        items.append(
                            AuditItem(
                                category="dimension",
                                name=f"{tbl.name}.{dim.name}",
                                supported=True,
                            )
                        )
                    for m in tbl.measures:
                        items.append(
                            AuditItem(
                                category="measure",
                                name=f"{tbl.name}.{m.name}",
                                supported=True,
                            )
                        )
                for rel in sem.relationships:
                    items.append(
                        AuditItem(
                            category="relationship",
                            name=f"{rel.from_table}.{rel.from_column} -> {rel.to_table}.{rel.to_column}",
                            supported=True,
                        )
                    )
            except RosettabularError as exc:
                items.append(
                    AuditItem(
                        category="measure",
                        name=tmdl_file.stem,
                        supported=False,
                        diagnostic=exc.diagnostic,
                    )
                )
            try:
                etl = parse_tmdl_partitions(text, source_name=str(tmdl_file))
                for pipe in etl.pipelines:
                    items.append(AuditItem(category="etl", name=pipe.name, supported=True))
            except RosettabularError as exc:
                items.append(
                    AuditItem(
                        category="etl",
                        name=tmdl_file.stem,
                        supported=False,
                        diagnostic=exc.diagnostic,
                    )
                )

    exprs_file = def_dir / "expressions.tmdl"
    if exprs_file.exists():
        try:
            expr_pipes = _parse_expressions_tmdl(
                exprs_file.read_text(encoding="utf-8-sig"),
                source_name=str(exprs_file),
            )
            for pipe in expr_pipes:
                items.append(AuditItem(category="etl", name=pipe.name, supported=True))
        except RosettabularError as exc:
            items.append(
                AuditItem(
                    category="etl",
                    name=exprs_file.name,
                    supported=False,
                    diagnostic=exc.diagnostic,
                )
            )

    rels_file = def_dir / "relationships.tmdl"
    if rels_file.exists():
        try:
            rel_sem = parse_tmdl(
                rels_file.read_text(encoding="utf-8-sig"), source_name=str(rels_file)
            )
            for rel in rel_sem.relationships:
                items.append(
                    AuditItem(
                        category="relationship",
                        name=f"{rel.from_table}.{rel.from_column} -> {rel.to_table}.{rel.to_column}",
                        supported=True,
                    )
                )
        except RosettabularError as exc:
            items.append(
                AuditItem(
                    category="relationship",
                    name=rels_file.name,
                    supported=False,
                    diagnostic=exc.diagnostic,
                )
            )

    return _build_report(str(path), "pbip", items)


def _audit_excel_formulas(path: Path) -> list[AuditItem]:
    items: list[AuditItem] = []
    try:
        wb = openpyxl.load_workbook(path, data_only=False)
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
            for tbl in ws.tables.values():
                bounds = range_boundaries(tbl.ref)
                min_col = bounds[0] or 1
                min_row = bounds[1] or 1
                max_col = bounds[2] or min_col
                max_row = bounds[3] or min_row
                header_rows = tbl.headerRowCount if tbl.headerRowCount is not None else 1
                totals_rows = tbl.totalsRowCount if tbl.totalsRowCount is not None else 0
                table_name = tbl.displayName or tbl.name
                if min_row != 1 or header_rows != 1:
                    has_any_formula = any(
                        ws.cell(row=r, column=c).data_type == "f"
                        for r in range(min_row, max_row + 1)
                        for c in range(min_col, max_col + 1)
                    )
                    if has_any_formula:
                        items.append(
                            AuditItem(
                                category="etl",
                                name=table_name,
                                supported=False,
                                diagnostic=make_diagnostic(
                                    "EXCEL_FORMULA_TABLE_LAYOUT_SKIPPED",
                                    f"Table '{table_name}' on sheet '{ws.title}' does not start at "
                                    "row 1 with a single header row; its formulas are not imported",
                                    source=f"{ws.title}!A1",
                                    line=1,
                                    column=1,
                                ),
                            )
                        )
                    continue

                headers = [
                    str(ws.cell(row=1, column=c).value).strip()
                    if ws.cell(row=1, column=c).value is not None
                    else ""
                    for c in range(min_col, max_col + 1)
                ]
                first_data_row = min_row + header_rows
                last_data_row = max_row - totals_rows
                for c in range(min_col, max_col + 1):
                    data_rows = list(range(first_data_row, last_data_row + 1))
                    cells = [ws.cell(row=r, column=c) for r in data_rows]
                    formula_rows = [
                        r for r, cell in zip(data_rows, cells, strict=True) if cell.data_type == "f"
                    ]
                    if not formula_rows:
                        continue
                    col_name = headers[c - min_col]
                    qualified = f"{table_name}.{col_name}"
                    cell_ref = f"{ws.title}!{get_column_letter(c)}{first_data_row}"
                    raw_texts = [ws.cell(row=r, column=c).value for r in formula_rows]
                    str_texts = {t for t in raw_texts if isinstance(t, str)}
                    if (
                        len(formula_rows) != len(cells)
                        or len(str_texts) != 1
                        or sum(1 for t in raw_texts if isinstance(t, str)) != len(raw_texts)
                    ):
                        items.append(
                            AuditItem(
                                category="etl",
                                name=qualified,
                                supported=False,
                                diagnostic=make_diagnostic(
                                    "EXCEL_FORMULA_MIXED_COLUMN",
                                    f"Column '{col_name}' of table '{table_name}' mixes formula and "
                                    "static cells (or differing formulas)",
                                    source=cell_ref,
                                    line=1,
                                    column=1,
                                ),
                            )
                        )
                        continue
                    formula = next(iter(str_texts))
                    try:
                        parse_excel_row_formula(
                            formula,
                            table_name=table_name,
                            known_columns=set(headers),
                            source_name=cell_ref,
                        )
                        items.append(AuditItem(category="etl", name=qualified, supported=True))
                    except RosettabularError as exc:
                        items.append(
                            AuditItem(
                                category="etl",
                                name=qualified,
                                supported=False,
                                diagnostic=exc.diagnostic,
                            )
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
                        if value_cell.data_type != "f":
                            continue
                        cell_ref = f"Summary!C{r}"
                        if table_val is None or measure_val is None:
                            items.append(
                                AuditItem(
                                    category="measure",
                                    name=cell_ref,
                                    supported=False,
                                    diagnostic=make_diagnostic(
                                        "EXCEL_FORMULA_SUMMARY_ROW_SKIPPED",
                                        "Summary row is missing a table or measure name",
                                        source=cell_ref,
                                        line=1,
                                        column=1,
                                    ),
                                )
                            )
                            continue
                        tname = str(table_val).strip()
                        mname = str(measure_val).strip()
                        qualified = f"{tname}.{mname}"
                        summary_formula = value_cell.value
                        if not isinstance(summary_formula, str):
                            items.append(
                                AuditItem(
                                    category="measure",
                                    name=qualified,
                                    supported=False,
                                    diagnostic=make_diagnostic(
                                        "EXCEL_FORMULA_SUMMARY_ROW_SKIPPED",
                                        "Summary value cell does not contain a plain formula",
                                        source=cell_ref,
                                        line=1,
                                        column=1,
                                    ),
                                )
                            )
                            continue
                        try:
                            parse_excel_aggregate_formula(
                                summary_formula,
                                table_name=tname,
                                source_name=cell_ref,
                            )
                            items.append(
                                AuditItem(category="measure", name=qualified, supported=True)
                            )
                        except RosettabularError as exc:
                            items.append(
                                AuditItem(
                                    category="measure",
                                    name=qualified,
                                    supported=False,
                                    diagnostic=exc.diagnostic,
                                )
                            )
    finally:
        wb.close()
    return items


def _audit_excel(path: Path) -> AuditReport:
    items: list[AuditItem] = []
    source_name = str(path)
    try:
        with zipfile.ZipFile(path, mode="r") as zf:
            has_pp = "xl/model/item.data" in zf.namelist()
    except (zipfile.BadZipFile, OSError, KeyError, zlib.error) as exc:
        raise ParseError(
            make_diagnostic(
                "EXCEL_READ_ERROR",
                f"Failed to read Excel workbook '{path}': {exc}",
                source=source_name,
                line=1,
                column=1,
            )
        ) from exc

    pp_has_etl = False
    if has_pp:
        pp_report = _audit_pbix(path)
        items.extend(pp_report.items)
        pp_has_etl = any(item.category == "etl" for item in pp_report.items)

    if not pp_has_etl:
        try:
            m_code = extract_m_from_xlsx(path)
            if m_code is not None and m_code.strip():
                items.append(_audit_m_item("DataMashup", m_code, source_name=source_name))
        except RosettabularError as exc:
            items.append(
                AuditItem(
                    category="etl",
                    name="DataMashup",
                    supported=False,
                    diagnostic=exc.diagnostic,
                )
            )

    items.extend(_audit_excel_formulas(path))
    return _build_report(source_name, "excel", items)


def _audit_python(path: Path) -> AuditReport:
    if not path.is_dir():
        raise ParseError(
            make_diagnostic(
                "PYTHON_PROJECT_NOT_FOUND",
                f"Python project directory not found: {path}",
                source=str(path),
                line=1,
                column=1,
            )
        )
    items: list[AuditItem] = []
    pipeline_path = path / "etl" / "pipeline.py"
    if pipeline_path.exists():
        pipeline_text = pipeline_path.read_text(encoding="utf-8")
        if _has_executable_python(pipeline_text):
            try:
                etl = parse_polars(
                    pipeline_text,
                    source_name=str(pipeline_path),
                )
                for pipe in etl.pipelines:
                    items.append(AuditItem(category="etl", name=pipe.name, supported=True))
            except RosettabularError as exc:
                items.append(
                    AuditItem(
                        category="etl",
                        name="pipeline.py",
                        supported=False,
                        diagnostic=exc.diagnostic,
                    )
                )

    malloy_path = path / "semantic" / "model.malloy"
    if malloy_path.exists():
        try:
            sem = parse_malloy(
                malloy_path.read_text(encoding="utf-8"),
                source_name=str(malloy_path),
            )
            for tbl in sem.tables:
                for dim in tbl.dimensions:
                    items.append(
                        AuditItem(
                            category="dimension",
                            name=f"{tbl.name}.{dim.name}",
                            supported=True,
                        )
                    )
                for m in tbl.measures:
                    items.append(
                        AuditItem(
                            category="measure",
                            name=f"{tbl.name}.{m.name}",
                            supported=True,
                        )
                    )
            for rel in sem.relationships:
                items.append(
                    AuditItem(
                        category="relationship",
                        name=f"{rel.from_table}.{rel.from_column} -> {rel.to_table}.{rel.to_column}",
                        supported=True,
                    )
                )
        except RosettabularError as exc:
            items.append(
                AuditItem(
                    category="measure",
                    name="model.malloy",
                    supported=False,
                    diagnostic=exc.diagnostic,
                )
            )

    return _build_report(str(path), "python", items)


def audit_project(
    input_path: Path | str,
    *,
    source_format: ProjectFormatName | None = None,
) -> AuditReport:
    """Audit safe-subset coverage for an Excel, Power BI, or Python project."""
    path = Path(input_path)
    if not path.exists():
        raise ParseError(
            make_diagnostic(
                "AUDIT_PATH_NOT_FOUND",
                f"Project path not found: {path}",
                source=str(path),
                line=1,
                column=1,
            )
        )
    resolved = source_format if source_format is not None else detect_project_format(path)
    if resolved == "pbix":
        return _audit_pbix(path)
    if resolved == "pbit":
        return _audit_pbit(path)
    if resolved == "pbip":
        return _audit_pbip(path)
    if resolved == "excel":
        return _audit_excel(path)
    return _audit_python(path)


def format_audit_report(report: AuditReport) -> str:
    """Format an AuditReport as human-readable text."""
    pct = report.summary.coverage_ratio * 100.0
    lines = [
        f"Audit Report: {report.source} ({report.format})",
        f"Overall: {report.summary.supported}/{report.summary.total} supported ({pct:.1f}%)",
    ]
    if report.by_category:
        lines.append("")
        lines.append("By Category:")
        for cat, summary in report.by_category.items():
            lines.append(
                f"  - {cat}: {summary.supported}/{summary.total} ({summary.coverage_ratio * 100.0:.1f}%)"
            )
    if report.error_code_counts:
        lines.append("")
        lines.append("Error Codes:")
        for code, count in report.error_code_counts.items():
            lines.append(f"  - {code}: {count}")
    unsupported_items = [item for item in report.items if not item.supported]
    if unsupported_items:
        lines.append("")
        lines.append("Unsupported Items:")
        for item in unsupported_items:
            diag = item.diagnostic
            reason = f"[{diag.code}] {diag.message}" if diag is not None else "unknown error"
            lines.append(f"  - ({item.category}) {item.name}: {reason}")
    return "\n".join(lines) + "\n"
