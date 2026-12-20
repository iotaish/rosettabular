"""Migration coverage and safe-subset audit diagnostics across all project formats."""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from rosettabular.ir import Diagnostic, RosettabularError, make_diagnostic
from rosettabular.parsers import parse_dax, parse_m, parse_malloy, parse_polars, parse_tmdl
from rosettabular.parsers.tmdl_parser import parse_tmdl_partitions
from rosettabular.projects.datamashup import decode_datamashup_bytes, extract_m_from_xlsx
from rosettabular.projects.pbit_project import _decode_pbit_text, _join_expr
from rosettabular.projects.pbix_project import _frame_to_records, _is_system_table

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

    measures_by_table: dict[str, set[str]] = {}
    for rec in measure_records:
        tname = str(rec.get("TableName") or "")
        mname = str(rec.get("Name") or "")
        if tname and mname and not _is_system_table(tname):
            measures_by_table.setdefault(tname, set()).add(mname)

    for rec in pq_records:
        tname = str(rec.get("TableName") or "")
        expr = str(rec.get("Expression") or "")
        if not tname or _is_system_table(tname) or not expr.strip():
            continue
        items.append(_audit_m_item(tname, expr, source_name=source_name))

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
        if rec.get("IsActive", True) is False:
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

    model: Any = PBIXRay(str(path))
    try:
        return audit_pbixray_model(model, source_name=str(path), fmt="pbix")
    finally:
        close_fn = getattr(model, "close", None)
        if callable(close_fn):
            close_fn()


def _audit_pbit(path: Path) -> AuditReport:
    items: list[AuditItem] = []
    source_name = str(path)
    with zipfile.ZipFile(path, mode="r") as zf:
        names = set(zf.namelist())
        schema_text = _decode_pbit_text(zf.read("DataModelSchema"))
        mashup_raw = zf.read("DataMashup") if "DataMashup" in names else None
    schema = json.loads(schema_text)
    model = schema.get("model", {})

    has_partition_m = False
    for tbl in model.get("tables", []):
        tname = str(tbl.get("name", ""))
        base_cols = frozenset(
            str(c.get("name", "")) for c in tbl.get("columns", []) if c.get("type") != "calculated"
        )
        measure_names = frozenset(str(m.get("name", "")) for m in tbl.get("measures", []))
        for col in tbl.get("columns", []):
            if col.get("type") == "calculated":
                items.append(
                    _audit_dax_item(
                        "dimension",
                        tname,
                        str(col.get("name", "")),
                        _join_expr(col.get("expression")),
                        known_columns=base_cols,
                        known_measures=measure_names,
                        source_name=source_name,
                    )
                )
        for measure in tbl.get("measures", []):
            items.append(
                _audit_dax_item(
                    "measure",
                    tname,
                    str(measure.get("name", "")),
                    _join_expr(measure.get("expression")),
                    known_columns=base_cols,
                    known_measures=measure_names,
                    source_name=source_name,
                )
            )
        for part in tbl.get("partitions", []):
            src = part.get("source", {})
            if src.get("type") == "m":
                m_text = _join_expr(src.get("expression"))
                if m_text.strip():
                    has_partition_m = True
                    items.append(_audit_m_item(tname, m_text, source_name=source_name))

    if not has_partition_m and mashup_raw is not None:
        try:
            m_text = decode_datamashup_bytes(mashup_raw, source_name=f"{source_name}:DataMashup")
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

    for rel in model.get("relationships", []):
        rel_name = (
            f"{rel.get('fromTable')}.{rel.get('fromColumn')} -> "
            f"{rel.get('toTable')}.{rel.get('toColumn')}"
        )
        items.append(
            _audit_relationship(
                rel_name,
                str(rel.get("crossFilteringBehavior", "oneDirection")),
                "M:1",
                source_name=source_name,
            )
        )

    return _build_report(source_name, "pbit", items)


def _audit_pbip(path: Path) -> AuditReport:
    project_root = path.parent if path.is_file() else path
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
    def_dir = sem_dirs[0] / "definition"
    items: list[AuditItem] = []

    tables_dir = def_dir / "tables"
    if tables_dir.exists():
        for tmdl_file in sorted(tables_dir.glob("*.tmdl")):
            text = tmdl_file.read_text(encoding="utf-8")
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

    rels_file = def_dir / "relationships.tmdl"
    if rels_file.exists():
        try:
            rel_sem = parse_tmdl(rels_file.read_text(encoding="utf-8"), source_name=str(rels_file))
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


def _audit_excel(path: Path) -> AuditReport:
    items: list[AuditItem] = []
    source_name = str(path)
    m_code = extract_m_from_xlsx(path)
    if m_code is not None and m_code.strip():
        items.append(_audit_m_item("DataMashup", m_code, source_name=source_name))

    with zipfile.ZipFile(path, mode="r") as zf:
        has_pp = "xl/model/item.data" in zf.namelist()
    if has_pp:
        pp_report = _audit_pbix(path)
        items.extend(pp_report.items)
    return _build_report(source_name, "excel", items)


def _audit_python(path: Path) -> AuditReport:
    items: list[AuditItem] = []
    pipeline_path = path / "etl" / "pipeline.py"
    if pipeline_path.exists():
        try:
            etl = parse_polars(
                pipeline_path.read_text(encoding="utf-8"),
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
