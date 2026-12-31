"""Power BI (.pbix) read-only importer powered by pbixray."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl

from rosettabular.ir import (
    ColumnIR,
    DataType,
    DimensionIR,
    EtlIR,
    EtlPipeline,
    MeasureIR,
    ParseError,
    ProjectIR,
    RelationshipIR,
    SemanticIR,
    TableIR,
    UnsupportedSemanticsError,
    make_diagnostic,
)
from rosettabular.parsers import parse_dax, parse_m
from rosettabular.projects.bundle import ProjectBundle, ir_dtype_to_polars

_SYSTEM_TABLE_PREFIXES = ("LocalDateTable_", "DateTableTemplate_")
_IS_PARAMETER_QUERY_RE = re.compile(r"\bIsParameterQuery\s*=", re.IGNORECASE)
_LET_KEYWORD_RE = re.compile(r"\blet\b")


def _is_m_query_expression(expr: str) -> bool:
    """Return True when a model Expression entry represents a query (not a scalar parameter)."""
    if not expr.strip():
        return False
    if _IS_PARAMETER_QUERY_RE.search(expr) is not None:
        return False
    return _LET_KEYWORD_RE.search(expr) is not None


def _pandas_dtype_str_to_ir(dtype_str: str) -> DataType:
    lowered = dtype_str.lower()
    if "bool" in lowered:
        return "bool"
    if "int" in lowered:
        return "int64"
    if "decimal" in lowered:
        return "decimal"
    if "float" in lowered:
        return "float64"
    if "datetime" in lowered or "timestamp" in lowered:
        return "datetime"
    if "date" in lowered:
        return "date"
    return "string"


def _is_system_table(name: str) -> bool:
    return name.startswith(_SYSTEM_TABLE_PREFIXES)


def _normalize_scalar(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if type(value).__name__ in {"NAType", "NaTType"}:
        return None
    to_pydatetime = getattr(value, "to_pydatetime", None)
    if callable(to_pydatetime):
        if getattr(value, "nanosecond", 0):
            round_fn = getattr(value, "round", None)
            if callable(round_fn):
                rounded = round_fn("us")
                rounded_to_py = getattr(rounded, "to_pydatetime", None)
                if callable(rounded_to_py):
                    return rounded_to_py()
        return to_pydatetime()
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        return item_fn()
    return value


def _frame_to_records(frame: object) -> list[dict[str, object]]:
    if frame is None:
        return []
    to_dict = getattr(frame, "to_dict", None)
    if to_dict is None:
        return []
    records = to_dict(orient="records")
    if isinstance(records, list):
        return [{str(k): _normalize_scalar(v) for k, v in rec.items()} for rec in records]
    return []


def _pandas_df_to_polars(
    frame: object,
    *,
    column_types: Mapping[str, DataType] | None = None,
) -> pl.DataFrame:
    columns_attr = getattr(frame, "columns", None)
    if columns_attr is None:
        raise ParseError(
            make_diagnostic(
                "PBIX_INVALID_TABLE",
                "Expected a DataFrame-like object from pbixray get_table()",
                line=1,
                column=1,
            )
        )
    col_names = list(columns_attr)
    if not col_names and column_types:
        return pl.DataFrame(
            [
                pl.Series(name=cname, values=[], dtype=ir_dtype_to_polars(dtype))
                for cname, dtype in column_types.items()
            ]
        )
    series_list: list[pl.Series] = []
    for col in col_names:
        col_name = str(col)
        series = frame[col]  # type: ignore[index]
        raw_values = [_normalize_scalar(v) for v in series.tolist()]
        target_ir_type = column_types.get(col_name) if column_types else None
        if target_ir_type is not None and (not raw_values or all(v is None for v in raw_values)):
            series_list.append(
                pl.Series(
                    name=col_name,
                    values=raw_values,
                    dtype=ir_dtype_to_polars(target_ir_type),
                )
            )
        else:
            series_list.append(pl.Series(name=col_name, values=raw_values))
    return pl.DataFrame(series_list)


def extract_from_pbixray_model(
    model: object,
    *,
    project_name: str,
    source_name: str,
) -> ProjectBundle:
    """Extract ProjectBundle from a PBIXRay instance (or duck-typed equivalent)."""
    raw_tables = [str(t) for t in list(getattr(model, "tables", []) or [])]
    user_tables = [t for t in raw_tables if not _is_system_table(t)]

    schema_records = _frame_to_records(getattr(model, "schema", None))
    calc_col_records = _frame_to_records(getattr(model, "dax_columns", None))
    measure_records = _frame_to_records(getattr(model, "dax_measures", None))
    rel_records = _frame_to_records(getattr(model, "relationships", None))
    pq_records = _frame_to_records(getattr(model, "power_query", None))

    calc_col_names_by_table: dict[str, set[str]] = {}
    raw_calcs_by_table: dict[str, list[tuple[str, str]]] = {}
    for rec in calc_col_records:
        tname = str(rec.get("TableName") or "")
        if _is_system_table(tname):
            continue
        cname = str(rec.get("ColumnName") or rec.get("Name") or "")
        expr = str(rec.get("Expression") or "")
        if not cname or not expr:
            continue
        calc_col_names_by_table.setdefault(tname, set()).add(cname)
        raw_calcs_by_table.setdefault(tname, []).append((cname, expr))

    base_cols_by_table: dict[str, list[ColumnIR]] = {}
    for rec in schema_records:
        tname = str(rec.get("TableName") or "")
        if _is_system_table(tname):
            continue
        cname = str(rec.get("ColumnName") or "")
        if not cname or cname in calc_col_names_by_table.get(tname, set()):
            continue
        pd_type = str(rec.get("PandasDataType") or rec.get("DataType") or "object")
        base_cols_by_table.setdefault(tname, []).append(
            ColumnIR(name=cname, data_type=_pandas_dtype_str_to_ir(pd_type))
        )

    raw_measures_by_table: dict[str, list[tuple[str, str]]] = {}
    for rec in measure_records:
        tname = str(rec.get("TableName") or "")
        if _is_system_table(tname):
            continue
        mname = str(rec.get("Name") or "")
        expr = str(rec.get("Expression") or "")
        if not mname or not expr:
            continue
        raw_measures_by_table.setdefault(tname, []).append((mname, expr))

    relationships: list[RelationshipIR] = []
    pk_by_table: dict[str, str] = {}
    for rec in rel_records:
        is_active = rec.get("IsActive", True)
        if is_active is not None and not bool(is_active):
            continue
        from_table = str(rec.get("FromTableName") or "")
        from_column = str(rec.get("FromColumnName") or "")
        to_table = str(rec.get("ToTableName") or "")
        to_column = str(rec.get("ToColumnName") or "")
        if _is_system_table(from_table) or _is_system_table(to_table):
            continue
        cross_filter = str(rec.get("CrossFilteringBehavior") or "OneDirection").lower()
        if cross_filter not in {"onedirection", "singledirection", "single"}:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "PBIX_UNSUPPORTED_CROSS_FILTER",
                    f"Unsupported CrossFilteringBehavior '{rec.get('CrossFilteringBehavior')}'",
                    source=source_name,
                    line=1,
                    column=1,
                )
            )
        cardinality = str(rec.get("Cardinality") or "M:1").lower()
        if cardinality not in {"m:1", "manytoone", "many_to_one", "many-to-one"}:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "PBIX_UNSUPPORTED_CARDINALITY",
                    f"Only many-to-one relationships are supported (got '{rec.get('Cardinality')}')",
                    source=source_name,
                    line=1,
                    column=1,
                )
            )
        relationships.append(
            RelationshipIR(
                from_table=from_table,
                from_column=from_column,
                to_table=to_table,
                to_column=to_column,
                cardinality="many_to_one",
            )
        )
        pk_by_table.setdefault(to_table, to_column)

    tables: list[TableIR] = []
    for tname in user_tables:
        base_cols = tuple(base_cols_by_table.get(tname, []))
        known_cols = frozenset(c.name for c in base_cols) | calc_col_names_by_table.get(
            tname, set()
        )
        raw_measures = raw_measures_by_table.get(tname, [])
        known_measures = frozenset(name for name, _ in raw_measures)
        dims = tuple(
            DimensionIR(
                name=cname,
                expr=parse_dax(
                    expr,
                    table_name=tname,
                    known_columns=known_cols,
                    known_measures=known_measures,
                    source_name=f"{source_name}:{tname}.{cname}",
                ),
            )
            for cname, expr in raw_calcs_by_table.get(tname, [])
        )
        measures = tuple(
            MeasureIR(
                name=mname,
                expr=parse_dax(
                    expr,
                    table_name=tname,
                    known_columns=known_cols,
                    known_measures=known_measures,
                    source_name=f"{source_name}:{tname}.{mname}",
                ),
            )
            for mname, expr in raw_measures
        )
        tables.append(
            TableIR(
                name=tname,
                source_path=f"data/{tname}.parquet",
                columns=base_cols,
                primary_key=pk_by_table.get(tname),
                dimensions=dims,
                measures=measures,
            )
        )

    pipelines: list[EtlPipeline] = []
    seen_pipeline_names: set[str] = set()
    for rec in pq_records:
        tname = str(rec.get("TableName") or "")
        expr = str(rec.get("Expression") or "")
        if not tname or _is_system_table(tname) or not expr.strip():
            continue
        parsed_etl = parse_m(
            expr,
            pipeline_name=tname,
            source_name=f"{source_name}:power_query.{tname}",
        )
        pipelines.extend(parsed_etl.pipelines)
        seen_pipeline_names.add(tname)
        seen_pipeline_names.update(p.name for p in parsed_etl.pipelines)

    m_param_records = _frame_to_records(getattr(model, "m_parameters", None))
    for rec in m_param_records:
        pname = str(rec.get("ParameterName") or rec.get("Name") or "")
        expr = str(rec.get("Expression") or "")
        if (
            not pname
            or _is_system_table(pname)
            or pname in seen_pipeline_names
            or not _is_m_query_expression(expr)
        ):
            continue
        parsed_etl = parse_m(
            expr,
            pipeline_name=pname,
            source_name=f"{source_name}:expression.{pname}",
        )
        pipelines.extend(parsed_etl.pipelines)
        seen_pipeline_names.add(pname)
        seen_pipeline_names.update(p.name for p in parsed_etl.pipelines)

    data_tables: dict[str, pl.DataFrame] = {}
    get_table = getattr(model, "get_table", None)
    if callable(get_table):
        for tname in user_tables:
            raw_df = get_table(tname)
            col_types: dict[str, DataType] = {
                c.name: c.data_type for c in base_cols_by_table.get(tname, [])
            }
            df = _pandas_df_to_polars(raw_df, column_types=col_types)
            calc_cols = calc_col_names_by_table.get(tname, set())
            drop_cols = [c for c in df.columns if c in calc_cols]
            if drop_cols:
                df = df.drop(drop_cols)
            data_tables[tname] = df

    return ProjectBundle(
        ir=ProjectIR(
            name=project_name,
            etl=EtlIR(pipelines=tuple(pipelines)),
            semantic=SemanticIR(tables=tuple(tables), relationships=tuple(relationships)),
        ),
        data_tables=data_tables,
    )


def read_pbix(pbix_path: Path | str) -> ProjectBundle:
    """Read a Power BI ``.pbix`` (or PowerPivot ``.xlsx``) file using pbixray."""
    path = Path(pbix_path)
    if not path.exists():
        raise ParseError(
            make_diagnostic(
                "PBIX_FILE_NOT_FOUND",
                f"PBIX file not found: {path}",
                source=str(path),
                line=1,
                column=1,
            )
        )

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
        return extract_from_pbixray_model(
            model,
            project_name=path.stem,
            source_name=str(path),
        )
    finally:
        close_fn = getattr(model, "close", None)
        if callable(close_fn):
            close_fn()
