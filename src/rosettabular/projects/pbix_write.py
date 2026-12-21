"""Write a ProjectBundle as a .pbix file via the optional pbix-mcp dependency.

``pbix-mcp`` is a clean-room, pure-Python reimplementation of the PBIX binary
format (including the VertiPaq ``DataModel``). It is an optional dependency
(``rosettabular[pbix]`` extra) so the core package stays lightweight; when it
is not installed, :func:`write_pbix_project` raises a ``PBIX_WRITE_DEPS_MISSING``
diagnostic instead of failing silently.

Scope of this writer:

- Data tables are embedded as VertiPaq tables (all seven canonical data types;
  ``date`` maps to ``DateTime`` because the builder has no pure Date type).
- Same-table calculated columns (``DimensionIR``) are evaluated in dependency
  order, encoded as VertiPaq columns via ``PBIXBuilder.add_table(..., calc_columns=...)``,
  and re-stamped to ``Type = 2`` with their DAX expression in the metadata
  SQLite post-pass. Unsupported or failing calculated columns emit a
  ``PBIX_DIMENSIONS_NOT_EMBEDDED`` warning without dropping valid siblings.
- Measures are attached as DAX measures via :func:`emit_dax`.
- Many-to-one relationships are attached with single-direction cross-filtering
  (``auto_orient=False``).
- Explicit ETL M pipelines matching a semantic table are written to that
  table's ``Partition.QueryDefinition`` in the metadata post-pass via
  :func:`emit_m`. Auxiliary ETL pipelines without a matching table are stored
  in the model ``Expression`` table with a
  ``PBIX_AUXILIARY_M_EMBEDDED_AS_EXPRESSION`` warning.
"""

from __future__ import annotations

import datetime as dt
import io
import math
import os
import sqlite3
import tempfile
import warnings
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from rosettabular.emitters.dax_emitter import emit_dax
from rosettabular.emitters.m_emitter import emit_m
from rosettabular.ir import (
    AggExpr,
    ColumnExpr,
    DataType,
    Diagnostic,
    DimensionIR,
    DivideExpr,
    EtlIR,
    FilteredExpr,
    MeasureRefExpr,
    RosettabularError,
    SemanticBinaryExpr,
    SemanticExpr,
    SemanticFuncExpr,
    SemanticIfExpr,
    SemanticIsNullExpr,
    SemanticLiteralExpr,
    SemanticUnaryExpr,
    SwitchExpr,
    TableIR,
    make_diagnostic,
)
from rosettabular.projects.bundle import ProjectBundle, ensure_bundle_layers

_PBIX_TYPE_MAP: dict[DataType, str] = {
    "int64": "Int64",
    "float64": "Double",
    "decimal": "Decimal",
    "string": "String",
    "bool": "Boolean",
    "date": "DateTime",
    "datetime": "DateTime",
}

_AMO_TYPE_MAP: dict[DataType, int] = {
    "int64": 6,
    "float64": 8,
    "decimal": 10,
    "string": 2,
    "bool": 11,
    "date": 9,
    "datetime": 9,
}

_NUMERIC_RANK: dict[DataType, int] = {
    "int64": 1,
    "decimal": 2,
    "float64": 3,
}

_FILETIME_EPOCH = dt.datetime(1601, 1, 1)


@dataclass(frozen=True)
class _CalcColSpec:
    table: str
    column: str
    expression: str
    amo_type: int


def _load_builder_type() -> Any:
    """Import ``PBIXBuilder`` lazily so the core package works without the extra."""
    try:
        from pbix_mcp.builder import PBIXBuilder  # pyright: ignore[reportMissingTypeStubs]
    except ImportError as exc:
        raise RosettabularError(
            make_diagnostic(
                "PBIX_WRITE_DEPS_MISSING",
                "Writing .pbix requires the optional 'pbix' extra (pbix-mcp)",
                hint="Install with: uv add 'rosettabular[pbix]'",
            )
        ) from exc
    return PBIXBuilder


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def _cell_value(value: object) -> object:
    """Convert a Polars/Python cell value into a value pbix-mcp can encode."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            return value.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return value
    if isinstance(value, dt.date):
        # The builder has no pure Date type; DateTime covers it.
        return dt.datetime(value.year, value.month, value.day)
    return value


def _note(diagnostic: Diagnostic, diagnostics: list[Diagnostic] | None) -> None:
    """Collect a warning diagnostic, or surface it via ``warnings.warn``."""
    if diagnostics is not None:
        diagnostics.append(diagnostic)
    else:
        warnings.warn(f"[{diagnostic.code}] {diagnostic.message}", stacklevel=3)


def _collect_same_table_col_refs(
    expr: SemanticExpr, table_name: str
) -> tuple[set[str], str | None]:
    """Collect same-table column dependencies or return an unsupported reason."""
    refs: set[str] = set()

    def _walk(node: SemanticExpr) -> str | None:
        if isinstance(node, ColumnExpr):
            if node.table is not None and node.table != table_name:
                return (
                    f"cross-table column reference '{node.table}[{node.column}]' is not supported"
                )
            refs.add(node.column)
            return None
        if isinstance(node, SemanticLiteralExpr):
            return None
        if isinstance(node, AggExpr):
            return "aggregation inside a calculated column is not supported"
        if isinstance(node, FilteredExpr):
            return "filtered aggregation inside a calculated column is not supported"
        if isinstance(node, MeasureRefExpr):
            return f"measure reference '[{node.name}]' inside a calculated column is not supported"
        if isinstance(node, SemanticBinaryExpr):
            return _walk(node.left) or _walk(node.right)
        if isinstance(node, SemanticUnaryExpr):
            return _walk(node.operand)
        if isinstance(node, DivideExpr):
            err = _walk(node.numerator) or _walk(node.denominator)
            if err is not None:
                return err
            return _walk(node.alternate) if node.alternate is not None else None
        if isinstance(node, SemanticIfExpr):
            return _walk(node.condition) or _walk(node.then_expr) or _walk(node.else_expr)
        if isinstance(node, SwitchExpr):
            for case in node.cases:
                err = _walk(case.condition) or _walk(case.result)
                if err is not None:
                    return err
            return _walk(node.default)
        if isinstance(node, SemanticIsNullExpr):
            return _walk(node.expr)
        if isinstance(node, SemanticFuncExpr):
            for arg in node.args:
                err = _walk(arg)
                if err is not None:
                    return err
            return None
        return f"unsupported expression node '{type(node).__name__}'"

    reason = _walk(expr)
    return refs, reason


def _order_dimensions(tbl: TableIR) -> tuple[list[DimensionIR], list[tuple[DimensionIR, str]]]:
    """Validate and topologically sort same-table calculated columns."""
    base_cols = {c.name for c in tbl.columns}
    dim_by_name: dict[str, DimensionIR] = {}
    deps_by_name: dict[str, set[str]] = {}
    skipped: dict[str, str] = {}
    ordered_candidates: list[DimensionIR] = []

    for dim in tbl.dimensions:
        if dim.name in base_cols:
            skipped[dim.name] = "collides with an existing base column"
            continue
        if dim.name in dim_by_name:
            skipped[dim.name] = "duplicate calculated column name"
            continue
        dim_by_name[dim.name] = dim
        ordered_candidates.append(dim)

    all_dim_names = set(dim_by_name)
    for dim in ordered_candidates:
        refs, err = _collect_same_table_col_refs(dim.expr, tbl.name)
        if err is not None:
            skipped[dim.name] = err
            continue
        unknown = sorted(r for r in refs if r not in base_cols and r not in all_dim_names)
        if unknown:
            skipped[dim.name] = f"unknown column reference(s): {', '.join(unknown)}"
            continue
        if dim.name in refs:
            skipped[dim.name] = "self-referential circular dependency"
            continue
        deps_by_name[dim.name] = refs & all_dim_names

    # Propagate skips through dependents.
    changed = True
    while changed:
        changed = False
        for dim in ordered_candidates:
            if dim.name in skipped:
                continue
            bad_deps = sorted(d for d in deps_by_name.get(dim.name, set()) if d in skipped)
            if bad_deps:
                skipped[dim.name] = (
                    f"depends on skipped calculated column(s): {', '.join(bad_deps)}"
                )
                changed = True

    remaining = [dim for dim in ordered_candidates if dim.name not in skipped]
    resolved: list[DimensionIR] = []
    resolved_names: set[str] = set()
    while remaining:
        progressed = False
        next_remaining: list[DimensionIR] = []
        for dim in remaining:
            if deps_by_name.get(dim.name, set()) <= resolved_names:
                resolved.append(dim)
                resolved_names.add(dim.name)
                progressed = True
            else:
                next_remaining.append(dim)
        if not progressed:
            for dim in next_remaining:
                skipped[dim.name] = "circular dependency among calculated columns"
            break
        remaining = next_remaining

    skipped_list = [(dim, skipped[dim.name]) for dim in tbl.dimensions if dim.name in skipped]
    return resolved, skipped_list


def _merge_types(types: list[DataType | None]) -> DataType | None:
    present: list[DataType] = [t for t in types if t is not None]
    if not present:
        return None
    unique: set[DataType] = set(present)
    if len(unique) == 1:
        return present[0]
    if unique <= _NUMERIC_RANK.keys():
        return max(unique, key=lambda t: _NUMERIC_RANK[t])
    if unique <= {"date", "datetime"}:
        return "datetime"
    return "string"


def _infer_semantic_expr_type(
    expr: SemanticExpr,
    col_types: Mapping[str, DataType],
) -> DataType | None:
    """Statically infer the canonical DataType of a row-level semantic expression."""
    if isinstance(expr, SemanticLiteralExpr):
        value = expr.value
        if value is None:
            return None
        if isinstance(value, bool):
            return "bool"
        if isinstance(value, int):
            return "int64"
        if isinstance(value, float):
            return "float64"
        return "string"
    if isinstance(expr, ColumnExpr):
        return col_types.get(expr.column)
    if isinstance(expr, SemanticIsNullExpr):
        return "bool"
    if isinstance(expr, SemanticUnaryExpr):
        if expr.op == "not":
            return "bool"
        op_type = _infer_semantic_expr_type(expr.operand, col_types)
        return op_type if op_type in _NUMERIC_RANK else "float64"
    if isinstance(expr, SemanticBinaryExpr):
        if expr.op in {"eq", "ne", "lt", "le", "gt", "ge", "and", "or"}:
            return "bool"
        if expr.op == "div":
            return "float64"
        left_type = _infer_semantic_expr_type(expr.left, col_types)
        right_type = _infer_semantic_expr_type(expr.right, col_types)
        return _merge_types([left_type, right_type])
    if isinstance(expr, DivideExpr):
        return "float64"
    if isinstance(expr, SemanticIfExpr):
        then_type = _infer_semantic_expr_type(expr.then_expr, col_types)
        else_type = _infer_semantic_expr_type(expr.else_expr, col_types)
        return _merge_types([then_type, else_type])
    if isinstance(expr, SwitchExpr):
        branch_types: list[DataType | None] = [
            _infer_semantic_expr_type(c.result, col_types) for c in expr.cases
        ]
        branch_types.append(_infer_semantic_expr_type(expr.default, col_types))
        return _merge_types(branch_types)
    if isinstance(expr, SemanticFuncExpr):
        if expr.func in {"upper", "lower", "trim", "concat"}:
            return "string"
        if expr.func in {"year", "month", "day"}:
            return "int64"
    return None


def _infer_type_from_values(values: list[object]) -> DataType:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "string"
    detected: list[DataType | None] = []
    for v in non_null:
        if isinstance(v, bool):
            detected.append("bool")
        elif isinstance(v, int):
            detected.append("int64")
        elif isinstance(v, Decimal):
            detected.append("decimal")
        elif isinstance(v, float):
            detected.append("float64")
        elif isinstance(v, dt.datetime):
            detected.append("datetime")
        elif isinstance(v, dt.date):
            detected.append("date")
        else:
            detected.append("string")
    return _merge_types(detected) or "string"


def _promote_numeric_pair(left: object, right: object) -> tuple[Any, Any]:
    if not (_is_number(left) and _is_number(right)):
        raise TypeError(
            f"Expected numeric operands, got {type(left).__name__} and {type(right).__name__}"
        )
    if isinstance(left, Decimal) and isinstance(right, float):
        return float(left), right
    if isinstance(left, float) and isinstance(right, Decimal):
        return left, float(right)
    if isinstance(left, Decimal) and isinstance(right, int):
        return left, Decimal(right)
    if isinstance(left, int) and isinstance(right, Decimal):
        return Decimal(left), right
    return left, right


def _normalize_temporal_pair(left: object, right: object) -> tuple[Any, Any]:
    if isinstance(left, dt.datetime) and type(right) is dt.date:
        return left, dt.datetime(right.year, right.month, right.day)
    if type(left) is dt.date and isinstance(right, dt.datetime):
        return dt.datetime(left.year, left.month, left.day), right
    return left, right


def _check_finite_result(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite float result: {value!r}")
    return value


def _eval_row_expr(expr: SemanticExpr, row: Mapping[str, object]) -> object:
    """Evaluate a safe-subset row-level SemanticExpr against a single Python row."""
    if isinstance(expr, SemanticLiteralExpr):
        return expr.value
    if isinstance(expr, ColumnExpr):
        return row[expr.column]
    if isinstance(expr, SemanticIsNullExpr):
        is_null = _eval_row_expr(expr.expr, row) is None
        return (not is_null) if expr.negated else is_null
    if isinstance(expr, SemanticUnaryExpr):
        val = _eval_row_expr(expr.operand, row)
        if expr.op == "not":
            return not bool(val)
        if val is None:
            return None
        if not _is_number(val):
            raise TypeError(f"Cannot negate value of type {type(val).__name__}")
        numeric: Any = val
        return _check_finite_result(-numeric)
    if isinstance(expr, SemanticBinaryExpr):
        left = _eval_row_expr(expr.left, row)
        right = _eval_row_expr(expr.right, row)
        op = expr.op
        if op == "and":
            return bool(left) and bool(right)
        if op == "or":
            return bool(left) or bool(right)
        if op == "eq":
            if left is None or right is None:
                return left is None and right is None
            if isinstance(left, bool) != isinstance(right, bool):
                return False
            if _is_number(left) and _is_number(right):
                left, right = _promote_numeric_pair(left, right)
            else:
                left, right = _normalize_temporal_pair(left, right)
            return bool(left == right)
        if op == "ne":
            if left is None or right is None:
                return not (left is None and right is None)
            if isinstance(left, bool) != isinstance(right, bool):
                return True
            if _is_number(left) and _is_number(right):
                left, right = _promote_numeric_pair(left, right)
            else:
                left, right = _normalize_temporal_pair(left, right)
            return bool(left != right)
        if op in {"lt", "le", "gt", "ge"}:
            if left is None or right is None:
                return False
            if _is_number(left) and _is_number(right):
                lhs, rhs = _promote_numeric_pair(left, right)
            else:
                lhs, rhs = _normalize_temporal_pair(left, right)
            if op == "lt":
                return bool(lhs < rhs)
            if op == "le":
                return bool(lhs <= rhs)
            if op == "gt":
                return bool(lhs > rhs)
            return bool(lhs >= rhs)
        if left is None or right is None:
            return None
        lhs, rhs = _promote_numeric_pair(left, right)
        if op == "add":
            return _check_finite_result(lhs + rhs)
        if op == "sub":
            return _check_finite_result(lhs - rhs)
        if op == "mul":
            return _check_finite_result(lhs * rhs)
        if op == "div":
            if rhs == 0:
                return None
            return _check_finite_result(lhs / rhs)
    if isinstance(expr, DivideExpr):
        den = _eval_row_expr(expr.denominator, row)
        if den is None or (_is_number(den) and den == 0):
            return _eval_row_expr(expr.alternate, row) if expr.alternate is not None else None
        num = _eval_row_expr(expr.numerator, row)
        if num is None:
            return None
        lhs, rhs = _promote_numeric_pair(num, den)
        return _check_finite_result(lhs / rhs)
    if isinstance(expr, SemanticIfExpr):
        cond = _eval_row_expr(expr.condition, row)
        return _eval_row_expr(expr.then_expr if bool(cond) else expr.else_expr, row)
    if isinstance(expr, SwitchExpr):
        for case in expr.cases:
            if bool(_eval_row_expr(case.condition, row)):
                return _eval_row_expr(case.result, row)
        return _eval_row_expr(expr.default, row)
    if isinstance(expr, SemanticFuncExpr):
        vals = [_eval_row_expr(arg, row) for arg in expr.args]
        if expr.func == "concat":
            if all(v is None for v in vals):
                return None
            return "".join("" if v is None else str(v) for v in vals)
        if len(vals) != 1:
            raise ValueError(f"Function '{expr.func}' expects 1 argument, got {len(vals)}")
        val = vals[0]
        if val is None:
            return None
        if expr.func == "upper":
            return str(val).upper()
        if expr.func == "lower":
            return str(val).lower()
        if expr.func == "trim":
            return str(val).strip()
        if expr.func in {"year", "month", "day"}:
            if not isinstance(val, dt.date):
                raise TypeError(
                    f"Function '{expr.func}' expects date/datetime, got {type(val).__name__}"
                )
            if expr.func == "year":
                return val.year
            if expr.func == "month":
                return val.month
            return val.day
    raise ValueError(f"Unsupported calculated column expression: {type(expr).__name__}")


def _coerce_materialized_value(value: object, dtype: DataType) -> object:
    if value is None:
        return None
    if dtype == "float64":
        if _is_number(value):
            num: Any = value
            return _check_finite_result(float(num))
        raise TypeError(f"Cannot coerce {type(value).__name__} to float64")
    if dtype == "decimal":
        if isinstance(value, Decimal):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return Decimal(value)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"Non-finite float cannot coerce to decimal: {value!r}")
            return Decimal(str(value))
        raise TypeError(f"Cannot coerce {type(value).__name__} to decimal")
    if dtype == "int64":
        if isinstance(value, bool):
            raise TypeError("Cannot coerce bool to int64")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return int(value)
        if isinstance(value, Decimal) and value.is_finite() and value == int(value):
            return int(value)
        raise TypeError(f"Cannot coerce {value!r} ({type(value).__name__}) to int64")
    if dtype == "bool":
        if isinstance(value, bool):
            return value
        raise TypeError(f"Cannot coerce {type(value).__name__} to bool")
    if dtype == "string":
        return str(value)
    if dtype in {"date", "datetime"}:
        if isinstance(value, dt.date):
            return value
        raise TypeError(f"Cannot coerce {type(value).__name__} to {dtype}")
    raise ValueError(f"Unsupported DataType: {dtype}")


def _patch_pbix_metadata(
    pbix_path: Path,
    *,
    calc_col_specs: list[_CalcColSpec],
    partition_m_updates: list[tuple[str, str]],
    aux_m_expressions: list[tuple[str, str]],
    builder: Any,
) -> None:
    """Apply SQLite metadata updates inside ``DataModel`` for calc cols and M."""
    from pbix_mcp.formats.abf_rebuild import (  # pyright: ignore[reportMissingTypeStubs]
        rebuild_abf_with_modified_sqlite,
    )
    from pbix_mcp.formats.datamodel_roundtrip import (  # pyright: ignore[reportMissingTypeStubs]
        compress_datamodel,
        decompress_datamodel,
    )

    with zipfile.ZipFile(pbix_path, "r") as zf:
        entries = [(info, zf.read(info.filename)) for info in zf.infolist()]

    dm_bytes = next((data for info, data in entries if info.filename == "DataModel"), None)
    if dm_bytes is None:
        raise RuntimeError("Generated .pbix is missing DataModel entry")

    def _apply_metadata_patches(conn: sqlite3.Connection) -> None:
        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        filetime = int((now - _FILETIME_EPOCH).total_seconds() * 10_000_000)

        for spec in calc_col_specs:
            trow = conn.execute(
                "SELECT ID FROM [Table] WHERE Name = ? AND ModelID = 1",
                (spec.table,),
            ).fetchone()
            if trow is None:
                raise ValueError(f"Calculated-column table '{spec.table}' not found in DataModel")
            cur = conn.execute(
                "UPDATE [Column] SET Type = 2, Expression = ?, SourceColumn = NULL, "
                "ExplicitDataType = 1, InferredDataType = ?, ModifiedTime = ?, "
                "StructureModifiedTime = ?, RefreshedTime = ? "
                "WHERE TableID = ? AND ExplicitName = ?",
                (
                    spec.expression,
                    spec.amo_type,
                    filetime,
                    filetime,
                    filetime,
                    trow[0],
                    spec.column,
                ),
            )
            if cur.rowcount != 1:
                raise ValueError(
                    f"Expected to update 1 calculated column '{spec.table}[{spec.column}]', "
                    f"updated {cur.rowcount}"
                )

        for tname, m_expr in partition_m_updates:
            trow = conn.execute(
                "SELECT ID FROM [Table] WHERE Name = ? AND ModelID = 1",
                (tname,),
            ).fetchone()
            if trow is None:
                raise ValueError(f"Partition table '{tname}' not found in DataModel")
            cur = conn.execute(
                "UPDATE [Partition] SET QueryDefinition = ?, ModifiedTime = ?, RefreshedTime = ? "
                "WHERE TableID = ? AND Type = 4",
                (m_expr, filetime, filetime, trow[0]),
            )
            if cur.rowcount < 1:
                raise ValueError(f"No M partition found for table '{tname}' in DataModel")

        if aux_m_expressions:
            maxid_row = conn.execute(
                "SELECT Value FROM DBPROPERTIES WHERE Name = 'MAXID'"
            ).fetchone()
            current_max = int(maxid_row[0]) if maxid_row is not None else 0
            for tbl_sql in (
                "[Table]",
                "[Column]",
                "[Partition]",
                "[Measure]",
                "[Relationship]",
                "[Expression]",
            ):
                row = conn.execute(f"SELECT COALESCE(MAX(ID), 0) FROM {tbl_sql}").fetchone()
                if row is not None:
                    current_max = max(current_max, int(row[0]))
            next_id = current_max + 1
            for ename, m_expr in aux_m_expressions:
                conn.execute(
                    "INSERT INTO [Expression] (ID, ModelID, Name, Kind, Expression, ModifiedTime) "
                    "VALUES (?, 1, ?, 0, ?, ?)",
                    (next_id, ename, m_expr, filetime),
                )
                next_id += 1
            if maxid_row is not None:
                conn.execute(
                    "UPDATE DBPROPERTIES SET Value = ? WHERE Name = 'MAXID'",
                    (str(next_id - 1),),
                )

        conn.commit()

    abf = decompress_datamodel(dm_bytes)
    new_abf = rebuild_abf_with_modified_sqlite(abf, _apply_metadata_patches)
    new_dm = compress_datamodel(new_abf, original_dm=dm_bytes)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as out_zf:
        for info, data in entries:
            payload = new_dm if info.filename == "DataModel" else data
            zi = zipfile.ZipInfo(filename=info.filename, date_time=info.date_time)
            zi.compress_type = info.compress_type
            zi.external_attr = info.external_attr
            zi.create_system = info.create_system
            out_zf.writestr(zi, payload)
    patched_bytes = buf.getvalue()

    validate_fn = getattr(builder, "validate", None)
    if callable(validate_fn):
        issues = validate_fn(patched_bytes)
        if isinstance(issues, (list, tuple)) and issues:
            raise RuntimeError(
                f"Post-patch PBIX validation failed: {'; '.join(str(i) for i in issues)}"
            )

    pbix_path.write_bytes(patched_bytes)


def write_pbix_project(
    bundle: ProjectBundle,
    pbix_path: Path | str,
    *,
    diagnostics: list[Diagnostic] | None = None,
) -> Path:
    """Write a ProjectBundle as a ``.pbix`` file using the optional pbix-mcp extra.

    Warning diagnostics are collected into ``diagnostics`` when given, otherwise
    surfaced via ``warnings.warn``. Any failure raises :class:`RosettabularError`
    with a ``PBIX_WRITE_FAILED`` diagnostic; no partial file is left behind.
    """
    out = Path(pbix_path)
    # Check optional dependency before creating output directories.
    builder_type = _load_builder_type()
    # Capture before normalization: ensure_bundle_layers synthesizes source-only
    # pipelines from data tables, which must not overwrite Enter-data queries.
    explicit_pipelines = tuple(bundle.ir.etl.pipelines)
    normalized = ensure_bundle_layers(bundle, data_dir_prefix="data")

    semantic_table_names = {t.name for t in normalized.ir.semantic.tables}
    calc_col_specs: list[_CalcColSpec] = []
    partition_m_updates: list[tuple[str, str]] = []
    aux_m_expressions: list[tuple[str, str]] = []

    tmp_path: Path | None = None
    tz_warned: set[tuple[str, str]] = set()
    try:
        builder = builder_type(normalized.ir.name)
        for tbl in normalized.ir.semantic.tables:
            columns = [
                {"name": c.name, "data_type": _PBIX_TYPE_MAP[c.data_type]} for c in tbl.columns
            ]
            col_types: dict[str, DataType] = {c.name: c.data_type for c in tbl.columns}
            df = normalized.data_tables.get(tbl.name)
            raw_rows: list[dict[str, object]] | None = None
            if df is not None:
                raw_rows = []
                for row in df.iter_rows():
                    raw_row: dict[str, object] = {}
                    for name, value in zip(df.columns, row, strict=True):
                        if isinstance(value, dt.datetime) and value.tzinfo is not None:
                            if (tbl.name, name) not in tz_warned:
                                tz_warned.add((tbl.name, name))
                                _note(
                                    make_diagnostic(
                                        "PBIX_TIMEZONE_NORMALIZED",
                                        f"Timezone-aware datetime values in '{tbl.name}.{name}' were "
                                        "normalized to naive UTC for .pbix output",
                                        severity="warning",
                                        source=f"{tbl.name}.{name}",
                                    ),
                                    diagnostics,
                                )
                            value = value.astimezone(dt.timezone.utc).replace(tzinfo=None)
                        raw_row[name] = value
                    raw_rows.append(raw_row)

            ordered_dims, skipped_dims = _order_dimensions(tbl)
            for dim, reason in skipped_dims:
                _note(
                    make_diagnostic(
                        "PBIX_DIMENSIONS_NOT_EMBEDDED",
                        f"Calculated column '{tbl.name}[{dim.name}]' was not embedded in .pbix output: {reason}",
                        severity="warning",
                        source=f"{tbl.name}.{dim.name}",
                        line=1,
                        column=1,
                    ),
                    diagnostics,
                )

            calc_col_names: list[str] = []
            failed_dims: set[str] = set()
            for dim in ordered_dims:
                refs, _ = _collect_same_table_col_refs(dim.expr, tbl.name)
                bad_refs = sorted(r for r in refs if r in failed_dims)
                if bad_refs:
                    failed_dims.add(dim.name)
                    _note(
                        make_diagnostic(
                            "PBIX_DIMENSIONS_NOT_EMBEDDED",
                            f"Calculated column '{tbl.name}[{dim.name}]' was not embedded in .pbix output: "
                            f"depends on failed calculated column(s): {', '.join(bad_refs)}",
                            severity="warning",
                            source=f"{tbl.name}.{dim.name}",
                            line=1,
                            column=1,
                        ),
                        diagnostics,
                    )
                    continue
                try:
                    dax_expr = emit_dax(dim.expr, table_name=tbl.name)
                    inferred = _infer_semantic_expr_type(dim.expr, col_types)
                    evaluated: list[object] = []
                    if raw_rows is not None:
                        for raw_row in raw_rows:
                            evaluated.append(_eval_row_expr(dim.expr, raw_row))
                    dim_dtype = (
                        inferred if inferred is not None else _infer_type_from_values(evaluated)
                    )
                    coerced = [_coerce_materialized_value(v, dim_dtype) for v in evaluated]
                except Exception as exc:
                    failed_dims.add(dim.name)
                    _note(
                        make_diagnostic(
                            "PBIX_DIMENSIONS_NOT_EMBEDDED",
                            f"Calculated column '{tbl.name}[{dim.name}]' was not embedded in .pbix output: {exc}",
                            severity="warning",
                            source=f"{tbl.name}.{dim.name}",
                            line=1,
                            column=1,
                        ),
                        diagnostics,
                    )
                    continue

                if raw_rows is not None:
                    for raw_row, val in zip(raw_rows, coerced, strict=True):
                        raw_row[dim.name] = val
                col_types[dim.name] = dim_dtype
                columns.append({"name": dim.name, "data_type": _PBIX_TYPE_MAP[dim_dtype]})
                calc_col_names.append(dim.name)
                calc_col_specs.append(
                    _CalcColSpec(
                        table=tbl.name,
                        column=dim.name,
                        expression=dax_expr,
                        amo_type=_AMO_TYPE_MAP[dim_dtype],
                    )
                )

            rows: list[dict[str, object]] | None = None
            if raw_rows is not None:
                rows = [{k: _cell_value(v) for k, v in raw_row.items()} for raw_row in raw_rows]

            if calc_col_names:
                builder.add_table(tbl.name, columns, rows=rows, calc_columns=calc_col_names)
            else:
                builder.add_table(tbl.name, columns, rows=rows)
            for measure in tbl.measures:
                builder.add_measure(
                    tbl.name, measure.name, emit_dax(measure.expr, table_name=tbl.name)
                )

        for rel in normalized.ir.semantic.relationships:
            builder.add_relationship(
                rel.from_table,
                rel.from_column,
                rel.to_table,
                rel.to_column,
                auto_orient=False,
            )

        for pipeline in explicit_pipelines:
            m_expr = emit_m(EtlIR(pipelines=(pipeline,))).strip()
            if pipeline.name in semantic_table_names:
                partition_m_updates.append((pipeline.name, m_expr))
            else:
                aux_m_expressions.append((pipeline.name, m_expr))
                _note(
                    make_diagnostic(
                        "PBIX_AUXILIARY_M_EMBEDDED_AS_EXPRESSION",
                        f"ETL pipeline '{pipeline.name}' has no matching semantic table; "
                        "embedded as a shared model Expression instead of a table partition",
                        severity="warning",
                        source=f"etl.{pipeline.name}",
                        line=1,
                        column=1,
                    ),
                    diagnostics,
                )

        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out.stem}_",
            suffix=".pbix.tmp",
            dir=out.parent,
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        builder.save(str(tmp_path))
        if calc_col_specs or partition_m_updates or aux_m_expressions:
            _patch_pbix_metadata(
                tmp_path,
                calc_col_specs=calc_col_specs,
                partition_m_updates=partition_m_updates,
                aux_m_expressions=aux_m_expressions,
                builder=builder,
            )
        os.replace(tmp_path, out)
        tmp_path = None
    except RosettabularError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise RosettabularError(
            make_diagnostic(
                "PBIX_WRITE_FAILED",
                f"Failed to write .pbix via pbix-mcp: {exc}",
                source=str(out),
            )
        ) from exc
    return out
