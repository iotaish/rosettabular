"""Polars LazyFrame Python emitter rendering canonical EtlIR."""

from __future__ import annotations

import keyword
import math
import re

from rosettabular.ir.diagnostics import EmitError, make_diagnostic
from rosettabular.ir.etl_ir import (
    AddColumnStep,
    BinaryExpr,
    BinaryOp,
    CastColumnsStep,
    CastExpr,
    ColumnRefExpr,
    ConcatStep,
    DataType,
    DistinctStep,
    DropColumnsStep,
    EtlExpr,
    EtlIR,
    EtlPipeline,
    FillNullStep,
    FilterRowsStep,
    FuncCallExpr,
    GroupByStep,
    IfExpr,
    IsNullExpr,
    JoinStep,
    LiteralExpr,
    LiteralTableStep,
    LiteralValue,
    RenameColumnsStep,
    ReplaceTextStep,
    SelectColumnsStep,
    SortStep,
    SourceStep,
    UnaryExpr,
)

_POLARS_TYPE_EMIT: dict[DataType, str] = {
    "int64": "pl.Int64",
    "float64": "pl.Float64",
    "decimal": "pl.Decimal(18, 4)",
    "string": "pl.String",
    "bool": "pl.Boolean",
    "date": "pl.Date",
    "datetime": "pl.Datetime",
}

_POLARS_OP_EMIT: dict[BinaryOp, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "eq": "==",
    "ne": "!=",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "and": "&",
    "or": "|",
}

_SAFE_CAST_TYPES: frozenset[DataType] = frozenset({"date", "datetime", "bool"})

# Wire-format constant: must match _REGISTRY_VAR in parsers/polars_parser.py.
# Emitted only when at least one pipeline name needed sanitization; maps
# sanitized identifiers back to the original pipeline names.
_REGISTRY_VAR = "_rosettabular_pipeline_names"
_IDENT_INVALID_RE = re.compile(r"[^0-9A-Za-z_]")


def _check_finite_literal(val: LiteralValue, code: str) -> None:
    if isinstance(val, float) and not math.isfinite(val):
        raise EmitError(
            make_diagnostic(code, f"Non-finite float literal {val!r} cannot be emitted")
        )


def _emit_cast_expr(inner_code: str, data_type: DataType) -> str:
    if data_type == "date":
        return f"{inner_code}.cast(pl.String).str.slice(0, 10).str.to_date()"
    if data_type == "datetime":
        return f"{inner_code}.cast(pl.String).str.to_datetime()"
    if data_type == "bool":
        return (
            f"{inner_code}.cast(pl.String).str.to_lowercase()"
            ".replace_strict({'true': True, 'false': False, '1': True, '0': False}, "
            "return_dtype=pl.Boolean)"
        )
    return f"{inner_code}.cast({_POLARS_TYPE_EMIT[data_type]})"


def _sanitize_ident(name: str, used: set[str]) -> str:
    """Map an arbitrary pipeline name to a unique valid Python identifier.

    Deterministic for a given iteration order: invalid characters become
    underscores, leading digits are prefixed, Python keywords and the ``pl``
    import are suffixed, and collisions receive a numeric suffix.
    """
    ident = _IDENT_INVALID_RE.sub("_", name)
    if not ident or ident[0].isdigit():
        ident = f"_{ident}"
    if keyword.iskeyword(ident) or ident == "pl":
        ident = f"{ident}_"
    candidate = ident
    suffix = 2
    while candidate in used:
        candidate = f"{ident}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _emit_expr(expr: EtlExpr) -> str:
    if isinstance(expr, ColumnRefExpr):
        return f"pl.col({expr.name!r})"
    if isinstance(expr, LiteralExpr):
        _check_finite_literal(expr.value, "POLARS_EMIT_EXPR_ERROR")
        return f"pl.lit({expr.value!r})"
    if isinstance(expr, BinaryExpr):
        # Always parenthesize operands so &/| never bind tighter than comparisons.
        op = _POLARS_OP_EMIT[expr.op]
        return f"({_emit_expr(expr.left)} {op} {_emit_expr(expr.right)})"
    if isinstance(expr, UnaryExpr):
        if expr.op == "neg":
            return f"(-{_emit_expr(expr.operand)})"
        return f"(~{_emit_expr(expr.operand)})"
    if isinstance(expr, IfExpr):
        return (
            f"pl.when({_emit_expr(expr.condition)})"
            f".then({_emit_expr(expr.then_expr)})"
            f".otherwise({_emit_expr(expr.else_expr)})"
        )
    if isinstance(expr, CastExpr):
        return _emit_cast_expr(_emit_expr(expr.expr), expr.data_type)
    if isinstance(expr, IsNullExpr):
        method = "is_not_null" if expr.negated else "is_null"
        return f"{_emit_expr(expr.expr)}.{method}()"
    if isinstance(expr, FuncCallExpr):
        if expr.func == "concat":
            if not expr.args:
                raise EmitError(
                    make_diagnostic(
                        "POLARS_EMIT_FUNC_ERROR",
                        "Function 'concat' expects at least 1 argument, got 0",
                    )
                )
            args_str = ", ".join(_emit_expr(a) for a in expr.args)
            return f"pl.concat_str([{args_str}], ignore_nulls=True)"
        if len(expr.args) != 1:
            raise EmitError(
                make_diagnostic(
                    "POLARS_EMIT_FUNC_ERROR",
                    f"Function '{expr.func}' expects 1 argument, got {len(expr.args)}",
                )
            )
        arg_expr = _emit_expr(expr.args[0])
        method_map = {
            "upper": ".str.to_uppercase()",
            "lower": ".str.to_lowercase()",
            "trim": ".str.strip_chars()",
            "year": ".dt.year().cast(pl.Int64)",
            "month": ".dt.month().cast(pl.Int64)",
            "day": ".dt.day().cast(pl.Int64)",
        }
        return f"{arg_expr}{method_map[expr.func]}"
    raise EmitError(make_diagnostic("POLARS_EMIT_EXPR_ERROR", f"Unsupported expression: {expr!r}"))


def _topo_sort_pipelines(pipelines: tuple[EtlPipeline, ...]) -> list[EtlPipeline]:
    by_name: dict[str, EtlPipeline] = {}
    for p in pipelines:
        if p.name in by_name:
            raise EmitError(
                make_diagnostic(
                    "POLARS_EMIT_DUPLICATE_PIPELINE",
                    f"Duplicate pipeline name '{p.name}'",
                )
            )
        by_name[p.name] = p
    visited: set[str] = set()
    visiting: set[str] = set()
    result: list[EtlPipeline] = []

    def visit(pipeline: EtlPipeline) -> None:
        if pipeline.name in visited:
            return
        if pipeline.name in visiting:
            raise EmitError(
                make_diagnostic(
                    "POLARS_CYCLE_ERROR",
                    f"Cyclic join dependency detected involving pipeline '{pipeline.name}'",
                )
            )
        visiting.add(pipeline.name)
        for step in pipeline.steps:
            if isinstance(step, JoinStep) and step.right_pipeline in by_name:
                visit(by_name[step.right_pipeline])
            elif isinstance(step, ConcatStep):
                for dep_name in step.pipelines:
                    if dep_name in by_name:
                        visit(by_name[dep_name])
        visiting.remove(pipeline.name)
        visited.add(pipeline.name)
        result.append(pipeline)

    for pipeline in pipelines:
        visit(pipeline)
    return result


def _emit_pipeline(pipeline: EtlPipeline, ident_of: dict[str, str]) -> str:
    if not pipeline.steps or not isinstance(
        pipeline.steps[0], (SourceStep, LiteralTableStep, ConcatStep)
    ):
        raise EmitError(
            make_diagnostic(
                "POLARS_EMIT_SOURCE_ERROR",
                f"Pipeline '{pipeline.name}' must start with a SourceStep, "
                "LiteralTableStep, or ConcatStep",
            )
        )
    first = pipeline.steps[0]
    if isinstance(first, ConcatStep):
        if not first.pipelines:
            raise EmitError(
                make_diagnostic(
                    "POLARS_EMIT_CONCAT_ERROR",
                    "ConcatStep requires at least one pipeline",
                )
            )
        items = ", ".join(ident_of.get(name, name) for name in first.pipelines)
        lines = [f"pl.concat([{items}])"]
    elif isinstance(first, LiteralTableStep):
        if len(set(first.columns)) != len(first.columns):
            raise EmitError(
                make_diagnostic(
                    "POLARS_EMIT_LITERAL_TABLE_ERROR",
                    "LiteralTableStep contains duplicate column names",
                )
            )
        if not first.columns and first.rows:
            raise EmitError(
                make_diagnostic(
                    "POLARS_EMIT_LITERAL_TABLE_ERROR",
                    "LiteralTableStep cannot have rows without columns",
                )
            )
        for row in first.rows:
            for cell in row:
                _check_finite_literal(cell, "POLARS_EMIT_LITERAL_TABLE_ERROR")
        columns = {c: [row[i] for row in first.rows] for i, c in enumerate(first.columns)}
        lines = [f"pl.LazyFrame({columns!r})"]
    elif first.format == "parquet":
        lines = [f"pl.scan_parquet({first.path!r})"]
    elif first.format == "csv":
        lines = [f"pl.scan_csv({first.path!r})"]
    else:
        if first.sheet is None:
            raise EmitError(
                make_diagnostic(
                    "POLARS_EMIT_EXCEL_SHEET_REQUIRED",
                    "Excel SourceStep requires an explicit sheet name",
                )
            )
        lines = [f"pl.read_excel({first.path!r}, sheet_name={first.sheet!r}).lazy()"]

    for step in pipeline.steps[1:]:
        if isinstance(step, SelectColumnsStep):
            lines.append(f".select({list(step.columns)!r})")
        elif isinstance(step, FilterRowsStep):
            lines.append(f".filter({_emit_expr(step.predicate)})")
        elif isinstance(step, CastColumnsStep):
            if len({c.column for c in step.casts}) != len(step.casts):
                raise EmitError(
                    make_diagnostic(
                        "POLARS_EMIT_CAST_ERROR",
                        "CastColumnsStep contains duplicate target column names",
                    )
                )
            if any(c.data_type in _SAFE_CAST_TYPES for c in step.casts):
                cast_exprs = ", ".join(
                    f"{_emit_cast_expr(f'pl.col({c.column!r})', c.data_type)}.alias({c.column!r})"
                    for c in step.casts
                )
                lines.append(f".with_columns([{cast_exprs}])")
            else:
                mapping = ", ".join(
                    f"{c.column!r}: {_POLARS_TYPE_EMIT[c.data_type]}" for c in step.casts
                )
                lines.append(f".cast({{{mapping}}})")
        elif isinstance(step, AddColumnStep):
            lines.append(f".with_columns({_emit_expr(step.expr)}.alias({step.name!r}))")
        elif isinstance(step, JoinStep):
            right_ident = ident_of.get(step.right_pipeline, step.right_pipeline)
            if step.right_columns is not None:
                cols: list[str] = []
                seen_right: set[str] = set()
                for col in (*step.right_on, *step.right_columns):
                    if col not in seen_right:
                        seen_right.add(col)
                        cols.append(col)
                right_expr = f"{right_ident}.select({cols!r})"
            else:
                right_expr = right_ident
            lines.append(
                f".join({right_expr}, left_on={list(step.left_on)!r}, "
                f"right_on={list(step.right_on)!r}, how={step.how!r})"
            )
        elif isinstance(step, GroupByStep):
            agg_exprs: list[str] = []
            for agg in step.aggregations:
                if agg.func == "count" and agg.column is None:
                    agg_exprs.append(f"pl.len().alias({agg.alias!r})")
                else:
                    if agg.column is None:
                        raise EmitError(
                            make_diagnostic(
                                "POLARS_EMIT_AGG_ERROR",
                                f"Aggregation '{agg.alias}' ({agg.func}) requires a column",
                            )
                        )
                    agg_exprs.append(f"pl.col({agg.column!r}).{agg.func}().alias({agg.alias!r})")
            lines.append(f".group_by({list(step.keys)!r}).agg([{', '.join(agg_exprs)}])")
        elif isinstance(step, SortStep):
            cols = [k.column for k in step.by]
            desc = [k.descending for k in step.by]
            lines.append(f".sort({cols!r}, descending={desc!r})")
        elif isinstance(step, RenameColumnsStep):
            if len({r.old_name for r in step.mapping}) != len(step.mapping):
                raise EmitError(
                    make_diagnostic(
                        "POLARS_EMIT_RENAME_ERROR",
                        "RenameColumnsStep contains duplicate source column names",
                    )
                )
            mapping = ", ".join(f"{r.old_name!r}: {r.new_name!r}" for r in step.mapping)
            lines.append(f".rename({{{mapping}}})")
        elif isinstance(step, DropColumnsStep):
            lines.append(f".drop({list(step.columns)!r})")
        elif isinstance(step, DistinctStep):
            if step.columns is None:
                lines.append(".unique()")
            else:
                if not step.columns:
                    raise EmitError(
                        make_diagnostic(
                            "POLARS_EMIT_DISTINCT_ERROR",
                            "DistinctStep.columns cannot be empty (use None for all columns)",
                        )
                    )
                lines.append(f".unique(subset={list(step.columns)!r})")
        elif isinstance(step, FillNullStep):
            if not step.columns:
                raise EmitError(
                    make_diagnostic(
                        "POLARS_EMIT_FILL_NULL_ERROR",
                        "FillNullStep requires at least one target column",
                    )
                )
            if step.value is None:
                raise EmitError(
                    make_diagnostic(
                        "POLARS_EMIT_FILL_NULL_ERROR",
                        "FillNullStep.value cannot be None",
                    )
                )
            _check_finite_literal(step.value, "POLARS_EMIT_FILL_NULL_ERROR")
            exprs = ", ".join(f"pl.col({col!r}).fill_null({step.value!r})" for col in step.columns)
            lines.append(f".with_columns([{exprs}])")
        elif isinstance(step, ReplaceTextStep):
            if not step.columns:
                raise EmitError(
                    make_diagnostic(
                        "POLARS_EMIT_REPLACE_TEXT_ERROR",
                        "ReplaceTextStep requires at least one target column",
                    )
                )
            exprs = ", ".join(
                f"pl.col({col!r}).str.replace_all({step.old!r}, {step.new!r}, literal=True)"
                for col in step.columns
            )
            lines.append(f".with_columns([{exprs}])")
        else:
            raise EmitError(
                make_diagnostic(
                    "POLARS_EMIT_STEP_ERROR",
                    f"Unsupported ETL step type '{type(step).__name__}'",
                )
            )

    chain = "\n    ".join(lines)
    return f"{ident_of.get(pipeline.name, pipeline.name)} = (\n    {chain}\n)"


def emit_polars(etl_ir: EtlIR) -> str:
    """Emit canonical EtlIR as a Polars LazyFrame Python script.

    Pipeline names that are not valid Python identifiers are sanitized, and a
    ``_rosettabular_pipeline_names`` registry mapping sanitized identifiers
    back to the original names is emitted so the parser can restore them.
    """
    if not etl_ir.pipelines:
        raise EmitError(make_diagnostic("POLARS_EMIT_EMPTY", "Cannot emit empty EtlIR"))
    ordered = _topo_sort_pipelines(etl_ir.pipelines)
    used: set[str] = {"pl", _REGISTRY_VAR}
    ident_of: dict[str, str] = {}
    for pipeline in ordered:
        ident_of[pipeline.name] = _sanitize_ident(pipeline.name, used)
    for pipeline in ordered:
        for step in pipeline.steps:
            if isinstance(step, JoinStep) and step.right_pipeline not in ident_of:
                ident_of[step.right_pipeline] = _sanitize_ident(step.right_pipeline, used)
            elif isinstance(step, ConcatStep):
                for dep_name in step.pipelines:
                    if dep_name not in ident_of:
                        ident_of[dep_name] = _sanitize_ident(dep_name, used)
    header = ["import polars as pl"]
    renamed: dict[str, str] = {ident: orig for orig, ident in ident_of.items() if ident != orig}
    if renamed:
        header.append("")
        header.append(f"{_REGISTRY_VAR} = {renamed!r}")
    blocks = [_emit_pipeline(pipeline, ident_of) for pipeline in ordered]
    return "\n".join(header) + "\n\n" + "\n\n".join(blocks) + "\n"
