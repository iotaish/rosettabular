"""Power Query M emitter rendering canonical EtlIR into safe-subset M code."""

from __future__ import annotations

import math
import re

from rosettabular.ir.diagnostics import EmitError, make_diagnostic
from rosettabular.ir.etl_ir import (
    AddColumnStep,
    AggFunc,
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
    EtlFuncName,
    EtlIR,
    EtlPipeline,
    FillNullStep,
    FilterRowsStep,
    FuncCallExpr,
    GroupByStep,
    IfExpr,
    IsNullExpr,
    JoinKind,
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

_M_TYPE_EMIT: dict[DataType, str] = {
    "int64": "Int64.Type",
    "float64": "type number",
    "decimal": "Currency.Type",
    "string": "type text",
    "bool": "type logical",
    "date": "type date",
    "datetime": "type datetime",
}

_M_FROM_EMIT: dict[DataType, str] = {
    "int64": "Int64.From",
    "float64": "Number.From",
    "decimal": "Currency.From",
    "string": "Text.From",
    "bool": "Logical.From",
    "date": "Date.From",
    "datetime": "DateTime.From",
}

_M_JOIN_KIND_EMIT: dict[JoinKind, str] = {
    "inner": "JoinKind.Inner",
    "left": "JoinKind.LeftOuter",
    "right": "JoinKind.RightOuter",
    "full": "JoinKind.FullOuter",
}

_M_OP_EMIT: dict[BinaryOp, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "eq": "=",
    "ne": "<>",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "and": "and",
    "or": "or",
}

_M_AGG_EMIT: dict[AggFunc, str] = {
    "sum": "List.Sum",
    "mean": "List.Average",
    "min": "List.Min",
    "max": "List.Max",
    "count": "List.NonNullCount",
    "n_unique": "List.Count(List.Distinct",
}

_M_SCALAR_FUNC_EMIT: dict[EtlFuncName, str] = {
    "upper": "Text.Upper",
    "lower": "Text.Lower",
    "trim": "Text.Trim",
    "concat": "Text.Combine",
    "year": "Date.Year",
    "month": "Date.Month",
    "day": "Date.Day",
}

_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_M_KEYWORDS: frozenset[str] = frozenset(
    {
        "and",
        "as",
        "each",
        "else",
        "error",
        "false",
        "if",
        "in",
        "is",
        "let",
        "meta",
        "not",
        "null",
        "or",
        "otherwise",
        "section",
        "shared",
        "then",
        "true",
        "try",
        "type",
    }
)


def _escape_m_content(value: str) -> str:
    # Escape '#(' first so literal text like "#(lf)" survives a roundtrip, then
    # control characters as M escape sequences, then double quotes.
    escaped = value.replace("#(", "#(#)(")
    escaped = escaped.replace("\r", "#(cr)").replace("\n", "#(lf)").replace("\t", "#(tab)")
    return escaped.replace('"', '""')


def _escape_string(value: str) -> str:
    return '"' + _escape_m_content(value) + '"'


def _format_ident(name: str) -> str:
    if _SIMPLE_IDENT_RE.match(name) and name not in _M_KEYWORDS:
        return name
    return '#"' + _escape_m_content(name) + '"'


def _format_string_list(values: tuple[str, ...]) -> str:
    return "{" + ", ".join(_escape_string(v) for v in values) + "}"


def _emit_literal_value(val: LiteralValue) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        if not math.isfinite(val):
            raise EmitError(
                make_diagnostic(
                    "M_EMIT_EXPR_ERROR",
                    f"Non-finite float literal {val!r} cannot be emitted",
                )
            )
        return repr(val)
    if isinstance(val, int):
        return repr(val)
    return _escape_string(val)


def _emit_expr(expr: EtlExpr) -> str:
    if isinstance(expr, ColumnRefExpr):
        return f"[{_format_ident(expr.name)}]"
    if isinstance(expr, LiteralExpr):
        return _emit_literal_value(expr.value)
    if isinstance(expr, BinaryExpr):
        op = _M_OP_EMIT[expr.op]
        return f"({_emit_expr(expr.left)} {op} {_emit_expr(expr.right)})"
    if isinstance(expr, UnaryExpr):
        if expr.op == "neg":
            return f"(-{_emit_expr(expr.operand)})"
        return f"(not {_emit_expr(expr.operand)})"
    if isinstance(expr, IfExpr):
        return (
            f"(if {_emit_expr(expr.condition)} then {_emit_expr(expr.then_expr)} "
            f"else {_emit_expr(expr.else_expr)})"
        )
    if isinstance(expr, CastExpr):
        return f"{_M_FROM_EMIT[expr.data_type]}({_emit_expr(expr.expr)})"
    if isinstance(expr, IsNullExpr):
        op = "<>" if expr.negated else "="
        return f"({_emit_expr(expr.expr)} {op} null)"
    if isinstance(expr, FuncCallExpr):
        fn = _M_SCALAR_FUNC_EMIT[expr.func]
        if expr.func == "concat":
            if not expr.args:
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_FUNC_ERROR",
                        "Function 'concat' expects at least 1 argument, got 0",
                    )
                )
            args_str = ", ".join(_emit_expr(a) for a in expr.args)
            return f"{fn}({{{args_str}}})"
        if len(expr.args) != 1:
            raise EmitError(
                make_diagnostic(
                    "M_EMIT_FUNC_ERROR",
                    f"Function '{expr.func}' expects 1 argument, got {len(expr.args)}",
                )
            )
        return f"{fn}({_emit_expr(expr.args[0])})"
    raise EmitError(make_diagnostic("M_EMIT_EXPR_ERROR", f"Unsupported expression: {expr!r}"))


def _topo_sort_pipelines(pipelines: tuple[EtlPipeline, ...]) -> list[EtlPipeline]:
    by_name: dict[str, EtlPipeline] = {}
    for p in pipelines:
        if p.name in by_name:
            raise EmitError(
                make_diagnostic(
                    "M_EMIT_DUPLICATE_PIPELINE",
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
                    "M_CYCLE_ERROR",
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


def _choose_step_prefix(reserved_names: set[str]) -> str:
    prefix = "Step"
    while any(name.startswith(prefix) for name in reserved_names):
        prefix = f"_{prefix}"
    return prefix


def _emit_pipeline_let(
    pipeline: EtlPipeline,
    indent: str = "    ",
    step_prefix: str = "Step",
) -> str:
    if not pipeline.steps:
        raise EmitError(
            make_diagnostic(
                "M_EMIT_EMPTY_PIPELINE",
                f"Pipeline '{pipeline.name}' has no steps",
            )
        )
    if not isinstance(pipeline.steps[0], (SourceStep, LiteralTableStep, ConcatStep)):
        raise EmitError(
            make_diagnostic(
                "M_EMIT_SOURCE_ERROR",
                f"Pipeline '{pipeline.name}' must start with a SourceStep, "
                "LiteralTableStep, or ConcatStep",
            )
        )
    bindings: list[str] = []
    prev_step = ""
    for idx, step in enumerate(pipeline.steps, start=1):
        step_name = f"{step_prefix}{idx}"
        if isinstance(step, LiteralTableStep):
            if idx != 1:
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_LITERAL_TABLE_ERROR",
                        "LiteralTableStep must be the first step of a pipeline",
                    )
                )
            if len(set(step.columns)) != len(step.columns):
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_LITERAL_TABLE_ERROR",
                        "LiteralTableStep contains duplicate column names",
                    )
                )
            if not step.columns and step.rows:
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_LITERAL_TABLE_ERROR",
                        "LiteralTableStep cannot have rows without columns",
                    )
                )
            rows_str = ", ".join(
                "{" + ", ".join(_emit_literal_value(v) for v in row) + "}" for row in step.rows
            )
            rhs = f"Table.FromRows({{{rows_str}}}, {_format_string_list(step.columns)})"
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, SourceStep):
            if idx != 1:
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_SOURCE_ERROR",
                        "SourceStep must be the first step of a pipeline",
                    )
                )
            if step.format == "parquet":
                rhs = f"Parquet.Document(File.Contents({_escape_string(step.path)}))"
            elif step.format == "csv":
                rhs = f"Table.PromoteHeaders(Csv.Document(File.Contents({_escape_string(step.path)})), [PromoteAllScalars=true])"
            else:
                if step.sheet is None:
                    raise EmitError(
                        make_diagnostic(
                            "M_EMIT_EXCEL_SHEET_REQUIRED",
                            "Excel SourceStep requires an explicit sheet name",
                        )
                    )
                rhs = (
                    f"Table.PromoteHeaders("
                    f"Excel.Workbook(File.Contents({_escape_string(step.path)}), null, true)"
                    f'{{[Item={_escape_string(step.sheet)}, Kind="Sheet"]}}[Data], '
                    f"[PromoteAllScalars=true])"
                )
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, SelectColumnsStep):
            rhs = f"Table.SelectColumns({prev_step}, {_format_string_list(step.columns)})"
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, FilterRowsStep):
            rhs = f"Table.SelectRows({prev_step}, each {_emit_expr(step.predicate)})"
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, CastColumnsStep):
            if len({c.column for c in step.casts}) != len(step.casts):
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_CAST_ERROR",
                        "CastColumnsStep contains duplicate target column names",
                    )
                )
            pairs = ", ".join(
                f"{{{_escape_string(c.column)}, {_M_TYPE_EMIT[c.data_type]}}}" for c in step.casts
            )
            rhs = f"Table.TransformColumnTypes({prev_step}, {{{pairs}}})"
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, AddColumnStep):
            rhs = (
                f"Table.AddColumn({prev_step}, {_escape_string(step.name)}, "
                f"each {_emit_expr(step.expr)})"
            )
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, JoinStep):
            join_name = f"{step_prefix}{idx}_Join"
            join_rhs = (
                f"Table.NestedJoin({prev_step}, {_format_string_list(step.left_on)}, "
                f"{_format_ident(step.right_pipeline)}, {_format_string_list(step.right_on)}, "
                f"{_escape_string('joined')}, {_M_JOIN_KIND_EMIT[step.how]})"
            )
            bindings.append(f"{indent}{join_name} = {join_rhs}")
            if step.right_columns is not None:
                col_list = _format_string_list(step.right_columns)
                expand_rhs = (
                    f"Table.ExpandTableColumn({join_name}, {_escape_string('joined')}, "
                    f"{col_list}, {col_list})"
                )
                bindings.append(f"{indent}{step_name} = {expand_rhs}")
                prev_step = step_name
            else:
                prev_step = join_name
        elif isinstance(step, GroupByStep):
            agg_parts: list[str] = []
            for agg in step.aggregations:
                if agg.func == "count" and agg.column is None:
                    agg_expr = "each Table.RowCount(_)"
                elif agg.func == "n_unique":
                    if agg.column is None:
                        raise EmitError(
                            make_diagnostic(
                                "M_EMIT_GROUP_ERROR",
                                f"n_unique aggregation '{agg.alias}' requires a column",
                            )
                        )
                    agg_expr = f"each List.Count(List.Distinct([{_format_ident(agg.column)}]))"
                else:
                    if agg.column is None:
                        raise EmitError(
                            make_diagnostic(
                                "M_EMIT_GROUP_ERROR",
                                f"Aggregation '{agg.alias}' ({agg.func}) requires a column",
                            )
                        )
                    agg_expr = f"each {_M_AGG_EMIT[agg.func]}([{_format_ident(agg.column)}])"
                agg_parts.append(f"{{{_escape_string(agg.alias)}, {agg_expr}}}")
            rhs = (
                f"Table.Group({prev_step}, {_format_string_list(step.keys)}, "
                f"{{{', '.join(agg_parts)}}})"
            )
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, SortStep):
            sort_parts = ", ".join(
                f"{{{_escape_string(k.column)}, {'Order.Descending' if k.descending else 'Order.Ascending'}}}"
                for k in step.by
            )
            rhs = f"Table.Sort({prev_step}, {{{sort_parts}}})"
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, RenameColumnsStep):
            if len({r.old_name for r in step.mapping}) != len(step.mapping):
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_RENAME_ERROR",
                        "RenameColumnsStep contains duplicate source column names",
                    )
                )
            pairs = ", ".join(
                f"{{{_escape_string(r.old_name)}, {_escape_string(r.new_name)}}}"
                for r in step.mapping
            )
            rhs = f"Table.RenameColumns({prev_step}, {{{pairs}}})"
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, DropColumnsStep):
            rhs = f"Table.RemoveColumns({prev_step}, {_format_string_list(step.columns)})"
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, DistinctStep):
            if step.columns is None:
                rhs = f"Table.Distinct({prev_step})"
            else:
                if not step.columns:
                    raise EmitError(
                        make_diagnostic(
                            "M_EMIT_DISTINCT_ERROR",
                            "DistinctStep.columns cannot be empty (use None for all columns)",
                        )
                    )
                rhs = f"Table.Distinct({prev_step}, {_format_string_list(step.columns)})"
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, FillNullStep):
            if not step.columns:
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_FILL_NULL_ERROR",
                        "FillNullStep requires at least one target column",
                    )
                )
            if step.value is None:
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_FILL_NULL_ERROR",
                        "FillNullStep.value cannot be None",
                    )
                )
            lit_expr = _emit_literal_value(step.value)
            rhs = (
                f"Table.ReplaceValue({prev_step}, null, {lit_expr}, "
                f"Replacer.ReplaceValue, {_format_string_list(step.columns)})"
            )
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, ReplaceTextStep):
            if not step.columns:
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_REPLACE_TEXT_ERROR",
                        "ReplaceTextStep requires at least one target column",
                    )
                )
            rhs = (
                f"Table.ReplaceValue({prev_step}, {_escape_string(step.old)}, "
                f"{_escape_string(step.new)}, Replacer.ReplaceText, "
                f"{_format_string_list(step.columns)})"
            )
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        elif isinstance(step, ConcatStep):
            if idx != 1:
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_SOURCE_ERROR",
                        "ConcatStep must be the first step of a pipeline",
                    )
                )
            if not step.pipelines:
                raise EmitError(
                    make_diagnostic(
                        "M_EMIT_CONCAT_ERROR",
                        "ConcatStep requires at least one pipeline",
                    )
                )
            items = ", ".join(_format_ident(p) for p in step.pipelines)
            rhs = f"Table.Combine({{{items}}})"
            bindings.append(f"{indent}{step_name} = {rhs}")
            prev_step = step_name
        else:
            raise EmitError(
                make_diagnostic(
                    "M_EMIT_STEP_ERROR",
                    f"Unsupported ETL step type '{type(step).__name__}'",
                )
            )

    body = ",\n".join(bindings)
    return f"let\n{body}\nin\n{indent}{prev_step}"


def emit_m(etl_ir: EtlIR) -> str:
    """Emit canonical EtlIR as a Power Query M script."""
    if not etl_ir.pipelines:
        raise EmitError(make_diagnostic("M_EMIT_EMPTY", "Cannot emit empty EtlIR"))
    ordered = _topo_sort_pipelines(etl_ir.pipelines)
    reserved_names: set[str] = {p.name for p in ordered}
    for pipeline in ordered:
        for step in pipeline.steps:
            if isinstance(step, JoinStep):
                reserved_names.add(step.right_pipeline)
            elif isinstance(step, ConcatStep):
                reserved_names.update(step.pipelines)
    step_prefix = _choose_step_prefix(reserved_names)
    if len(ordered) == 1:
        return _emit_pipeline_let(ordered[0], step_prefix=step_prefix) + "\n"
    blocks = [
        f"shared {_format_ident(pipeline.name)} = {_emit_pipeline_let(pipeline, step_prefix=step_prefix)};"
        for pipeline in ordered
    ]
    return "section Section1;\n\n" + "\n\n".join(blocks) + "\n"
