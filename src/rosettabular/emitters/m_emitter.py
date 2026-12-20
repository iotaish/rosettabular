"""Power Query M emitter rendering canonical EtlIR into safe-subset M code."""

from __future__ import annotations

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
    DataType,
    EtlExpr,
    EtlIR,
    EtlPipeline,
    FilterRowsStep,
    GroupByStep,
    IfExpr,
    IsNullExpr,
    JoinKind,
    JoinStep,
    LiteralExpr,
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

_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _escape_string(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _format_ident(name: str) -> str:
    if _SIMPLE_IDENT_RE.match(name):
        return name
    return '#"' + name.replace('"', '""') + '"'


def _format_string_list(values: tuple[str, ...]) -> str:
    return "{" + ", ".join(_escape_string(v) for v in values) + "}"


def _emit_expr(expr: EtlExpr) -> str:
    if isinstance(expr, ColumnRefExpr):
        return f"[{_format_ident(expr.name)}]"
    if isinstance(expr, LiteralExpr):
        val = expr.value
        if val is None:
            return "null"
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, (int, float)):
            return repr(val)
        return _escape_string(val)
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
    raise EmitError(make_diagnostic("M_EMIT_EXPR_ERROR", f"Unsupported expression: {expr!r}"))


def _topo_sort_pipelines(pipelines: tuple[EtlPipeline, ...]) -> list[EtlPipeline]:
    by_name = {p.name: p for p in pipelines}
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
        visiting.remove(pipeline.name)
        visited.add(pipeline.name)
        result.append(pipeline)

    for pipeline in pipelines:
        visit(pipeline)
    return result


def _emit_pipeline_let(pipeline: EtlPipeline, indent: str = "    ") -> str:
    bindings: list[str] = []
    prev_step = ""
    for idx, step in enumerate(pipeline.steps, start=1):
        step_name = f"Step{idx}"
        if isinstance(step, SourceStep):
            if step.format == "parquet":
                rhs = f"Parquet.Document(File.Contents({_escape_string(step.path)}))"
            elif step.format == "csv":
                rhs = f"Table.PromoteHeaders(Csv.Document(File.Contents({_escape_string(step.path)})), [PromoteAllScalars=true])"
            else:
                sheet = step.sheet or "Sheet1"
                rhs = (
                    f"Table.PromoteHeaders("
                    f"Excel.Workbook(File.Contents({_escape_string(step.path)}), null, true)"
                    f'{{[Item={_escape_string(sheet)}, Kind="Sheet"]}}[Data], '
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
            join_name = f"Step{idx}_Join"
            join_rhs = (
                f"Table.NestedJoin({prev_step}, {_format_string_list(step.left_on)}, "
                f"{_format_ident(step.right_pipeline)}, {_format_string_list(step.right_on)}, "
                f"{_escape_string('joined')}, {_M_JOIN_KIND_EMIT[step.how]})"
            )
            bindings.append(f"{indent}{join_name} = {join_rhs}")
            if step.right_columns:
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

    body = ",\n".join(bindings)
    return f"let\n{body}\nin\n{indent}{prev_step}"


def emit_m(etl_ir: EtlIR) -> str:
    """Emit canonical EtlIR as a Power Query M script."""
    if not etl_ir.pipelines:
        raise EmitError(make_diagnostic("M_EMIT_EMPTY", "Cannot emit empty EtlIR"))
    ordered = _topo_sort_pipelines(etl_ir.pipelines)
    if len(ordered) == 1:
        return _emit_pipeline_let(ordered[0]) + "\n"
    blocks = [
        f"shared {_format_ident(pipeline.name)} = {_emit_pipeline_let(pipeline)};"
        for pipeline in ordered
    ]
    return "section Section1;\n\n" + "\n\n".join(blocks) + "\n"
