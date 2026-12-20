"""Polars LazyFrame Python emitter rendering canonical EtlIR."""

from __future__ import annotations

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


def _emit_expr(expr: EtlExpr) -> str:
    if isinstance(expr, ColumnRefExpr):
        return f"pl.col({expr.name!r})"
    if isinstance(expr, LiteralExpr):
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
        return f"{_emit_expr(expr.expr)}.cast({_POLARS_TYPE_EMIT[expr.data_type]})"
    if isinstance(expr, IsNullExpr):
        method = "is_not_null" if expr.negated else "is_null"
        return f"{_emit_expr(expr.expr)}.{method}()"
    if isinstance(expr, FuncCallExpr):
        if expr.func == "concat":
            args_str = ", ".join(_emit_expr(a) for a in expr.args)
            return f"pl.concat_str([{args_str}])"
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
            "year": ".dt.year()",
            "month": ".dt.month()",
            "day": ".dt.day()",
        }
        return f"{arg_expr}{method_map[expr.func]}"
    raise EmitError(make_diagnostic("POLARS_EMIT_EXPR_ERROR", f"Unsupported expression: {expr!r}"))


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


def _emit_pipeline(pipeline: EtlPipeline) -> str:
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
        items = ", ".join(first.pipelines)
        lines = [f"pl.concat([{items}])"]
    elif isinstance(first, LiteralTableStep):
        columns = {c: [row[i] for row in first.rows] for i, c in enumerate(first.columns)}
        lines = [f"pl.LazyFrame({columns!r})"]
    elif first.format == "parquet":
        lines = [f"pl.scan_parquet({first.path!r})"]
    elif first.format == "csv":
        lines = [f"pl.scan_csv({first.path!r})"]
    else:
        sheet = first.sheet or "Sheet1"
        lines = [f"pl.read_excel({first.path!r}, sheet_name={sheet!r}).lazy()"]

    for step in pipeline.steps[1:]:
        if isinstance(step, SelectColumnsStep):
            lines.append(f".select({list(step.columns)!r})")
        elif isinstance(step, FilterRowsStep):
            lines.append(f".filter({_emit_expr(step.predicate)})")
        elif isinstance(step, CastColumnsStep):
            mapping = ", ".join(
                f"{c.column!r}: {_POLARS_TYPE_EMIT[c.data_type]}" for c in step.casts
            )
            lines.append(f".cast({{{mapping}}})")
        elif isinstance(step, AddColumnStep):
            lines.append(f".with_columns({_emit_expr(step.expr)}.alias({step.name!r}))")
        elif isinstance(step, JoinStep):
            if step.right_columns is not None and len(step.right_columns) > 0:
                cols = list(step.right_on) + list(step.right_columns)
                right_expr = f"{step.right_pipeline}.select({cols!r})"
            else:
                right_expr = step.right_pipeline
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
            mapping = ", ".join(f"{r.old_name!r}: {r.new_name!r}" for r in step.mapping)
            lines.append(f".rename({{{mapping}}})")
        elif isinstance(step, DropColumnsStep):
            lines.append(f".drop({list(step.columns)!r})")
        elif isinstance(step, DistinctStep):
            if step.columns is None:
                lines.append(".unique()")
            else:
                lines.append(f".unique(subset={list(step.columns)!r})")
        elif isinstance(step, FillNullStep):
            exprs = ", ".join(f"pl.col({col!r}).fill_null({step.value!r})" for col in step.columns)
            lines.append(f".with_columns([{exprs}])")
        elif isinstance(step, ReplaceTextStep):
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
    return f"{pipeline.name} = (\n    {chain}\n)"


def emit_polars(etl_ir: EtlIR) -> str:
    """Emit canonical EtlIR as a Polars LazyFrame Python script."""
    if not etl_ir.pipelines:
        raise EmitError(make_diagnostic("POLARS_EMIT_EMPTY", "Cannot emit empty EtlIR"))
    ordered = _topo_sort_pipelines(etl_ir.pipelines)
    blocks = [_emit_pipeline(pipeline) for pipeline in ordered]
    return "import polars as pl\n\n" + "\n\n".join(blocks) + "\n"
