"""DAX emitter rendering canonical SemanticExpr into safe-subset DAX."""

from __future__ import annotations

import re

from rosettabular.ir.diagnostics import EmitError, make_diagnostic
from rosettabular.ir.etl_ir import BinaryOp
from rosettabular.ir.semantic_ir import (
    AggExpr,
    ColumnExpr,
    DivideExpr,
    FilteredExpr,
    MeasureRefExpr,
    SemanticAggFunc,
    SemanticBinaryExpr,
    SemanticExpr,
    SemanticFuncExpr,
    SemanticFuncName,
    SemanticIfExpr,
    SemanticIsNullExpr,
    SemanticLiteralExpr,
    SemanticUnaryExpr,
    SwitchExpr,
)

_DAX_AGG_EMIT: dict[SemanticAggFunc, str] = {
    "sum": "SUM",
    "avg": "AVERAGE",
    "count": "COUNT",
    "distinct_count": "DISTINCTCOUNT",
    "min": "MIN",
    "max": "MAX",
}

_DAX_FUNC_EMIT: dict[SemanticFuncName, str] = {
    "upper": "UPPER",
    "lower": "LOWER",
    "trim": "TRIM",
    "concat": "CONCATENATE",
    "year": "YEAR",
    "month": "MONTH",
    "day": "DAY",
}

_DAX_OP_EMIT: dict[BinaryOp, str] = {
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
    "and": "&&",
    "or": "||",
}

_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _quote_table(name: str) -> str:
    if _SIMPLE_IDENT_RE.match(name):
        return name
    return "'" + name.replace("'", "''") + "'"


def _format_column(col: ColumnExpr, table_name: str, *, in_row_context: bool) -> str:
    col_part = "[" + col.column.replace("]", "]]") + "]"
    if col.table is None:
        return f"{_quote_table(table_name)}{col_part}"
    qualified = f"{_quote_table(col.table)}{col_part}"
    if in_row_context:
        return f"RELATED({qualified})"
    return qualified


def _emit_string(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def emit_dax(
    expr: SemanticExpr,
    *,
    table_name: str,
    in_row_context: bool = False,
) -> str:
    """Emit a canonical SemanticExpr as safe-subset DAX."""
    if isinstance(expr, ColumnExpr):
        return _format_column(expr, table_name, in_row_context=in_row_context)
    if isinstance(expr, MeasureRefExpr):
        return "[" + expr.name.replace("]", "]]") + "]"
    if isinstance(expr, SemanticLiteralExpr):
        val = expr.value
        if val is None:
            return "BLANK()"
        if isinstance(val, bool):
            return "TRUE()" if val else "FALSE()"
        if isinstance(val, (int, float)):
            return repr(val)
        return _emit_string(val)
    if isinstance(expr, AggExpr):
        if expr.func == "count" and expr.column is None:
            return f"COUNTROWS({_quote_table(table_name)})"
        if expr.column is None:
            raise EmitError(
                make_diagnostic(
                    "DAX_EMIT_AGG_ERROR",
                    f"Aggregation '{expr.func}' requires a column reference",
                )
            )
        col_str = _format_column(expr.column, table_name, in_row_context=False)
        return f"{_DAX_AGG_EMIT[expr.func]}({col_str})"
    if isinstance(expr, SemanticBinaryExpr):
        left = emit_dax(expr.left, table_name=table_name, in_row_context=in_row_context)
        right = emit_dax(expr.right, table_name=table_name, in_row_context=in_row_context)
        return f"({left} {_DAX_OP_EMIT[expr.op]} {right})"
    if isinstance(expr, SemanticUnaryExpr):
        inner = emit_dax(expr.operand, table_name=table_name, in_row_context=in_row_context)
        if expr.op == "neg":
            return f"(-{inner})"
        return f"NOT({inner})"
    if isinstance(expr, DivideExpr):
        num = emit_dax(expr.numerator, table_name=table_name, in_row_context=in_row_context)
        den = emit_dax(expr.denominator, table_name=table_name, in_row_context=in_row_context)
        if expr.alternate is not None:
            alt = emit_dax(expr.alternate, table_name=table_name, in_row_context=in_row_context)
            return f"DIVIDE({num}, {den}, {alt})"
        return f"DIVIDE({num}, {den})"
    if isinstance(expr, SemanticIfExpr):
        cond = emit_dax(expr.condition, table_name=table_name, in_row_context=in_row_context)
        then_s = emit_dax(expr.then_expr, table_name=table_name, in_row_context=in_row_context)
        else_s = emit_dax(expr.else_expr, table_name=table_name, in_row_context=in_row_context)
        return f"IF({cond}, {then_s}, {else_s})"
    if isinstance(expr, FilteredExpr):
        base = emit_dax(expr.expr, table_name=table_name, in_row_context=False)
        flt_args = ", ".join(
            f"KEEPFILTERS({emit_dax(flt, table_name=table_name, in_row_context=False)})"
            for flt in expr.filters
        )
        return f"CALCULATE({base}, {flt_args})"
    if isinstance(expr, SemanticIsNullExpr):
        inner = emit_dax(expr.expr, table_name=table_name, in_row_context=in_row_context)
        if expr.negated:
            return f"NOT(ISBLANK({inner}))"
        return f"ISBLANK({inner})"
    if isinstance(expr, SwitchExpr):
        parts: list[str] = ["TRUE()"]
        for case in expr.cases:
            parts.append(
                emit_dax(case.condition, table_name=table_name, in_row_context=in_row_context)
            )
            parts.append(
                emit_dax(case.result, table_name=table_name, in_row_context=in_row_context)
            )
        parts.append(emit_dax(expr.default, table_name=table_name, in_row_context=in_row_context))
        return f"SWITCH({', '.join(parts)})"
    if isinstance(expr, SemanticFuncExpr):
        fn_name = _DAX_FUNC_EMIT[expr.func]
        arg_list = ", ".join(
            emit_dax(arg, table_name=table_name, in_row_context=in_row_context) for arg in expr.args
        )
        return f"{fn_name}({arg_list})"
    raise EmitError(make_diagnostic("DAX_EMIT_ERROR", f"Unsupported SemanticExpr: {expr!r}"))
