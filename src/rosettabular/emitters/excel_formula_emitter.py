"""Excel structured-reference formula emitter for the v0.5 safe subset.

Renders canonical IR expressions back into live Excel formula text so that
``parse(emit(expr))`` is structurally identical to ``expr`` and
``emit(parse(emit(expr))) == emit(expr)`` (text idempotency).

Anything outside the safe subset raises :class:`UnsupportedSemanticsError`;
callers (e.g. the Excel project writer) fall back to static values with a
diagnostic note instead of silently emitting inaccurate formulas.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from collections.abc import Set as AbstractSet

from rosettabular.ir.diagnostics import UnsupportedSemanticsError, make_diagnostic
from rosettabular.ir.etl_ir import (
    BinaryExpr,
    BinaryOp,
    ColumnRefExpr,
    DataType,
    EtlExpr,
    EtlFuncName,
    FuncCallExpr,
    IfExpr,
    IsNullExpr,
    LiteralExpr,
    LiteralValue,
    UnaryExpr,
)
from rosettabular.ir.semantic_ir import (
    AggExpr,
    ColumnExpr,
    FilteredExpr,
    SemanticBinaryExpr,
    SemanticExpr,
    SemanticIfExpr,
    SemanticIsNullExpr,
    SemanticLiteralExpr,
    SemanticUnaryExpr,
)

# Keep in sync with parsers/excel_formula_parser.py.
EXCEL_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
EXCEL_COLUMN_NAME_RE = re.compile(r"^[A-Za-z0-9_]+(?: [A-Za-z0-9_]+)*$")

_AGG_EMIT: dict[str, str] = {
    "sum": "SUM",
    "avg": "AVERAGE",
    "min": "MIN",
    "max": "MAX",
}

_ETL_FUNC_EMIT: dict[EtlFuncName, str] = {
    "upper": "UPPER",
    "lower": "LOWER",
    "trim": "TRIM",
    "concat": "CONCATENATE",
    "year": "YEAR",
    "month": "MONTH",
    "day": "DAY",
}

# Column types where Excel COUNT (numeric-only) coincides with the IR non-null
# count semantics; other types use COUNTA.
_NUMERIC_COUNT_TYPES: frozenset[DataType] = frozenset(
    {"int64", "float64", "decimal", "date", "datetime"}
)

_OP_EMIT: dict[BinaryOp, str] = {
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
}

_CRITERION_OP_EMIT: dict[BinaryOp, str] = {
    "ne": "<>",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
}

_DEFINED_OPS: frozenset[BinaryOp] = frozenset(_OP_EMIT)
_WILDCARD_CHARS: frozenset[str] = frozenset({"*", "?", "~"})
_AMBIGUOUS_CRITERION_WORDS: frozenset[str] = frozenset(
    {
        "TRUE",
        "FALSE",
        "INF",
        "+INF",
        "-INF",
        "INFINITY",
        "+INFINITY",
        "-INFINITY",
        "NAN",
        "+NAN",
        "-NAN",
    }
)


def _is_ambiguous_criterion_str(value: str) -> bool:
    stripped = value.strip()
    if stripped.upper() in _AMBIGUOUS_CRITERION_WORDS:
        return True
    try:
        float(stripped)
        return True
    except ValueError:
        return False


def _unsupported(code: str, message: str) -> UnsupportedSemanticsError:
    return UnsupportedSemanticsError(make_diagnostic(code, message))


def _quote_string(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _emit_literal_value(value: LiteralValue) -> str:
    if value is None:
        raise _unsupported(
            "EXCEL_EMIT_UNSUPPORTED_LITERAL",
            "Blank (null) literals have no safe-subset Excel formula representation",
        )
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_LITERAL",
                f"Non-finite number {value!r} cannot be written as an Excel literal",
            )
        return repr(value)
    return _quote_string(value)


def _structured_ref(table: str, column: str) -> str:
    if not EXCEL_TABLE_NAME_RE.match(table):
        raise _unsupported(
            "EXCEL_EMIT_UNSAFE_NAME",
            f"Table name '{table}' is not a valid Excel table name for structured references",
        )
    if not EXCEL_COLUMN_NAME_RE.match(column):
        raise _unsupported(
            "EXCEL_EMIT_UNSAFE_NAME",
            f"Column name '{column}' requires escaping outside the formula safe subset",
        )
    return f"{table}[{column}]"


def _emit_sem_column_ref(
    col: ColumnExpr,
    table_name: str,
    valid_tables: AbstractSet[str] | None,
) -> str:
    table = col.table if col.table is not None else table_name
    if valid_tables is not None and table not in valid_tables:
        raise _unsupported(
            "EXCEL_EMIT_UNKNOWN_TABLE",
            f"Structured reference to table '{table}' cannot resolve: the sheet has no "
            "Excel ListObject with that name",
        )
    return _structured_ref(table, col.column)


def _emit_criterion(op: BinaryOp, value: LiteralValue) -> str:
    if value is None:
        raise _unsupported(
            "EXCEL_EMIT_UNSUPPORTED_CRITERION",
            "Blank criteria are outside the formula safe subset",
        )
    if isinstance(value, str):
        if value == "":
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_CRITERION",
                "Empty string criteria are outside the formula safe subset",
            )
        if any(ch in _WILDCARD_CHARS for ch in value):
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_CRITERION",
                f"Wildcard criterion {value!r} is outside the formula safe subset",
            )
        if op == "eq" and value[0] in "<>=":
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_CRITERION",
                f"Equality criterion {value!r} is ambiguous with operator-prefixed "
                "criteria strings and is outside the safe subset",
            )
        if _is_ambiguous_criterion_str(value):
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_CRITERION",
                f"String criterion {value!r} is ambiguous with numeric or boolean coercion "
                "in Excel and is outside the safe subset",
            )
        if op == "eq":
            return _quote_string(value)
        return _quote_string(_CRITERION_OP_EMIT[op] + value)
    if op == "eq":
        return _emit_literal_value(value)
    prefix = _CRITERION_OP_EMIT[op]
    inner = _emit_literal_value(value)
    return _quote_string(prefix + inner)


def _emit_sem_expr(
    expr: SemanticExpr,
    table_name: str,
    column_types: Mapping[str, DataType],
    valid_tables: AbstractSet[str] | None,
) -> str:
    if isinstance(expr, SemanticLiteralExpr):
        return _emit_literal_value(expr.value)
    if isinstance(expr, AggExpr):
        return _emit_agg(expr, table_name, column_types, valid_tables)
    if isinstance(expr, FilteredExpr):
        return _emit_filtered(expr, table_name, column_types, valid_tables)
    if isinstance(expr, SemanticBinaryExpr):
        if expr.op in {"and", "or"}:
            fn = "AND" if expr.op == "and" else "OR"
            left = _emit_sem_expr(expr.left, table_name, column_types, valid_tables)
            right = _emit_sem_expr(expr.right, table_name, column_types, valid_tables)
            return f"{fn}({left}, {right})"
        if expr.op not in _DEFINED_OPS:
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_OP",
                f"Logical operator '{expr.op}' has no safe-subset Excel formula form",
            )
        left = _emit_sem_expr(expr.left, table_name, column_types, valid_tables)
        right = _emit_sem_expr(expr.right, table_name, column_types, valid_tables)
        return f"({left} {_OP_EMIT[expr.op]} {right})"
    if isinstance(expr, SemanticUnaryExpr):
        inner = _emit_sem_expr(expr.operand, table_name, column_types, valid_tables)
        if expr.op == "not":
            return f"NOT({inner})"
        return f"(-{inner})"
    if isinstance(expr, SemanticIsNullExpr):
        inner = _emit_sem_expr(expr.expr, table_name, column_types, valid_tables)
        if expr.negated:
            return f"NOT(ISBLANK({inner}))"
        return f"ISBLANK({inner})"
    if isinstance(expr, SemanticIfExpr):
        condition = _emit_sem_expr(expr.condition, table_name, column_types, valid_tables)
        then_expr = _emit_sem_expr(expr.then_expr, table_name, column_types, valid_tables)
        else_expr = _emit_sem_expr(expr.else_expr, table_name, column_types, valid_tables)
        return f"IF({condition}, {then_expr}, {else_expr})"
    raise _unsupported(
        "EXCEL_EMIT_UNSUPPORTED_EXPR",
        f"Semantic expression kind '{expr.kind}' cannot be represented as an Excel formula "
        "in the safe subset",
    )


def _emit_agg(
    expr: AggExpr,
    table_name: str,
    column_types: Mapping[str, DataType],
    valid_tables: AbstractSet[str] | None,
) -> str:
    if expr.column is None:
        raise _unsupported(
            "EXCEL_EMIT_UNSUPPORTED_AGG",
            f"Aggregation '{expr.func}' without a column (e.g. COUNTROWS) has no safe-subset "
            "Excel formula form",
        )
    col_str = _emit_sem_column_ref(expr.column, table_name, valid_tables)
    if expr.func == "count":
        if expr.column.table is None or expr.column.table == table_name:
            dtype = column_types.get(expr.column.column)
        else:
            dtype = None
        func = "COUNT" if dtype in _NUMERIC_COUNT_TYPES else "COUNTA"
    elif expr.func in _AGG_EMIT:
        func = _AGG_EMIT[expr.func]
    else:
        raise _unsupported(
            "EXCEL_EMIT_UNSUPPORTED_AGG",
            f"Aggregation '{expr.func}' has no safe-subset Excel formula form",
        )
    return f"{func}({col_str})"


def _emit_filtered(
    expr: FilteredExpr,
    table_name: str,
    column_types: Mapping[str, DataType],
    valid_tables: AbstractSet[str] | None,
) -> str:
    base = expr.expr
    if not isinstance(base, AggExpr):
        raise _unsupported(
            "EXCEL_EMIT_UNSUPPORTED_FILTER",
            "Only filtered aggregations map to SUMIFS/COUNTIFS in the safe subset",
        )
    pairs: list[str] = []
    for flt in expr.filters:
        if not isinstance(flt, SemanticBinaryExpr):
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_FILTER",
                "SUMIFS/COUNTIFS filters must be simple column-to-literal comparisons",
            )
        if flt.op != "eq" and flt.op not in _CRITERION_OP_EMIT:
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_FILTER",
                f"Filter operator '{flt.op}' cannot be expressed as SUMIFS/COUNTIFS criteria",
            )
        if not isinstance(flt.left, ColumnExpr):
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_FILTER",
                "SUMIFS/COUNTIFS filters must be simple column-to-literal comparisons",
            )
        if flt.left.table is not None and flt.left.table != table_name:
            raise _unsupported(
                "EXCEL_EMIT_CROSS_TABLE_FILTER",
                f"SUMIFS/COUNTIFS filter references table '{flt.left.table}' instead of "
                f"owning table '{table_name}'; cross-table filters are outside the safe subset",
            )
        right_val: LiteralValue
        if isinstance(flt.right, SemanticLiteralExpr):
            right_val = flt.right.value
        elif (
            isinstance(flt.right, SemanticUnaryExpr)
            and flt.right.op == "neg"
            and isinstance(flt.right.operand, SemanticLiteralExpr)
            and isinstance(flt.right.operand.value, (int, float))
            and not isinstance(flt.right.operand.value, bool)
        ):
            right_val = -flt.right.operand.value
        else:
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_FILTER",
                "SUMIFS/COUNTIFS filters must be simple column-to-literal comparisons",
            )
        range_str = _emit_sem_column_ref(flt.left, table_name, valid_tables)
        criterion = _emit_criterion(flt.op, right_val)
        pairs.append(f"{range_str}, {criterion}")
    if not pairs:
        raise _unsupported(
            "EXCEL_EMIT_UNSUPPORTED_FILTER",
            "Filtered expression without filters cannot be emitted as SUMIFS/COUNTIFS",
        )
    joined = ", ".join(pairs)
    if base.func == "sum" and base.column is not None:
        if base.column.table is not None and base.column.table != table_name:
            raise _unsupported(
                "EXCEL_EMIT_CROSS_TABLE_FILTER",
                f"SUMIFS sum range references table '{base.column.table}' instead of "
                f"owning table '{table_name}'; cross-table filters are outside the safe subset",
            )
        sum_str = _emit_sem_column_ref(base.column, table_name, valid_tables)
        return f"SUMIFS({sum_str}, {joined})"
    if base.func == "avg" and base.column is not None:
        if base.column.table is not None and base.column.table != table_name:
            raise _unsupported(
                "EXCEL_EMIT_CROSS_TABLE_FILTER",
                f"AVERAGEIFS average range references table '{base.column.table}' instead of "
                f"owning table '{table_name}'; cross-table filters are outside the safe subset",
            )
        avg_str = _emit_sem_column_ref(base.column, table_name, valid_tables)
        return f"AVERAGEIFS({avg_str}, {joined})"
    if base.func == "count" and base.column is None:
        return f"COUNTIFS({joined})"
    raise _unsupported(
        "EXCEL_EMIT_UNSUPPORTED_FILTER",
        f"Filtered aggregation '{base.func}' has no safe-subset Excel formula form "
        "(only SUMIFS, AVERAGEIFS, and COUNTIFS are supported)",
    )


def emit_excel_aggregate_formula(
    expr: SemanticExpr,
    *,
    table_name: str,
    column_types: Mapping[str, DataType] | None = None,
    valid_tables: AbstractSet[str] | None = None,
) -> str:
    """Emit a SemanticExpr as a live Excel aggregate formula (leading ``=`` included).

    Raises :class:`UnsupportedSemanticsError` when the expression is outside the
    formula safe subset; callers should fall back to static values then.
    """
    body = _emit_sem_expr(expr, table_name, column_types or {}, valid_tables)
    return f"={body}"


def _emit_etl_expr(expr: EtlExpr, table_name: str) -> str:
    if isinstance(expr, ColumnRefExpr):
        if not EXCEL_COLUMN_NAME_RE.match(expr.name):
            raise _unsupported(
                "EXCEL_EMIT_UNSAFE_NAME",
                f"Column name '{expr.name}' requires escaping outside the formula safe subset",
            )
        # Fully-qualified this-row form: accepted by both Excel and LibreOffice
        # (the [@Column] shorthand is not understood by LibreOffice).
        return f"{table_name}[[#This Row],[{expr.name}]]"
    if isinstance(expr, LiteralExpr):
        return _emit_literal_value(expr.value)
    if isinstance(expr, BinaryExpr):
        if expr.op in {"and", "or"}:
            fn = "AND" if expr.op == "and" else "OR"
            left = _emit_etl_expr(expr.left, table_name)
            right = _emit_etl_expr(expr.right, table_name)
            return f"{fn}({left}, {right})"
        if expr.op not in _DEFINED_OPS:
            raise _unsupported(
                "EXCEL_EMIT_UNSUPPORTED_OP",
                f"Logical operator '{expr.op}' has no safe-subset Excel formula form",
            )
        left = _emit_etl_expr(expr.left, table_name)
        right = _emit_etl_expr(expr.right, table_name)
        return f"({left} {_OP_EMIT[expr.op]} {right})"
    if isinstance(expr, UnaryExpr):
        inner = _emit_etl_expr(expr.operand, table_name)
        if expr.op == "not":
            return f"NOT({inner})"
        return f"(-{inner})"
    if isinstance(expr, IsNullExpr):
        inner = _emit_etl_expr(expr.expr, table_name)
        if expr.negated:
            return f"NOT(ISBLANK({inner}))"
        return f"ISBLANK({inner})"
    if isinstance(expr, IfExpr):
        condition = _emit_etl_expr(expr.condition, table_name)
        then_expr = _emit_etl_expr(expr.then_expr, table_name)
        else_expr = _emit_etl_expr(expr.else_expr, table_name)
        return f"IF({condition}, {then_expr}, {else_expr})"
    if isinstance(expr, FuncCallExpr):
        fn = _ETL_FUNC_EMIT[expr.func]
        if expr.func == "concat":
            if not expr.args:
                raise _unsupported(
                    "EXCEL_EMIT_INVALID_ARITY",
                    "CONCATENATE requires at least 1 argument, got 0",
                )
        elif len(expr.args) != 1:
            raise _unsupported(
                "EXCEL_EMIT_INVALID_ARITY",
                f"{fn} requires exactly 1 argument, got {len(expr.args)}",
            )
        args_str = ", ".join(_emit_etl_expr(arg, table_name) for arg in expr.args)
        return f"{fn}({args_str})"
    raise _unsupported(
        "EXCEL_EMIT_UNSUPPORTED_EXPR",
        f"ETL expression kind '{expr.kind}' cannot be represented as an Excel formula "
        "in the safe subset",
    )


def emit_excel_row_formula(expr: EtlExpr, *, table_name: str) -> str:
    """Emit an EtlExpr as a live this-row calculated-column formula (leading ``=`` included).

    Raises :class:`UnsupportedSemanticsError` when the expression is outside the
    formula safe subset; callers should skip the column with a diagnostic then.
    """
    if not EXCEL_TABLE_NAME_RE.match(table_name):
        raise _unsupported(
            "EXCEL_EMIT_UNSAFE_NAME",
            f"Table name '{table_name}' is not a valid Excel table name for structured references",
        )
    return f"={_emit_etl_expr(expr, table_name)}"
