"""Excel structured-reference formula parser for the v0.5 safe subset.

Parses live Excel formulas found in ``.xlsx`` workbooks into the EXISTING
canonical expression types:

- Aggregate context (e.g. a ``Summary`` sheet cell such as ``=SUM(sales[amount])``)
  maps onto ``SemanticIR`` expressions (``AggExpr`` / ``FilteredExpr`` / ...),
  the same shapes DAX measures use.
- This-row context (e.g. a calculated column such as ``=IF([@amount]>=100,"High","Low")``)
  maps onto ``EtlIR`` expressions (``ColumnRefExpr`` / ``IfExpr`` / ...), the same
  shapes ``AddColumnStep`` uses.

Anything outside the safe subset raises :class:`ParseError` or
:class:`UnsupportedSemanticsError` carrying a diagnostic whose ``source`` is the
cell address (e.g. ``"Summary!C2"``); nothing is silently mis-translated.
"""

from __future__ import annotations

import math
import re
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Generic, TypeVar

from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError, make_diagnostic
from rosettabular.ir.etl_ir import (
    BinaryExpr,
    BinaryOp,
    ColumnRefExpr,
    EtlExpr,
    EtlFuncName,
    FuncCallExpr,
    IfExpr,
    IsNullExpr,
    LiteralExpr,
    LiteralValue,
    UnaryExpr,
    UnaryOp,
)
from rosettabular.ir.semantic_ir import (
    AggExpr,
    ColumnExpr,
    FilteredExpr,
    SemanticAggFunc,
    SemanticBinaryExpr,
    SemanticExpr,
    SemanticIfExpr,
    SemanticIsNullExpr,
    SemanticLiteralExpr,
    SemanticUnaryExpr,
)

# Keep in sync with emitters/excel_formula_emitter.py.
EXCEL_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
EXCEL_COLUMN_NAME_RE = re.compile(r"^[A-Za-z0-9_]+(?: [A-Za-z0-9_]+)*$")

_SIMPLE_AGGS: dict[str, SemanticAggFunc] = {
    "SUM": "sum",
    "AVERAGE": "avg",
    "MIN": "min",
    "MAX": "max",
    "COUNT": "count",
    "COUNTA": "count",
}

_COMPARISON_OPS: dict[str, BinaryOp] = {
    "=": "eq",
    "<>": "ne",
    "<": "lt",
    "<=": "le",
    ">": "gt",
    ">=": "ge",
}

_CRITERION_PREFIXES: tuple[tuple[str, BinaryOp], ...] = (
    ("<>", "ne"),
    ("<=", "le"),
    (">=", "ge"),
    ("<", "lt"),
    (">", "gt"),
    ("=", "eq"),
)

_STRICT_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_STRICT_FLOAT_RE = re.compile(
    r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$|^[+-]?[0-9]+[eE][+-]?[0-9]+$"
)
_WILDCARD_CHARS: frozenset[str] = frozenset({"*", "?", "~"})
_MAX_EXPR_DEPTH = 80
_ROW_SCALAR_FUNCS: dict[str, EtlFuncName] = {
    "UPPER": "upper",
    "LOWER": "lower",
    "TRIM": "trim",
    "CONCATENATE": "concat",
    "YEAR": "year",
    "MONTH": "month",
    "DAY": "day",
}

ExprT = TypeVar("ExprT")


@dataclass(frozen=True)
class _Token:
    kind: str  # IDENT, NUMBER, STRING, STRUCT, OP, EOF
    value: str
    line: int
    column: int
    table: str | None = None  # preceding table name for STRUCT tokens


@dataclass(frozen=True)
class _StructRef:
    table: str | None
    column: str
    this_row: bool


def _tokenize(source: str, source_name: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(source)
    line = 1
    col = 1
    if source.startswith("="):
        i = 1
        col = 2

    def fail(code: str, message: str, ln: int, cl: int) -> ParseError:
        return ParseError(make_diagnostic(code, message, source=source_name, line=ln, column=cl))

    def scan_bracket(start: int, ln: int, cl: int) -> tuple[str, int, int, int]:
        """Scan a balanced [...] block starting at ``start``; return inner text and new pos."""
        depth = 0
        j = start
        cur_line = ln
        cur_col = cl
        while j < n:
            c = source[j]
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    return (source[start + 1 : j], j + 1, cur_line, cur_col + 1)
            if c == "\n":
                cur_line += 1
                cur_col = 1
            else:
                cur_col += 1
            j += 1
        raise fail(
            "EXCEL_FORMULA_UNTERMINATED_STRUCT",
            "Unterminated structured reference [...]",
            ln,
            cl,
        )

    while i < n:
        ch = source[i]
        if ch in " \t\r":
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue
        if ch == '"':
            start_ln, start_cl = line, col
            i += 1
            col += 1
            chars: list[str] = []
            while i < n:
                c = source[i]
                if c == '"':
                    if i + 1 < n and source[i + 1] == '"':
                        chars.append('"')
                        i += 2
                        col += 2
                        continue
                    i += 1
                    col += 1
                    tokens.append(_Token("STRING", "".join(chars), start_ln, start_cl))
                    break
                if c == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                chars.append(c)
                i += 1
            else:
                raise fail(
                    "EXCEL_FORMULA_UNTERMINATED_STRING",
                    "Unterminated string literal",
                    start_ln,
                    start_cl,
                )
            continue
        if ch == "[":
            start_ln, start_cl = line, col
            content, ni, nl, nc = scan_bracket(i, line, col)
            tokens.append(_Token("STRUCT", content, start_ln, start_cl))
            i, line, col = ni, nl, nc
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start_ln, start_cl = line, col
            start = i
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            if i < n and source[i] == ".":
                i += 1
                col += 1
                while i < n and source[i].isdigit():
                    i += 1
                    col += 1
            if i < n and source[i] in "eE":
                j = i + 1
                if j < n and source[j] in "+-":
                    j += 1
                if j < n and source[j].isdigit():
                    while j < n and source[j].isdigit():
                        j += 1
                    col += j - i
                    i = j
            tokens.append(_Token("NUMBER", source[start:i], start_ln, start_cl))
            continue
        if ch.isalpha() or ch == "_":
            start_ln, start_cl = line, col
            start = i
            while i < n and (source[i].isalnum() or source[i] in "_."):
                i += 1
                col += 1
            ident = source[start:i]
            if i < n and source[i] == "[":
                content, ni, nl, nc = scan_bracket(i, line, col)
                tokens.append(_Token("STRUCT", content, start_ln, start_cl, table=ident))
                i, line, col = ni, nl, nc
            else:
                tokens.append(_Token("IDENT", ident, start_ln, start_cl))
            continue
        two = source[i : i + 2]
        if two in {"<>", "<=", ">="}:
            tokens.append(_Token("OP", two, line, col))
            i += 2
            col += 2
            continue
        if ch in "(),+-*/=<>":
            tokens.append(_Token("OP", ch, line, col))
            i += 1
            col += 1
            continue
        raise fail(
            "EXCEL_FORMULA_UNEXPECTED_CHAR",
            f"Unexpected character {ch!r} in Excel formula",
            line,
            col,
        )

    tokens.append(_Token("EOF", "", line, col))
    return tokens


def _split_top_level(content: str) -> list[str]:
    """Split structured-reference content on top-level commas (bracket-depth aware)."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for c in content:
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(c)
    parts.append("".join(current))
    return parts


def _unwrap_bracket(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped[1:-1]
    return stripped


def _parse_number_literal(token: _Token, source_name: str) -> int | float:
    if "." in token.value or "e" in token.value.lower():
        fval = float(token.value)
        if not math.isfinite(fval):
            raise ParseError(
                make_diagnostic(
                    "EXCEL_FORMULA_NON_FINITE_NUMBER",
                    f"Non-finite floating-point literal: {token.value!r}",
                    source=source_name,
                    line=token.line,
                    column=token.column,
                )
            )
        return fval
    try:
        return int(token.value)
    except ValueError as exc:
        raise ParseError(
            make_diagnostic(
                "EXCEL_FORMULA_INVALID_NUMBER",
                f"Invalid integer literal: {exc}",
                source=source_name,
                line=token.line,
                column=token.column,
            )
        ) from exc


def _parse_struct_ref(token: _Token, source_name: str) -> _StructRef:
    """Interpret a STRUCT token body as a safe-subset structured reference."""

    def unsupported(code: str, message: str) -> UnsupportedSemanticsError:
        return UnsupportedSemanticsError(
            make_diagnostic(code, message, source=source_name, line=token.line, column=token.column)
        )

    def bad(message: str) -> ParseError:
        return ParseError(
            make_diagnostic(
                "EXCEL_FORMULA_BAD_STRUCT",
                message,
                source=source_name,
                line=token.line,
                column=token.column,
            )
        )

    items = [item.strip() for item in _split_top_level(token.value)]
    this_row = False
    column = ""
    if len(items) == 1:
        item = items[0]
        if item.startswith("@"):
            this_row = True
            column = _unwrap_bracket(item[1:])
        elif item.startswith("#"):
            raise unsupported(
                "EXCEL_FORMULA_UNSUPPORTED_ITEM",
                f"Structured reference item '{item}' is outside the safe subset",
            )
        elif item.startswith("[") and item.endswith("]"):
            inner = item[1:-1].strip()
            if inner.startswith("@"):
                this_row = True
                column = _unwrap_bracket(inner[1:])
            elif inner.startswith("#"):
                raise unsupported(
                    "EXCEL_FORMULA_UNSUPPORTED_ITEM",
                    f"Structured reference item '{inner}' is outside the safe subset",
                )
            else:
                column = inner
        else:
            column = item
    elif len(items) == 2:
        specifier = items[0]
        if not (specifier.startswith("[") and specifier.endswith("]")):
            raise bad(f"Malformed structured reference '{token.value}'")
        spec_inner = specifier[1:-1].strip()
        if spec_inner != "#This Row":
            raise unsupported(
                "EXCEL_FORMULA_UNSUPPORTED_ITEM",
                f"Structured reference item '{spec_inner}' is outside the safe subset; "
                "only [#This Row] is supported",
            )
        column_item = items[1]
        if column_item.startswith("[") and column_item.endswith("]"):
            column = column_item[1:-1]
        else:
            column = column_item
        this_row = True
    else:
        raise bad(f"Malformed structured reference '{token.value}'")

    column = column.strip()
    if not column:
        raise bad(f"Empty column name in structured reference '{token.value}'")
    if not EXCEL_COLUMN_NAME_RE.match(column):
        raise unsupported(
            "EXCEL_FORMULA_UNSAFE_NAME",
            f"Column name '{column}' requires escaping outside the safe subset",
        )
    table = token.table
    if table is not None and not EXCEL_TABLE_NAME_RE.match(table):
        raise unsupported(
            "EXCEL_FORMULA_UNSAFE_NAME",
            f"Table name '{table}' is outside the safe subset",
        )
    return _StructRef(table=table, column=column, this_row=this_row)


def _coerce_criterion_operand(text: str, token: _Token, source_name: str) -> LiteralValue:
    """Coerce the operand part of a criteria string (``">=100"`` -> ``100``)."""
    if text == "":
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "EXCEL_FORMULA_UNSUPPORTED_CRITERION",
                "Empty criteria operand is outside the safe subset",
                source=source_name,
                line=token.line,
                column=token.column,
            )
        )
    if any(ch in _WILDCARD_CHARS for ch in text):
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "EXCEL_FORMULA_UNSUPPORTED_CRITERION",
                f"Wildcard criterion {text!r} is outside the safe subset",
                source=source_name,
                line=token.line,
                column=token.column,
            )
        )
    upper = text.upper()
    if upper == "TRUE":
        return True
    if upper == "FALSE":
        return False
    if _STRICT_INT_RE.match(text):
        try:
            return int(text)
        except ValueError as exc:
            raise ParseError(
                make_diagnostic(
                    "EXCEL_FORMULA_INVALID_NUMBER",
                    f"Invalid integer literal in criterion: {exc}",
                    source=source_name,
                    line=token.line,
                    column=token.column,
                )
            ) from exc
    if _STRICT_FLOAT_RE.match(text):
        fval = float(text)
        if not math.isfinite(fval):
            raise ParseError(
                make_diagnostic(
                    "EXCEL_FORMULA_NON_FINITE_NUMBER",
                    f"Non-finite floating-point literal in criterion: {text!r}",
                    source=source_name,
                    line=token.line,
                    column=token.column,
                )
            )
        return fval
    return text


def _parse_criterion(token: _Token, source_name: str) -> tuple[BinaryOp, LiteralValue]:
    """Parse a SUMIFS/COUNTIFS criterion token into (operator, operand)."""
    if token.kind == "NUMBER":
        return ("eq", _parse_number_literal(token, source_name))
    if token.kind == "STRING":
        text = token.value
        if any(ch in _WILDCARD_CHARS for ch in text):
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "EXCEL_FORMULA_UNSUPPORTED_CRITERION",
                    f"Wildcard criterion {text!r} is outside the safe subset",
                    source=source_name,
                    line=token.line,
                    column=token.column,
                )
            )
        for prefix, op in _CRITERION_PREFIXES:
            if text.startswith(prefix):
                return (op, _coerce_criterion_operand(text[len(prefix) :], token, source_name))
        if text == "":
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "EXCEL_FORMULA_UNSUPPORTED_CRITERION",
                    "Empty criteria string is outside the safe subset",
                    source=source_name,
                    line=token.line,
                    column=token.column,
                )
            )
        return ("eq", text)
    if token.kind == "IDENT" and token.value.upper() in {"TRUE", "FALSE"}:
        return ("eq", token.value.upper() == "TRUE")
    raise UnsupportedSemanticsError(
        make_diagnostic(
            "EXCEL_FORMULA_UNSUPPORTED_CRITERION",
            f"Unsupported criteria value {token.value!r}; only literals and "
            "operator-prefixed strings are in the safe subset",
            source=source_name,
            line=token.line,
            column=token.column,
        )
    )


class _BaseFormulaParser(Generic[ExprT]):
    """Shared recursive-descent precedence chain for both formula contexts."""

    def __init__(
        self,
        tokens: list[_Token],
        *,
        source_name: str,
        table_name: str | None,
    ) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source_name = source_name
        self._table_name = table_name
        self._expr_depth = 0

    def _enter_expr(self) -> None:
        self._expr_depth += 1
        if self._expr_depth > _MAX_EXPR_DEPTH:
            tok = self._peek()
            raise ParseError(
                make_diagnostic(
                    "EXCEL_FORMULA_EXPRESSION_TOO_DEEP",
                    f"Formula nesting exceeds maximum depth of {_MAX_EXPR_DEPTH}",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )

    def _exit_expr(self) -> None:
        self._expr_depth -= 1

    # -- node construction (implemented by context subclasses) -----------------

    def _literal(self, value: LiteralValue) -> ExprT:
        raise NotImplementedError

    def _binary(self, op: BinaryOp, left: ExprT, right: ExprT) -> ExprT:
        raise NotImplementedError

    def _unary(self, op: UnaryOp, operand: ExprT) -> ExprT:
        raise NotImplementedError

    def _if_expr(self, condition: ExprT, then_expr: ExprT, else_expr: ExprT) -> ExprT:
        raise NotImplementedError

    def _is_null(self, expr: ExprT, *, negated: bool = False) -> ExprT:
        raise NotImplementedError

    def _logical_not(self, operand: ExprT) -> ExprT:
        raise NotImplementedError

    def _parse_primary(self) -> ExprT:
        raise NotImplementedError

    # -- token helpers ----------------------------------------------------------

    def _peek(self, offset: int = 0) -> _Token:
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def _advance(self) -> _Token:
        tok = self._peek()
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def _expect(self, kind: str, value: str | None = None) -> _Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{value!r}" if value is not None else kind
            raise ParseError(
                make_diagnostic(
                    "EXCEL_FORMULA_SYNTAX_ERROR",
                    f"Expected {expected}, got {tok.value!r} ({tok.kind})",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        return self._advance()

    def _match_op(self, op: str) -> bool:
        tok = self._peek()
        if tok.kind == "OP" and tok.value == op:
            self._advance()
            return True
        return False

    def _syntax_error(self, message: str, tok: _Token) -> ParseError:
        return ParseError(
            make_diagnostic(
                "EXCEL_FORMULA_SYNTAX_ERROR",
                message,
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _unsupported(self, code: str, message: str, tok: _Token) -> UnsupportedSemanticsError:
        return UnsupportedSemanticsError(
            make_diagnostic(
                code,
                message,
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _invalid_arity(self, message: str, tok: _Token) -> ParseError:
        return ParseError(
            make_diagnostic(
                "EXCEL_FORMULA_INVALID_ARITY",
                message,
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _parse_call_args(self) -> list[ExprT]:
        args: list[ExprT] = []
        if not (self._peek().kind == "OP" and self._peek().value == ")"):
            args.append(self._parse_comparison())
            while self._match_op(","):
                args.append(self._parse_comparison())
        self._expect("OP", ")")
        return args

    def _parse_common_call(self, func: str, name_tok: _Token) -> ExprT | None:
        if func == "IF":
            args = self._parse_call_args()
            if len(args) not in {2, 3}:
                raise self._invalid_arity(
                    f"IF requires 2 or 3 arguments, got {len(args)}",
                    name_tok,
                )
            else_expr = args[2] if len(args) == 3 else self._literal(False)
            return self._if_expr(args[0], args[1], else_expr)
        if func in {"AND", "OR"}:
            args = self._parse_call_args()
            if len(args) < 2:
                raise self._invalid_arity(
                    f"{func} requires at least 2 arguments, got {len(args)}",
                    name_tok,
                )
            op: BinaryOp = "and" if func == "AND" else "or"
            acc = args[0]
            for extra in args[1:]:
                acc = self._binary(op, acc, extra)
            return acc
        if func == "NOT":
            args = self._parse_call_args()
            if len(args) != 1:
                raise self._invalid_arity(
                    f"NOT requires exactly 1 argument, got {len(args)}",
                    name_tok,
                )
            return self._logical_not(args[0])
        if func == "ISBLANK":
            args = self._parse_call_args()
            if len(args) != 1:
                raise self._invalid_arity(
                    f"ISBLANK requires exactly 1 argument, got {len(args)}",
                    name_tok,
                )
            return self._is_null(args[0], negated=False)
        return None

    # -- grammar ----------------------------------------------------------------

    def parse(self) -> ExprT:
        expr = self._parse_comparison()
        if self._peek().kind != "EOF":
            tok = self._peek()
            raise self._syntax_error(f"Unexpected trailing token {tok.value!r}", tok)
        return expr

    def _parse_comparison(self) -> ExprT:
        self._enter_expr()
        try:
            left = self._parse_additive()
            tok = self._peek()
            if tok.kind == "OP" and tok.value in _COMPARISON_OPS:
                self._advance()
                right = self._parse_additive()
                return self._binary(_COMPARISON_OPS[tok.value], left, right)
            return left
        finally:
            self._exit_expr()

    def _parse_additive(self) -> ExprT:
        left = self._parse_multiplicative()
        while True:
            tok = self._peek()
            if tok.kind == "OP" and tok.value in {"+", "-"}:
                self._advance()
                right = self._parse_multiplicative()
                op: BinaryOp = "add" if tok.value == "+" else "sub"
                left = self._binary(op, left, right)
            else:
                break
        return left

    def _parse_multiplicative(self) -> ExprT:
        left = self._parse_unary()
        while True:
            tok = self._peek()
            if tok.kind == "OP" and tok.value in {"*", "/"}:
                self._advance()
                right = self._parse_unary()
                op: BinaryOp = "mul" if tok.value == "*" else "div"
                left = self._binary(op, left, right)
            else:
                break
        return left

    def _parse_unary(self) -> ExprT:
        if self._match_op("-"):
            self._enter_expr()
            try:
                return self._unary("neg", self._parse_unary())
            finally:
                self._exit_expr()
        return self._parse_primary()

    def _parse_paren(self) -> ExprT:
        self._expect("OP", "(")
        expr = self._parse_comparison()
        self._expect("OP", ")")
        return expr

    def _parse_number(self, tok: _Token) -> ExprT:
        self._advance()
        return self._literal(_parse_number_literal(tok, self._source_name))


class _AggregateFormulaParser(_BaseFormulaParser[SemanticExpr]):
    """Parses Summary-style aggregate formulas into SemanticIR expressions."""

    def _literal(self, value: LiteralValue) -> SemanticExpr:
        return SemanticLiteralExpr(kind="literal", value=value)

    def _binary(self, op: BinaryOp, left: SemanticExpr, right: SemanticExpr) -> SemanticExpr:
        return SemanticBinaryExpr(kind="binary", op=op, left=left, right=right)

    def _unary(self, op: UnaryOp, operand: SemanticExpr) -> SemanticExpr:
        return SemanticUnaryExpr(kind="unary", op=op, operand=operand)

    def _if_expr(
        self, condition: SemanticExpr, then_expr: SemanticExpr, else_expr: SemanticExpr
    ) -> SemanticExpr:
        return SemanticIfExpr(
            kind="if", condition=condition, then_expr=then_expr, else_expr=else_expr
        )

    def _is_null(self, expr: SemanticExpr, *, negated: bool = False) -> SemanticExpr:
        return SemanticIsNullExpr(kind="is_null", expr=expr, negated=negated)

    def _logical_not(self, operand: SemanticExpr) -> SemanticExpr:
        if isinstance(operand, SemanticIsNullExpr):
            return SemanticIsNullExpr(
                kind="is_null", expr=operand.expr, negated=not operand.negated
            )
        return SemanticUnaryExpr(kind="unary", op="not", operand=operand)

    def _normalize_column(self, ref: _StructRef, tok: _Token) -> ColumnExpr:
        if ref.this_row:
            raise self._unsupported(
                "EXCEL_FORMULA_THIS_ROW_OUT_OF_CONTEXT",
                "This-row structured references are only valid inside calculated columns",
                tok,
            )
        if ref.table is None:
            raise self._unsupported(
                "EXCEL_FORMULA_EXPECTED_TABLE",
                "Aggregate formulas require a table-qualified reference like Table[Column]",
                tok,
            )
        table = None if ref.table == self._table_name else ref.table
        return ColumnExpr(kind="column", column=ref.column, table=table)

    def _expect_column_arg(self, func: str, func_tok: _Token) -> ColumnExpr:
        tok = self._peek()
        if tok.kind != "STRUCT":
            raise self._unsupported(
                "EXCEL_FORMULA_EXPECTED_COLUMN",
                f"{func}(...) requires a direct structured reference like Table[Column]",
                func_tok,
            )
        self._advance()
        return self._normalize_column(_parse_struct_ref(tok, self._source_name), tok)

    def _parse_primary(self) -> SemanticExpr:
        tok = self._peek()
        if tok.kind == "OP" and tok.value == "(":
            return self._parse_paren()
        if tok.kind == "NUMBER":
            return self._parse_number(tok)
        if tok.kind == "STRING":
            self._advance()
            return self._literal(tok.value)
        if tok.kind == "STRUCT":
            raise self._unsupported(
                "EXCEL_FORMULA_IMPLICIT_INTERSECTION",
                f"Bare column reference '{tok.value}' in a scalar formula relies on implicit "
                "intersection, which is outside the safe subset; wrap it in an aggregate "
                "function such as SUM(...)",
                tok,
            )
        if tok.kind == "IDENT":
            upper = tok.value.upper()
            if upper in {"TRUE", "FALSE"} and not (
                self._peek(1).kind == "OP" and self._peek(1).value == "("
            ):
                self._advance()
                return self._literal(upper == "TRUE")
            if self._peek(1).kind == "OP" and self._peek(1).value == "(":
                return self._parse_call()
            raise self._unsupported(
                "EXCEL_FORMULA_UNSUPPORTED_IDENT",
                f"Unsupported identifier '{tok.value}' in Excel formula",
                tok,
            )
        raise self._syntax_error(f"Unexpected token {tok.value!r} ({tok.kind})", tok)

    def _parse_call(self) -> SemanticExpr:
        name_tok = self._advance()
        func = name_tok.value.upper()
        self._expect("OP", "(")

        if func in _SIMPLE_AGGS:
            col_expr = self._expect_column_arg(func, name_tok)
            self._expect("OP", ")")
            return AggExpr(kind="agg", func=_SIMPLE_AGGS[func], column=col_expr)

        if func == "SUMIFS":
            sum_tok = self._peek()
            sum_col = self._expect_column_arg(func, name_tok)
            expected_table = self._check_same_table(sum_col, None, sum_tok, func)
            self._expect("OP", ",")
            filters = self._parse_criteria_pairs(func, name_tok, expected_table=expected_table)
            self._expect("OP", ")")
            return FilteredExpr(
                kind="filtered",
                expr=AggExpr(kind="agg", func="sum", column=sum_col),
                filters=tuple(filters),
            )

        if func == "COUNTIFS":
            filters = self._parse_criteria_pairs(func, name_tok, expected_table=None)
            self._expect("OP", ")")
            return FilteredExpr(
                kind="filtered",
                expr=AggExpr(kind="agg", func="count", column=None),
                filters=tuple(filters),
            )

        if func == "AVERAGEIFS":
            avg_tok = self._peek()
            avg_col = self._expect_column_arg(func, name_tok)
            expected_table = self._check_same_table(avg_col, None, avg_tok, func)
            self._expect("OP", ",")
            filters = self._parse_criteria_pairs(func, name_tok, expected_table=expected_table)
            self._expect("OP", ")")
            return FilteredExpr(
                kind="filtered",
                expr=AggExpr(kind="agg", func="avg", column=avg_col),
                filters=tuple(filters),
            )

        common = self._parse_common_call(func, name_tok)
        if common is not None:
            return common

        raise self._unsupported(
            "EXCEL_FORMULA_UNSUPPORTED_FUNCTION",
            f"Unsupported Excel function '{name_tok.value}' is outside the formula safe subset",
            name_tok,
        )

    def _check_same_table(
        self,
        col: ColumnExpr,
        expected_table: str | None,
        tok: _Token,
        func: str,
    ) -> str | None:
        if self._table_name is not None:
            if col.table is not None:
                raise self._unsupported(
                    "EXCEL_FORMULA_CROSS_TABLE_FILTER",
                    f"{func}(...) references table '{col.table}' instead of owning table "
                    f"'{self._table_name}'; cross-table filters are outside the safe subset",
                    tok,
                )
            return self._table_name
        if expected_table is not None and col.table != expected_table:
            raise self._unsupported(
                "EXCEL_FORMULA_CROSS_TABLE_FILTER",
                f"{func}(...) cannot combine columns from different tables "
                f"('{expected_table}' and '{col.table}')",
                tok,
            )
        return col.table

    def _parse_criteria_pairs(
        self,
        func: str,
        func_tok: _Token,
        *,
        expected_table: str | None = None,
    ) -> list[SemanticExpr]:
        filters: list[SemanticExpr] = []
        current_table = expected_table
        while True:
            range_tok = self._peek()
            if range_tok.kind != "STRUCT":
                raise self._unsupported(
                    "EXCEL_FORMULA_EXPECTED_COLUMN",
                    f"{func}(...) criteria ranges must be structured references like Table[Column]",
                    func_tok,
                )
            self._advance()
            criteria_col = self._normalize_column(
                _parse_struct_ref(range_tok, self._source_name), range_tok
            )
            current_table = self._check_same_table(criteria_col, current_table, range_tok, func)
            self._expect("OP", ",")
            if self._peek().kind == "OP" and self._peek().value == "-":
                minus_tok = self._advance()
                num_tok = self._peek()
                if num_tok.kind != "NUMBER":
                    raise self._unsupported(
                        "EXCEL_FORMULA_UNSUPPORTED_CRITERION",
                        f"Unsupported criteria value after '-': {num_tok.value!r}",
                        minus_tok,
                    )
                self._advance()
                op: BinaryOp = "eq"
                operand: LiteralValue = -_parse_number_literal(num_tok, self._source_name)
            else:
                crit_tok = self._peek()
                op, operand = _parse_criterion(crit_tok, self._source_name)
                self._advance()
            filters.append(
                SemanticBinaryExpr(
                    kind="binary",
                    op=op,
                    left=criteria_col,
                    right=SemanticLiteralExpr(kind="literal", value=operand),
                )
            )
            if not self._match_op(","):
                break
        return filters


class _RowFormulaParser(_BaseFormulaParser[EtlExpr]):
    """Parses this-row calculated-column formulas into EtlIR expressions."""

    def __init__(
        self,
        tokens: list[_Token],
        *,
        source_name: str,
        table_name: str | None,
        known_columns: AbstractSet[str],
    ) -> None:
        super().__init__(tokens, source_name=source_name, table_name=table_name)
        self._known_columns = known_columns

    def _literal(self, value: LiteralValue) -> EtlExpr:
        return LiteralExpr(kind="literal", value=value)

    def _binary(self, op: BinaryOp, left: EtlExpr, right: EtlExpr) -> EtlExpr:
        return BinaryExpr(kind="binary", op=op, left=left, right=right)

    def _unary(self, op: UnaryOp, operand: EtlExpr) -> EtlExpr:
        return UnaryExpr(kind="unary", op=op, operand=operand)

    def _if_expr(self, condition: EtlExpr, then_expr: EtlExpr, else_expr: EtlExpr) -> EtlExpr:
        return IfExpr(kind="if", condition=condition, then_expr=then_expr, else_expr=else_expr)

    def _is_null(self, expr: EtlExpr, *, negated: bool = False) -> EtlExpr:
        return IsNullExpr(kind="is_null", expr=expr, negated=negated)

    def _logical_not(self, operand: EtlExpr) -> EtlExpr:
        if isinstance(operand, IsNullExpr):
            return IsNullExpr(kind="is_null", expr=operand.expr, negated=not operand.negated)
        return UnaryExpr(kind="unary", op="not", operand=operand)

    def _parse_primary(self) -> EtlExpr:
        tok = self._peek()
        if tok.kind == "OP" and tok.value == "(":
            return self._parse_paren()
        if tok.kind == "NUMBER":
            return self._parse_number(tok)
        if tok.kind == "STRING":
            self._advance()
            return self._literal(tok.value)
        if tok.kind == "STRUCT":
            self._advance()
            ref = _parse_struct_ref(tok, self._source_name)
            if not ref.this_row:
                raise self._unsupported(
                    "EXCEL_FORMULA_FULL_COLUMN_IN_ROW",
                    f"Whole-column reference '{tok.value}' inside a calculated column is "
                    "outside the safe subset; use [@Column] for this-row values",
                    tok,
                )
            if ref.table is not None and ref.table != self._table_name:
                raise self._unsupported(
                    "EXCEL_FORMULA_CROSS_TABLE_ROW",
                    f"This-row reference to another table '{ref.table}' is outside the safe subset",
                    tok,
                )
            if self._known_columns and ref.column not in self._known_columns:
                raise self._unsupported(
                    "EXCEL_FORMULA_UNKNOWN_COLUMN",
                    f"Unknown column '{ref.column}' in calculated column formula",
                    tok,
                )
            return ColumnRefExpr(kind="column", name=ref.column)
        if tok.kind == "IDENT":
            upper = tok.value.upper()
            if upper in {"TRUE", "FALSE"} and not (
                self._peek(1).kind == "OP" and self._peek(1).value == "("
            ):
                self._advance()
                return self._literal(upper == "TRUE")
            if self._peek(1).kind == "OP" and self._peek(1).value == "(":
                return self._parse_call()
            raise self._unsupported(
                "EXCEL_FORMULA_UNSUPPORTED_IDENT",
                f"Unsupported identifier '{tok.value}' in Excel formula; A1-style references "
                "and defined names are outside the safe subset",
                tok,
            )
        raise self._syntax_error(f"Unexpected token {tok.value!r} ({tok.kind})", tok)

    def _parse_call(self) -> EtlExpr:
        name_tok = self._advance()
        func = name_tok.value.upper()
        self._expect("OP", "(")
        common = self._parse_common_call(func, name_tok)
        if common is not None:
            return common
        if func in _ROW_SCALAR_FUNCS:
            args = self._parse_call_args()
            if func == "CONCATENATE":
                if not args:
                    raise self._invalid_arity(
                        "CONCATENATE requires at least 1 argument, got 0",
                        name_tok,
                    )
            elif len(args) != 1:
                raise self._invalid_arity(
                    f"{func} requires exactly 1 argument, got {len(args)}",
                    name_tok,
                )
            return FuncCallExpr(kind="func_call", func=_ROW_SCALAR_FUNCS[func], args=tuple(args))
        raise self._unsupported(
            "EXCEL_FORMULA_UNSUPPORTED_FUNCTION",
            f"Unsupported Excel function '{name_tok.value}' in a calculated column; "
            "supported functions are IF, AND, OR, NOT, ISBLANK, UPPER, LOWER, TRIM, "
            "CONCATENATE, YEAR, MONTH, and DAY",
            name_tok,
        )


def parse_excel_aggregate_formula(
    formula: str,
    *,
    table_name: str | None = None,
    source_name: str = "<excel-formula>",
) -> SemanticExpr:
    """Parse a safe-subset aggregate formula (e.g. ``=SUM(sales[amount])``) into SemanticExpr.

    ``source_name`` should be the cell address (e.g. ``"Summary!C2"``) so that
    diagnostics point at the offending cell.
    """
    tokens = _tokenize(formula, source_name)
    return _AggregateFormulaParser(tokens, source_name=source_name, table_name=table_name).parse()


def parse_excel_row_formula(
    formula: str,
    *,
    table_name: str,
    known_columns: AbstractSet[str] = frozenset(),
    source_name: str = "<excel-formula>",
) -> EtlExpr:
    """Parse a safe-subset this-row formula (e.g. ``=IF([@amount]>=100,"High","Low")``).

    ``source_name`` should be the cell address (e.g. ``"sales!F2"``) so that
    diagnostics point at the offending cell.
    """
    tokens = _tokenize(formula, source_name)
    return _RowFormulaParser(
        tokens,
        source_name=source_name,
        table_name=table_name,
        known_columns=known_columns,
    ).parse()
