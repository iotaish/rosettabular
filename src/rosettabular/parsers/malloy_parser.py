"""Malloy parser converting safe-subset Malloy models into canonical SemanticIR."""

from __future__ import annotations

import math
import re
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field

from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError, make_diagnostic
from rosettabular.ir.etl_ir import BinaryOp, DataType
from rosettabular.ir.semantic_ir import (
    AggExpr,
    ColumnExpr,
    ColumnIR,
    DimensionIR,
    DivideExpr,
    FilteredExpr,
    MeasureIR,
    MeasureRefExpr,
    RelationshipIR,
    SemanticAggFunc,
    SemanticBinaryExpr,
    SemanticExpr,
    SemanticFuncExpr,
    SemanticFuncName,
    SemanticIfExpr,
    SemanticIR,
    SemanticIsNullExpr,
    SemanticLiteralExpr,
    SemanticUnaryExpr,
    SwitchCase,
    SwitchExpr,
    TableIR,
)

_DATA_TYPE_MAP: dict[str, DataType] = {
    "int64": "int64",
    "float64": "float64",
    "decimal": "decimal",
    "string": "string",
    "bool": "bool",
    "date": "date",
    "datetime": "datetime",
}
_COL_DIRECTIVE_RE = re.compile(r"^\s*--\s*@column(?:\s|$|:)")
_COL_COMMENT_RE = re.compile(r"^\s*--\s*@column\s+(.+):\s*(\S+)\s*$")
_CLAUSE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*:")
_PLAIN_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_STRING_ESCAPE_MAP: dict[str, str] = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "'": "'",
    "\\": "\\",
}

_MALLOY_KEYWORDS = frozenset(
    {
        "source",
        "is",
        "extend",
        "primary_key",
        "join_one",
        "join_many",
        "join_cross",
        "on",
        "with",
        "dimension",
        "measure",
        "where",
        "pick",
        "when",
        "then",
        "else",
        "and",
        "or",
        "not",
        "true",
        "false",
        "null",
        "nest",
    }
)


@dataclass(frozen=True)
class _Token:
    kind: str  # IDENT, BIDENT, NUMBER, STRING, KEYWORD, OP, EOF
    value: str
    line: int
    column: int


def _tokenize_expr(
    source: str, source_name: str, line_offset: int, col_offset: int
) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(source)
    line = 1
    col = 1

    def loc(ln: int, cl: int) -> tuple[int, int]:
        return (ln + line_offset, cl + (col_offset if ln == 1 else 0))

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
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue
        if ch == "'":
            sln, scl = loc(line, col)
            i += 1
            col += 1
            chars: list[str] = []
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    nxt = source[i + 1]
                    chars.append(_STRING_ESCAPE_MAP.get(nxt, nxt))
                    i += 2
                    col += 2
                    continue
                if c == "'":
                    i += 1
                    col += 1
                    tokens.append(_Token("STRING", "".join(chars), sln, scl))
                    break
                chars.append(c)
                i += 1
                col += 1
            else:
                raise ParseError(
                    make_diagnostic(
                        "MALLOY_UNTERMINATED_STRING",
                        "Unterminated single-quoted string",
                        source=source_name,
                        line=sln,
                        column=scl,
                    )
                )
            continue
        if ch == "`":
            sln, scl = loc(line, col)
            i += 1
            col += 1
            chars = []
            while i < n:
                c = source[i]
                if c == "`":
                    i += 1
                    col += 1
                    tokens.append(_Token("BIDENT", "".join(chars), sln, scl))
                    break
                chars.append(c)
                i += 1
                col += 1
            else:
                raise ParseError(
                    make_diagnostic(
                        "MALLOY_UNTERMINATED_IDENT",
                        "Unterminated backtick identifier",
                        source=source_name,
                        line=sln,
                        column=scl,
                    )
                )
            continue
        if ch.isdigit():
            sln, scl = loc(line, col)
            start = i
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            if i < n and source[i] == "." and i + 1 < n and source[i + 1].isdigit():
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
            tokens.append(_Token("NUMBER", source[start:i], sln, scl))
            continue
        if ch.isalpha() or ch == "_":
            sln, scl = loc(line, col)
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            word = source[start:i]
            kind = "KEYWORD" if word in _MALLOY_KEYWORDS else "IDENT"
            tokens.append(_Token(kind, word, sln, scl))
            continue
        two = source[i : i + 2]
        if two in {"!=", "<=", ">="}:
            sln, scl = loc(line, col)
            tokens.append(_Token("OP", two, sln, scl))
            i += 2
            col += 2
            continue
        if ch in "(){},.:;=+-*/<>":
            sln, scl = loc(line, col)
            tokens.append(_Token("OP", ch, sln, scl))
            i += 1
            col += 1
            continue
        bln, bcl = loc(line, col)
        raise ParseError(
            make_diagnostic(
                "MALLOY_UNEXPECTED_CHAR",
                f"Unexpected character {ch!r}",
                source=source_name,
                line=bln,
                column=bcl,
            )
        )

    eln, ecl = loc(line, col)
    tokens.append(_Token("EOF", "", eln, ecl))
    return tokens


def _is_den_eq_zero(expr: SemanticExpr, den: SemanticExpr) -> bool:
    return (
        isinstance(expr, SemanticBinaryExpr)
        and expr.op == "eq"
        and expr.left == den
        and isinstance(expr.right, SemanticLiteralExpr)
        and type(expr.right.value) is int
        and expr.right.value == 0
    )


def _match_divide_zero_cond(cond: SemanticExpr, den: SemanticExpr) -> bool:
    if _is_den_eq_zero(cond, den):
        return True
    return (
        isinstance(cond, SemanticBinaryExpr)
        and cond.op == "or"
        and _is_den_eq_zero(cond.left, den)
        and isinstance(cond.right, SemanticIsNullExpr)
        and not cond.right.negated
        and cond.right.expr == den
    )


class _MalloyExprParser:
    def __init__(
        self,
        tokens: list[_Token],
        *,
        source_name: str,
        known_measures: AbstractSet[str],
        table_name: str | None = None,
    ) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source_name = source_name
        self._known_measures = known_measures
        self._table_name = table_name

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
                    "MALLOY_SYNTAX_ERROR",
                    f"Expected {expected}, got {tok.value!r} ({tok.kind})",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        return self._advance()

    def _match(self, kind: str, value: str | None = None) -> bool:
        tok = self._peek()
        if tok.kind == kind and (value is None or tok.value == value):
            self._advance()
            return True
        return False

    def parse(self) -> SemanticExpr:
        expr = self._parse_pick_or_expr()
        if self._peek().kind != "EOF":
            tok = self._peek()
            raise ParseError(
                make_diagnostic(
                    "MALLOY_TRAILING_TOKENS",
                    f"Unexpected trailing token {tok.value!r}",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        return expr

    def _apply_where(self, expr: SemanticExpr, conds: list[SemanticExpr]) -> SemanticExpr:
        # Symmetric decode of non-null count(): count() { where: col is not null [, ...] }
        # (also accepts legacy `col != null`), restricted to same-table columns.
        if (
            isinstance(expr, AggExpr)
            and expr.func == "count"
            and expr.column is None
            and isinstance(conds[0], SemanticIsNullExpr)
            and conds[0].negated
            and isinstance(conds[0].expr, ColumnExpr)
            and conds[0].expr.table is None
        ):
            base = AggExpr(kind="agg", func="count", column=conds[0].expr)
            remaining = conds[1:]
            if not remaining:
                return base
            return FilteredExpr(kind="filtered", expr=base, filters=tuple(remaining))
        if isinstance(expr, FilteredExpr):
            return FilteredExpr(kind="filtered", expr=expr.expr, filters=(*expr.filters, *conds))
        return FilteredExpr(kind="filtered", expr=expr, filters=tuple(conds))

    def _parse_pick_or_expr(self) -> SemanticExpr:
        if self._match("KEYWORD", "pick"):
            cases: list[SwitchCase] = []
            while True:
                then_expr = self._parse_pick_or_expr()
                self._expect("KEYWORD", "when")
                cond = self._parse_or()
                cases.append(SwitchCase(condition=cond, result=then_expr))
                if not self._match("KEYWORD", "pick"):
                    break
            self._expect("KEYWORD", "else")
            else_expr = self._parse_pick_or_expr()
            if len(cases) >= 2:
                return SwitchExpr(kind="switch", cases=tuple(cases), default=else_expr)
            only = cases[0]
            # Recover DivideExpr emitted as:
            #   pick <alt_or_null> when (<denom> = 0 or <denom> is null) else (<num> / <denom>)
            # as well as legacy `when <denom> = 0`.
            if (
                isinstance(else_expr, SemanticBinaryExpr)
                and else_expr.op == "div"
                and _match_divide_zero_cond(only.condition, else_expr.right)
            ):
                alt: SemanticExpr | None = None
                if not (isinstance(only.result, SemanticLiteralExpr) and only.result.value is None):
                    alt = only.result
                return DivideExpr(
                    kind="divide",
                    numerator=else_expr.left,
                    denominator=else_expr.right,
                    alternate=alt,
                )
            return SemanticIfExpr(
                kind="if",
                condition=only.condition,
                then_expr=only.result,
                else_expr=else_expr,
            )
        return self._parse_or()

    def _parse_or(self) -> SemanticExpr:
        left = self._parse_and()
        while self._match("KEYWORD", "or"):
            right = self._parse_and()
            left = SemanticBinaryExpr(kind="binary", op="or", left=left, right=right)
        return left

    def _parse_and(self) -> SemanticExpr:
        left = self._parse_not()
        while self._match("KEYWORD", "and"):
            right = self._parse_not()
            left = SemanticBinaryExpr(kind="binary", op="and", left=left, right=right)
        return left

    def _parse_not(self) -> SemanticExpr:
        if self._match("KEYWORD", "not"):
            return SemanticUnaryExpr(kind="unary", op="not", operand=self._parse_not())
        return self._parse_comparison()

    def _parse_comparison(self) -> SemanticExpr:
        left = self._parse_additive()
        if self._match("KEYWORD", "is"):
            negated = self._match("KEYWORD", "not")
            self._expect("KEYWORD", "null")
            return SemanticIsNullExpr(kind="is_null", expr=left, negated=negated)
        op_map: dict[str, BinaryOp] = {
            "=": "eq",
            "!=": "ne",
            "<": "lt",
            "<=": "le",
            ">": "gt",
            ">=": "ge",
        }
        tok = self._peek()
        if tok.kind == "OP" and tok.value in op_map:
            self._advance()
            right = self._parse_additive()
            op = op_map[tok.value]
            if (
                op in {"eq", "ne"}
                and isinstance(right, SemanticLiteralExpr)
                and right.value is None
            ):
                return SemanticIsNullExpr(kind="is_null", expr=left, negated=(op == "ne"))
            return SemanticBinaryExpr(kind="binary", op=op, left=left, right=right)
        return left

    def _parse_additive(self) -> SemanticExpr:
        left = self._parse_multiplicative()
        while True:
            tok = self._peek()
            if tok.kind == "OP" and tok.value in {"+", "-"}:
                self._advance()
                right = self._parse_multiplicative()
                op: BinaryOp = "add" if tok.value == "+" else "sub"
                left = SemanticBinaryExpr(kind="binary", op=op, left=left, right=right)
            else:
                break
        return left

    def _parse_multiplicative(self) -> SemanticExpr:
        left = self._parse_unary()
        while True:
            tok = self._peek()
            if tok.kind == "OP" and tok.value in {"*", "/"}:
                self._advance()
                right = self._parse_unary()
                op: BinaryOp = "mul" if tok.value == "*" else "div"
                left = SemanticBinaryExpr(kind="binary", op=op, left=left, right=right)
            else:
                break
        return left

    def _parse_unary(self) -> SemanticExpr:
        if self._match("OP", "-"):
            return SemanticUnaryExpr(kind="unary", op="neg", operand=self._parse_unary())
        return self._parse_postfix()

    def _parse_postfix(self) -> SemanticExpr:
        expr = self._parse_primary()
        while self._match("OP", "{"):
            self._expect("KEYWORD", "where")
            self._expect("OP", ":")
            conds: list[SemanticExpr] = [self._parse_or()]
            while self._match("OP", ","):
                conds.append(self._parse_or())
            self._expect("OP", "}")
            expr = self._apply_where(expr, conds)
        return expr

    def _parse_name(self) -> str:
        tok = self._peek()
        if tok.kind in {"IDENT", "BIDENT"}:
            return self._advance().value
        raise ParseError(
            make_diagnostic(
                "MALLOY_EXPECTED_IDENT",
                f"Expected identifier, got {tok.value!r}",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _parse_primary(self) -> SemanticExpr:
        tok = self._peek()
        if tok.kind == "OP" and tok.value == "(":
            self._advance()
            expr = self._parse_pick_or_expr()
            self._expect("OP", ")")
            return expr
        if tok.kind == "NUMBER":
            self._advance()
            if "." in tok.value or "e" in tok.value or "E" in tok.value:
                fval = float(tok.value)
                if not math.isfinite(fval):
                    raise ParseError(
                        make_diagnostic(
                            "MALLOY_NON_FINITE_NUMBER",
                            f"Non-finite floating-point literal: {tok.value!r}",
                            source=self._source_name,
                            line=tok.line,
                            column=tok.column,
                        )
                    )
                return SemanticLiteralExpr(kind="literal", value=fval)
            try:
                ival = int(tok.value)
            except ValueError as exc:
                raise ParseError(
                    make_diagnostic(
                        "MALLOY_INVALID_NUMBER",
                        f"Invalid integer literal: {exc}",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                ) from exc
            return SemanticLiteralExpr(kind="literal", value=ival)
        if tok.kind == "STRING":
            self._advance()
            return SemanticLiteralExpr(kind="literal", value=tok.value)
        if tok.kind == "KEYWORD" and tok.value == "true":
            self._advance()
            return SemanticLiteralExpr(kind="literal", value=True)
        if tok.kind == "KEYWORD" and tok.value == "false":
            self._advance()
            return SemanticLiteralExpr(kind="literal", value=False)
        if tok.kind == "KEYWORD" and tok.value == "null":
            self._advance()
            return SemanticLiteralExpr(kind="literal", value=None)
        if tok.kind in {"IDENT", "BIDENT"}:
            if tok.kind == "IDENT" and self._peek(1).kind == "OP" and self._peek(1).value == "(":
                return self._parse_agg_call()
            first = self._advance().value
            if self._match("OP", "."):
                col = self._parse_name()
                return ColumnExpr(kind="column", column=col, table=first)
            if first in self._known_measures:
                return MeasureRefExpr(kind="measure_ref", name=first)
            return ColumnExpr(kind="column", column=first, table=None)
        raise ParseError(
            make_diagnostic(
                "MALLOY_UNEXPECTED_TOKEN",
                f"Unexpected token {tok.value!r} ({tok.kind})",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _parse_agg_call(self) -> SemanticExpr:
        func_tok = self._advance()
        func = func_tok.value
        self._expect("OP", "(")
        agg_map: dict[str, SemanticAggFunc] = {
            "sum": "sum",
            "avg": "avg",
            "min": "min",
            "max": "max",
        }
        if func == "count":
            if self._match("OP", ")"):
                return AggExpr(kind="agg", func="count", column=None)
            col = self._parse_column_ref(func_tok)
            self._expect("OP", ")")
            if col.table is not None and col.table != self._table_name:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "MALLOY_CROSS_TABLE_AGG",
                        f"Cross-table aggregation count({col.table}.{col.column}) is outside the safe subset",
                        source=self._source_name,
                        line=func_tok.line,
                        column=func_tok.column,
                    )
                )
            return AggExpr(kind="agg", func="distinct_count", column=col)
        if func in agg_map:
            col = self._parse_column_ref(func_tok)
            self._expect("OP", ")")
            if col.table is not None and col.table != self._table_name:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "MALLOY_CROSS_TABLE_AGG",
                        f"Cross-table aggregation {func}({col.table}.{col.column}) is outside the safe subset",
                        source=self._source_name,
                        line=func_tok.line,
                        column=func_tok.column,
                    )
                )
            return AggExpr(kind="agg", func=agg_map[func], column=col)
        scalar_map: dict[str, SemanticFuncName] = {
            "upper": "upper",
            "lower": "lower",
            "trim": "trim",
            "concat": "concat",
            "year": "year",
            "month": "month",
            "day": "day",
        }
        if func in scalar_map:
            args: list[SemanticExpr] = []
            if not (self._peek().kind == "OP" and self._peek().value == ")"):
                args.append(self._parse_pick_or_expr())
                while self._match("OP", ","):
                    args.append(self._parse_pick_or_expr())
            self._expect("OP", ")")
            mapped = scalar_map[func]
            if mapped == "concat":
                if len(args) < 2:
                    raise ParseError(
                        make_diagnostic(
                            "MALLOY_INVALID_ARITY",
                            f"{func}() requires at least 2 arguments, got {len(args)}",
                            source=self._source_name,
                            line=func_tok.line,
                            column=func_tok.column,
                        )
                    )
            elif len(args) != 1:
                raise ParseError(
                    make_diagnostic(
                        "MALLOY_INVALID_ARITY",
                        f"{func}() requires exactly 1 argument, got {len(args)}",
                        source=self._source_name,
                        line=func_tok.line,
                        column=func_tok.column,
                    )
                )
            return SemanticFuncExpr(kind="func_call", func=mapped, args=tuple(args))
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "MALLOY_UNSUPPORTED_FUNCTION",
                f"Unsupported Malloy function '{func}'",
                source=self._source_name,
                line=func_tok.line,
                column=func_tok.column,
            )
        )

    def _parse_column_ref(self, func_tok: _Token) -> ColumnExpr:
        tok = self._peek()
        if tok.kind not in {"IDENT", "BIDENT"}:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "MALLOY_EXPECTED_COLUMN",
                    f"{func_tok.value}(...) requires a direct column reference",
                    source=self._source_name,
                    line=func_tok.line,
                    column=func_tok.column,
                )
            )
        first = self._advance().value
        if self._match("OP", "."):
            col = self._parse_name()
            return ColumnExpr(kind="column", column=col, table=first)
        return ColumnExpr(kind="column", column=first, table=None)


def _unquote_name(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == "`" and text[-1] == "`":
        return text[1:-1]
    return text


def _is_valid_ident_token(raw: str) -> bool:
    text = raw.strip()
    if len(text) >= 2 and text[0] == "`" and text[-1] == "`":
        return len(text) > 2 and "`" not in text[1:-1]
    return bool(_PLAIN_IDENT_RE.match(text))


def _unescape_single(raw: str) -> str:
    chars: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            chars.append(_STRING_ESCAPE_MAP.get(nxt, nxt))
            i += 2
            continue
        chars.append(ch)
        i += 1
    return "".join(chars)


def _strip_line_comment(line: str) -> str:
    in_sq = False
    in_bt = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_sq:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_bt:
            if ch == "`":
                in_bt = False
            i += 1
            continue
        if ch == "'":
            in_sq = True
            i += 1
            continue
        if ch == "`":
            in_bt = True
            i += 1
            continue
        if ch == "-" and i + 1 < n and line[i + 1] == "-":
            return line[:i]
        i += 1
    return line


def _split_top_level_is(line: str) -> tuple[str, str, int] | None:
    """Split ``<name> is <expr>`` respecting backtick identifiers."""
    in_bt = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "`":
            in_bt = not in_bt
            i += 1
            continue
        if not in_bt and line[i : i + 4] == " is ":
            raw_name = line[:i]
            if not _is_valid_ident_token(raw_name):
                return None
            name = _unquote_name(raw_name)
            rhs_raw = line[i + 4 :]
            leading_ws = len(rhs_raw) - len(rhs_raw.lstrip())
            return (name, rhs_raw.strip(), i + 4 + leading_ws)
        i += 1
    return None


@dataclass
class _RawMalloySource:
    name: str
    source_path: str
    columns: list[ColumnIR] = field(default_factory=list)
    primary_key: str | None = None
    dimensions: list[tuple[str, str, int, int]] = field(default_factory=list)
    measures: list[tuple[str, str, int, int]] = field(default_factory=list)
    joins: list[tuple[str, str, str, int]] = field(default_factory=list)


_SOURCE_RE = re.compile(
    r"^source:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s+is\s+duckdb\.table\('((?:\\.|[^'])*)'\)\s*(extend\s*\{)?\s*$"
)
_JOIN_ON_RE = re.compile(
    r"^join_one:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s+on\s+(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\.(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*$"
)
_JOIN_WITH_RE = re.compile(
    r"^join_one:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s+with\s+(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*$"
)


def parse_malloy(source: str, *, source_name: str = "<malloy>") -> SemanticIR:
    """Parse a safe-subset Malloy model file into canonical SemanticIR."""
    lines = source.splitlines()
    pending_cols: list[ColumnIR] = []
    raw_sources: list[_RawMalloySource] = []
    seen_sources: set[str] = set()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if _COL_DIRECTIVE_RE.match(line) is not None:
            col_match = _COL_COMMENT_RE.match(line)
            if col_match is None or not col_match.group(1).strip():
                raise ParseError(
                    make_diagnostic(
                        "MALLOY_INVALID_COLUMN_ANNOTATION",
                        f"Malformed @column annotation: '{stripped}'",
                        source=source_name,
                        line=i + 1,
                        column=1,
                    )
                )
            col_name = col_match.group(1).strip()
            col_type = col_match.group(2).strip()
            if col_type not in _DATA_TYPE_MAP:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "MALLOY_UNSUPPORTED_COLUMN_TYPE",
                        f"Unsupported column type annotation '{col_type}'",
                        source=source_name,
                        line=i + 1,
                        column=1,
                    )
                )
            pending_cols.append(ColumnIR(name=col_name, data_type=_DATA_TYPE_MAP[col_type]))
            i += 1
            continue
        if stripped.startswith("--"):
            i += 1
            continue

        stripped_no_comment = _strip_line_comment(stripped).strip()
        src_match = _SOURCE_RE.match(stripped_no_comment)
        if src_match is None:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "MALLOY_UNSUPPORTED_TOP_LEVEL",
                    f"Unsupported Malloy declaration: '{stripped}'",
                    source=source_name,
                    line=i + 1,
                    column=1,
                )
            )
        src_start_line = i + 1
        src_name = _unquote_name(src_match.group(1))
        if src_name in seen_sources:
            raise ParseError(
                make_diagnostic(
                    "MALLOY_DUPLICATE_SOURCE",
                    f"Duplicate source declaration '{src_name}'",
                    source=source_name,
                    line=src_start_line,
                    column=1,
                )
            )
        seen_sources.add(src_name)
        src_path = _unescape_single(src_match.group(2))
        has_extend = src_match.group(3) is not None
        raw_src = _RawMalloySource(name=src_name, source_path=src_path, columns=pending_cols)
        pending_cols = []
        i += 1

        if has_extend:
            section: str | None = None
            closed = False
            while i < n:
                eline = lines[i]
                estripped_raw = eline.strip()
                if not estripped_raw or estripped_raw.startswith("--"):
                    i += 1
                    continue
                estripped = _strip_line_comment(estripped_raw).strip()
                if not estripped:
                    i += 1
                    continue
                if estripped == "}":
                    closed = True
                    i += 1
                    break
                if estripped.startswith("primary_key:"):
                    pk_raw = estripped.split(":", 1)[1].strip()
                    if not pk_raw or not _is_valid_ident_token(pk_raw):
                        raise ParseError(
                            make_diagnostic(
                                "MALLOY_INVALID_PRIMARY_KEY",
                                f"Invalid primary_key declaration: '{estripped}'",
                                source=source_name,
                                line=i + 1,
                                column=1,
                            )
                        )
                    raw_src.primary_key = _unquote_name(pk_raw)
                    section = None
                    i += 1
                    continue
                if estripped.startswith("join_one:"):
                    on_m = _JOIN_ON_RE.match(estripped)
                    if on_m is not None:
                        target = _unquote_name(on_m.group(1))
                        from_col = _unquote_name(on_m.group(2))
                        to_table = _unquote_name(on_m.group(3))
                        to_col = _unquote_name(on_m.group(4))
                        if to_table != target:
                            raise UnsupportedSemanticsError(
                                make_diagnostic(
                                    "MALLOY_JOIN_TARGET_MISMATCH",
                                    f"join_one target '{target}' does not match condition table '{to_table}'",
                                    source=source_name,
                                    line=i + 1,
                                    column=1,
                                )
                            )
                        raw_src.joins.append((from_col, target, to_col, i + 1))
                        section = None
                        i += 1
                        continue
                    with_m = _JOIN_WITH_RE.match(estripped)
                    if with_m is not None:
                        target = _unquote_name(with_m.group(1))
                        from_col = _unquote_name(with_m.group(2))
                        raw_src.joins.append((from_col, target, "", i + 1))
                        section = None
                        i += 1
                        continue
                    raise UnsupportedSemanticsError(
                        make_diagnostic(
                            "MALLOY_UNSUPPORTED_JOIN",
                            f"Unsupported join_one syntax: '{estripped}'",
                            source=source_name,
                            line=i + 1,
                            column=1,
                        )
                    )
                if estripped == "dimension:":
                    section = "dimension"
                    i += 1
                    continue
                if estripped == "measure:":
                    section = "measure"
                    i += 1
                    continue
                if estripped.startswith("dimension:"):
                    section = "dimension"
                    rest = estripped[len("dimension:") :].strip()
                    if rest:
                        split = _split_top_level_is(rest)
                        if split is None:
                            raise ParseError(
                                make_diagnostic(
                                    "MALLOY_INVALID_DIMENSION",
                                    f"Invalid dimension definition: '{rest}'",
                                    source=source_name,
                                    line=i + 1,
                                    column=1,
                                )
                            )
                        d_name, d_expr, d_off = split
                        raw_src.dimensions.append((d_name, d_expr, i + 1, eline.find(rest) + d_off))
                    i += 1
                    continue
                if estripped.startswith("measure:"):
                    section = "measure"
                    rest = estripped[len("measure:") :].strip()
                    if rest:
                        split = _split_top_level_is(rest)
                        if split is None:
                            raise ParseError(
                                make_diagnostic(
                                    "MALLOY_INVALID_MEASURE",
                                    f"Invalid measure definition: '{rest}'",
                                    source=source_name,
                                    line=i + 1,
                                    column=1,
                                )
                            )
                        m_name, m_expr, m_off = split
                        raw_src.measures.append((m_name, m_expr, i + 1, eline.find(rest) + m_off))
                    i += 1
                    continue
                if _CLAUSE_RE.match(estripped) is not None:
                    raise UnsupportedSemanticsError(
                        make_diagnostic(
                            "MALLOY_UNSUPPORTED_CLAUSE",
                            f"Unsupported Malloy clause: '{estripped}'",
                            source=source_name,
                            line=i + 1,
                            column=1,
                        )
                    )
                if section in {"dimension", "measure"}:
                    split = _split_top_level_is(estripped)
                    if split is None:
                        raise ParseError(
                            make_diagnostic(
                                "MALLOY_INVALID_FIELD",
                                f"Invalid {section} entry: '{estripped}'",
                                source=source_name,
                                line=i + 1,
                                column=1,
                            )
                        )
                    f_name, f_expr, f_off = split
                    col_offset = eline.find(estripped) + f_off
                    if section == "dimension":
                        raw_src.dimensions.append((f_name, f_expr, i + 1, col_offset))
                    else:
                        raw_src.measures.append((f_name, f_expr, i + 1, col_offset))
                    i += 1
                    continue
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "MALLOY_UNSUPPORTED_LINE",
                        f"Unsupported line inside extend block: '{estripped}'",
                        source=source_name,
                        line=i + 1,
                        column=1,
                    )
                )
            if not closed:
                raise ParseError(
                    make_diagnostic(
                        "MALLOY_UNCLOSED_BLOCK",
                        f"Unclosed extend block for source '{src_name}'",
                        source=source_name,
                        line=src_start_line,
                        column=1,
                    )
                )
        raw_sources.append(raw_src)

    pk_by_table = {s.name: s.primary_key for s in raw_sources}
    tables: list[TableIR] = []
    relationships: list[RelationshipIR] = []

    for raw_src in raw_sources:
        known_measures = frozenset(m[0] for m in raw_src.measures)
        dims = tuple(
            DimensionIR(
                name=d_name,
                expr=_MalloyExprParser(
                    _tokenize_expr(d_expr, source_name, d_line - 1, d_col),
                    source_name=source_name,
                    known_measures=known_measures,
                    table_name=raw_src.name,
                ).parse(),
            )
            for d_name, d_expr, d_line, d_col in raw_src.dimensions
        )
        measures = tuple(
            MeasureIR(
                name=m_name,
                expr=_MalloyExprParser(
                    _tokenize_expr(m_expr, source_name, m_line - 1, m_col),
                    source_name=source_name,
                    known_measures=known_measures,
                    table_name=raw_src.name,
                ).parse(),
            )
            for m_name, m_expr, m_line, m_col in raw_src.measures
        )
        tables.append(
            TableIR(
                name=raw_src.name,
                source_path=raw_src.source_path,
                columns=tuple(raw_src.columns),
                primary_key=raw_src.primary_key,
                dimensions=dims,
                measures=measures,
            )
        )
        for from_col, target, to_col, rel_line in raw_src.joins:
            resolved_to_col = to_col
            if not resolved_to_col:
                pk = pk_by_table.get(target)
                if not pk:
                    raise ParseError(
                        make_diagnostic(
                            "MALLOY_MISSING_PRIMARY_KEY",
                            f"join_one '{target}' with '{from_col}' requires primary_key on '{target}'",
                            source=source_name,
                            line=rel_line,
                            column=1,
                        )
                    )
                resolved_to_col = pk
            relationships.append(
                RelationshipIR(
                    from_table=raw_src.name,
                    from_column=from_col,
                    to_table=target,
                    to_column=resolved_to_col,
                    cardinality="many_to_one",
                )
            )

    return SemanticIR(tables=tuple(tables), relationships=tuple(relationships))
