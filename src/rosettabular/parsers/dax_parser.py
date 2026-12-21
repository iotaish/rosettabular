"""DAX expression parser converting safe-subset DAX into canonical SemanticExpr."""

from __future__ import annotations

import math
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError, make_diagnostic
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
    SwitchCase,
    SwitchExpr,
)

_SIMPLE_AGGS: dict[str, SemanticAggFunc] = {
    "SUM": "sum",
    "AVERAGE": "avg",
    "COUNT": "count",
    "DISTINCTCOUNT": "distinct_count",
    "MIN": "min",
    "MAX": "max",
}

_SCALAR_FUNCS: dict[str, SemanticFuncName] = {
    "UPPER": "upper",
    "LOWER": "lower",
    "TRIM": "trim",
    "CONCATENATE": "concat",
    "YEAR": "year",
    "MONTH": "month",
    "DAY": "day",
}

_FORBIDDEN_FUNCTIONS: dict[str, str] = {
    "ALL": "ALL removes filter context, which cannot be preserved safely in Malloy",
    "ALLEXCEPT": "ALLEXCEPT overrides filter context, which cannot be preserved safely in Malloy",
    "ALLSELECTED": "ALLSELECTED depends on visual filter context, which is outside the safe subset",
    "ALLNOBLANKROW": "ALLNOBLANKROW overrides filter context, which is outside the safe subset",
    "REMOVEFILTERS": "REMOVEFILTERS overrides filter context, which is outside the safe subset",
    "SUMX": "Iterator function SUMX requires row-by-row context transition outside the safe subset",
    "AVERAGEX": "Iterator function AVERAGEX is outside the safe subset",
    "COUNTX": "Iterator function COUNTX is outside the safe subset",
    "COUNTAX": "Iterator function COUNTAX is outside the safe subset",
    "MINX": "Iterator function MINX is outside the safe subset",
    "MAXX": "Iterator function MAXX is outside the safe subset",
    "PRODUCTX": "Iterator function PRODUCTX is outside the safe subset",
    "RANKX": "Iterator function RANKX is outside the safe subset",
    "FILTER": "Table iterator FILTER is outside the safe subset",
    "EARLIER": "Row context transition EARLIER is outside the safe subset",
    "EARLIEST": "Row context transition EARLIEST is outside the safe subset",
    "USERELATIONSHIP": "Inactive relationship override USERELATIONSHIP is outside the safe subset",
    "CROSSFILTER": "Cross-filter direction override CROSSFILTER is outside the safe subset",
}


@dataclass(frozen=True)
class _Token:
    kind: str  # IDENT, QTABLE, BRACKET, NUMBER, STRING, OP, EOF
    value: str
    line: int
    column: int


def _tokenize(
    source: str,
    source_name: str,
    line_offset: int,
    col_offset: int,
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
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue
        if ch == '"':
            start_ln, start_cl = loc(line, col)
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
                raise ParseError(
                    make_diagnostic(
                        "DAX_UNTERMINATED_STRING",
                        "Unterminated string literal",
                        source=source_name,
                        line=start_ln,
                        column=start_cl,
                    )
                )
            continue
        if ch == "'":
            start_ln, start_cl = loc(line, col)
            i += 1
            col += 1
            chars = []
            while i < n:
                c = source[i]
                if c == "'":
                    if i + 1 < n and source[i + 1] == "'":
                        chars.append("'")
                        i += 2
                        col += 2
                        continue
                    i += 1
                    col += 1
                    tokens.append(_Token("QTABLE", "".join(chars), start_ln, start_cl))
                    break
                chars.append(c)
                i += 1
                col += 1
            else:
                raise ParseError(
                    make_diagnostic(
                        "DAX_UNTERMINATED_TABLE",
                        "Unterminated single-quoted table name",
                        source=source_name,
                        line=start_ln,
                        column=start_cl,
                    )
                )
            continue
        if ch == "[":
            start_ln, start_cl = loc(line, col)
            i += 1
            col += 1
            chars = []
            while i < n:
                c = source[i]
                if c == "]":
                    if i + 1 < n and source[i + 1] == "]":
                        chars.append("]")
                        i += 2
                        col += 2
                        continue
                    i += 1
                    col += 1
                    tokens.append(_Token("BRACKET", "".join(chars), start_ln, start_cl))
                    break
                chars.append(c)
                i += 1
                col += 1
            else:
                raise ParseError(
                    make_diagnostic(
                        "DAX_UNTERMINATED_BRACKET",
                        "Unterminated bracketed identifier",
                        source=source_name,
                        line=start_ln,
                        column=start_cl,
                    )
                )
            continue
        if ch.isdigit():
            start_ln, start_cl = loc(line, col)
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
            tokens.append(_Token("NUMBER", source[start:i], start_ln, start_cl))
            continue
        if ch.isalpha() or ch == "_":
            start_ln, start_cl = loc(line, col)
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            tokens.append(_Token("IDENT", source[start:i], start_ln, start_cl))
            continue
        two = source[i : i + 2]
        if two in {"<>", "<=", ">=", "&&", "||"}:
            start_ln, start_cl = loc(line, col)
            tokens.append(_Token("OP", two, start_ln, start_cl))
            i += 2
            col += 2
            continue
        if ch in "(),+-*/=<>!":
            start_ln, start_cl = loc(line, col)
            tokens.append(_Token("OP", ch, start_ln, start_cl))
            i += 1
            col += 1
            continue
        bad_ln, bad_cl = loc(line, col)
        raise ParseError(
            make_diagnostic(
                "DAX_UNEXPECTED_CHAR",
                f"Unexpected character {ch!r}",
                source=source_name,
                line=bad_ln,
                column=bad_cl,
            )
        )

    eof_ln, eof_cl = loc(line, col)
    tokens.append(_Token("EOF", "", eof_ln, eof_cl))
    return tokens


class _DaxParser:
    def __init__(
        self,
        tokens: list[_Token],
        *,
        source_name: str,
        table_name: str | None,
        known_columns: AbstractSet[str],
        known_measures: AbstractSet[str],
    ) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source_name = source_name
        self._table_name = table_name
        self._known_columns = known_columns
        self._known_measures = known_measures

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
                    "DAX_SYNTAX_ERROR",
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

    def _normalize_col(self, table: str, column: str) -> ColumnExpr:
        if self._table_name is not None and table == self._table_name:
            return ColumnExpr(kind="column", column=column, table=None)
        return ColumnExpr(kind="column", column=column, table=table)

    def parse(self) -> SemanticExpr:
        expr = self._parse_or()
        if self._peek().kind != "EOF":
            tok = self._peek()
            raise ParseError(
                make_diagnostic(
                    "DAX_TRAILING_TOKENS",
                    f"Unexpected trailing token {tok.value!r}",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        return expr

    def _parse_or(self) -> SemanticExpr:
        left = self._parse_and()
        while self._match_op("||"):
            right = self._parse_and()
            left = SemanticBinaryExpr(kind="binary", op="or", left=left, right=right)
        return left

    def _parse_and(self) -> SemanticExpr:
        left = self._parse_not()
        while self._match_op("&&"):
            right = self._parse_not()
            left = SemanticBinaryExpr(kind="binary", op="and", left=left, right=right)
        return left

    def _parse_not(self) -> SemanticExpr:
        if self._match_op("!"):
            return SemanticUnaryExpr(kind="unary", op="not", operand=self._parse_not())
        return self._parse_comparison()

    def _parse_comparison(self) -> SemanticExpr:
        left = self._parse_additive()
        op_map: dict[str, BinaryOp] = {
            "=": "eq",
            "<>": "ne",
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
            if op in {"eq", "ne"} and (
                (isinstance(left, SemanticLiteralExpr) and left.value is None)
                or (isinstance(right, SemanticLiteralExpr) and right.value is None)
            ):
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "DAX_BLANK_COMPARISON",
                        "Comparing against BLANK() with '=' or '<>' has DAX-specific coercion semantics outside the safe subset",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                        hint="Use ISBLANK(...) or NOT(ISBLANK(...))",
                    )
                )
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
        if self._match_op("-"):
            return SemanticUnaryExpr(kind="unary", op="neg", operand=self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> SemanticExpr:
        tok = self._peek()
        if tok.kind == "OP" and tok.value == "(":
            self._advance()
            expr = self._parse_or()
            self._expect("OP", ")")
            return expr
        if tok.kind == "NUMBER":
            self._advance()
            if "." in tok.value or "e" in tok.value or "E" in tok.value:
                fval = float(tok.value)
                if not math.isfinite(fval):
                    raise ParseError(
                        make_diagnostic(
                            "DAX_NON_FINITE_NUMBER",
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
                        "DAX_INVALID_NUMBER",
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
        if tok.kind == "BRACKET":
            self._advance()
            name = tok.value
            if name in self._known_measures:
                return MeasureRefExpr(kind="measure_ref", name=name)
            if name in self._known_columns:
                return ColumnExpr(kind="column", column=name, table=None)
            return MeasureRefExpr(kind="measure_ref", name=name)
        if tok.kind == "QTABLE" and self._peek(1).kind == "BRACKET":
            table = self._advance().value
            col = self._advance().value
            return self._normalize_col(table, col)
        if tok.kind == "IDENT":
            # Qualified column reference Table[Column]
            if self._peek(1).kind == "BRACKET":
                table = self._advance().value
                col = self._advance().value
                return self._normalize_col(table, col)
            upper = tok.value.upper()
            if upper == "TRUE" and self._peek(1).value != "(":
                self._advance()
                return SemanticLiteralExpr(kind="literal", value=True)
            if upper == "FALSE" and self._peek(1).value != "(":
                self._advance()
                return SemanticLiteralExpr(kind="literal", value=False)
            if self._peek(1).kind == "OP" and self._peek(1).value == "(":
                return self._parse_call()
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "DAX_UNSUPPORTED_IDENT",
                    f"Unsupported identifier '{tok.value}' in DAX expression",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        raise ParseError(
            make_diagnostic(
                "DAX_UNEXPECTED_TOKEN",
                f"Unexpected token {tok.value!r} ({tok.kind})",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _parse_call(self) -> SemanticExpr:
        name_tok = self._advance()
        func = name_tok.value.upper()

        if func in _FORBIDDEN_FUNCTIONS:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    f"DAX_UNSUPPORTED_{func}",
                    _FORBIDDEN_FUNCTIONS[func],
                    source=self._source_name,
                    line=name_tok.line,
                    column=name_tok.column,
                )
            )

        self._expect("OP", "(")

        if func == "TRUE":
            self._expect("OP", ")")
            return SemanticLiteralExpr(kind="literal", value=True)
        if func == "FALSE":
            self._expect("OP", ")")
            return SemanticLiteralExpr(kind="literal", value=False)
        if func == "BLANK":
            self._expect("OP", ")")
            return SemanticLiteralExpr(kind="literal", value=None)

        if func == "COUNTROWS":
            tbl_tok = self._peek()
            tbl = self._expect_table_name()
            self._expect("OP", ")")
            if self._table_name is not None and tbl != self._table_name:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "DAX_CROSS_TABLE_COUNTROWS",
                        f"COUNTROWS({tbl}) references table '{tbl}' instead of owning table '{self._table_name}'",
                        source=self._source_name,
                        line=tbl_tok.line,
                        column=tbl_tok.column,
                    )
                )
            return AggExpr(kind="agg", func="count", column=None)

        if func in _SIMPLE_AGGS:
            col_tok = self._peek()
            col_expr = self._parse_column_arg(func, name_tok)
            self._expect("OP", ")")
            if self._table_name is not None and col_expr.table is not None:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "DAX_CROSS_TABLE_AGG",
                        f"{func}({col_expr.table}[{col_expr.column}]) aggregates across tables, which is outside the safe subset",
                        source=self._source_name,
                        line=col_tok.line,
                        column=col_tok.column,
                    )
                )
            return AggExpr(kind="agg", func=_SIMPLE_AGGS[func], column=col_expr)

        if func == "RELATED":
            col_expr = self._parse_column_arg("RELATED", name_tok)
            self._expect("OP", ")")
            return col_expr

        if func == "DIVIDE":
            num = self._parse_or()
            self._expect("OP", ",")
            den = self._parse_or()
            alt: SemanticExpr | None = None
            if self._match_op(","):
                alt_expr = self._parse_or()
                if not (isinstance(alt_expr, SemanticLiteralExpr) and alt_expr.value is None):
                    alt = alt_expr
            self._expect("OP", ")")
            return DivideExpr(kind="divide", numerator=num, denominator=den, alternate=alt)

        if func == "IF":
            cond = self._parse_or()
            self._expect("OP", ",")
            then_expr = self._parse_or()
            else_expr: SemanticExpr = SemanticLiteralExpr(kind="literal", value=None)
            if self._match_op(","):
                else_expr = self._parse_or()
            self._expect("OP", ")")
            return SemanticIfExpr(
                kind="if", condition=cond, then_expr=then_expr, else_expr=else_expr
            )

        if func == "AND":
            left = self._parse_or()
            self._expect("OP", ",")
            right = self._parse_or()
            self._expect("OP", ")")
            return SemanticBinaryExpr(kind="binary", op="and", left=left, right=right)

        if func == "OR":
            left = self._parse_or()
            self._expect("OP", ",")
            right = self._parse_or()
            self._expect("OP", ")")
            return SemanticBinaryExpr(kind="binary", op="or", left=left, right=right)

        if func == "NOT":
            operand = self._parse_or()
            self._expect("OP", ")")
            if isinstance(operand, SemanticIsNullExpr):
                return SemanticIsNullExpr(
                    kind="is_null", expr=operand.expr, negated=not operand.negated
                )
            return SemanticUnaryExpr(kind="unary", op="not", operand=operand)

        if func == "ISBLANK":
            operand = self._parse_or()
            self._expect("OP", ")")
            return SemanticIsNullExpr(kind="is_null", expr=operand, negated=False)

        if func == "SWITCH":
            target = self._parse_or()
            is_true_match = (
                isinstance(target, SemanticLiteralExpr)
                and type(target.value) is bool
                and target.value is True
            )
            args: list[SemanticExpr] = []
            while self._match_op(","):
                args.append(self._parse_or())
            self._expect("OP", ")")
            if len(args) < 2:
                raise ParseError(
                    make_diagnostic(
                        "DAX_INVALID_SWITCH",
                        "SWITCH requires at least one condition/result pair",
                        source=self._source_name,
                        line=name_tok.line,
                        column=name_tok.column,
                    )
                )
            default_expr: SemanticExpr = SemanticLiteralExpr(kind="literal", value=None)
            if len(args) % 2 == 1:
                default_expr = args.pop()
            cases: list[SwitchCase] = []
            for idx in range(0, len(args), 2):
                cond_expr = (
                    args[idx]
                    if is_true_match
                    else SemanticBinaryExpr(kind="binary", op="eq", left=target, right=args[idx])
                )
                cases.append(SwitchCase(condition=cond_expr, result=args[idx + 1]))
            if len(cases) == 1:
                return SemanticIfExpr(
                    kind="if",
                    condition=cases[0].condition,
                    then_expr=cases[0].result,
                    else_expr=default_expr,
                )
            return SwitchExpr(kind="switch", cases=tuple(cases), default=default_expr)

        if func in _SCALAR_FUNCS:
            mapped_func = _SCALAR_FUNCS[func]
            fn_args: list[SemanticExpr] = []
            if not (self._peek().kind == "OP" and self._peek().value == ")"):
                fn_args.append(self._parse_or())
                while self._match_op(","):
                    fn_args.append(self._parse_or())
            self._expect("OP", ")")
            expected_arity = 2 if func == "CONCATENATE" else 1
            if len(fn_args) != expected_arity:
                raise ParseError(
                    make_diagnostic(
                        "DAX_INVALID_ARITY",
                        f"{func} requires exactly {expected_arity} argument(s), got {len(fn_args)}",
                        source=self._source_name,
                        line=name_tok.line,
                        column=name_tok.column,
                    )
                )
            return SemanticFuncExpr(kind="func_call", func=mapped_func, args=tuple(fn_args))

        if func == "CALCULATE":
            base_expr = self._parse_or()
            filters: list[SemanticExpr] = []
            while self._match_op(","):
                flt_tok = self._peek()
                if (
                    flt_tok.kind == "IDENT"
                    and flt_tok.value.upper() == "KEEPFILTERS"
                    and self._peek(1).value == "("
                ):
                    self._advance()
                    self._expect("OP", "(")
                    filters.append(self._parse_or())
                    self._expect("OP", ")")
                elif flt_tok.kind == "IDENT" and flt_tok.value.upper() in _FORBIDDEN_FUNCTIONS:
                    bad_func = flt_tok.value.upper()
                    raise UnsupportedSemanticsError(
                        make_diagnostic(
                            f"DAX_UNSUPPORTED_{bad_func}",
                            _FORBIDDEN_FUNCTIONS[bad_func],
                            source=self._source_name,
                            line=flt_tok.line,
                            column=flt_tok.column,
                        )
                    )
                else:
                    raise UnsupportedSemanticsError(
                        make_diagnostic(
                            "DAX_FILTER_OVERRIDE",
                            "CALCULATE filters must be wrapped in KEEPFILTERS(...) to avoid silent filter override",
                            source=self._source_name,
                            line=flt_tok.line,
                            column=flt_tok.column,
                            hint="Rewrite as CALCULATE(expr, KEEPFILTERS(condition))",
                        )
                    )
            self._expect("OP", ")")
            if not filters:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "DAX_CONTEXT_TRANSITION",
                        "CALCULATE(expr) without filters triggers context transition, which is outside the safe subset",
                        source=self._source_name,
                        line=name_tok.line,
                        column=name_tok.column,
                    )
                )
            if isinstance(base_expr, FilteredExpr):
                return FilteredExpr(
                    kind="filtered",
                    expr=base_expr.expr,
                    filters=(*base_expr.filters, *filters),
                )
            return FilteredExpr(kind="filtered", expr=base_expr, filters=tuple(filters))

        raise UnsupportedSemanticsError(
            make_diagnostic(
                "DAX_UNSUPPORTED_FUNCTION",
                f"Unsupported DAX function '{name_tok.value}'",
                source=self._source_name,
                line=name_tok.line,
                column=name_tok.column,
            )
        )

    def _expect_table_name(self) -> str:
        tok = self._peek()
        if tok.kind in {"IDENT", "QTABLE"}:
            return self._advance().value
        raise ParseError(
            make_diagnostic(
                "DAX_EXPECTED_TABLE",
                f"Expected table name, got {tok.value!r}",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _parse_column_arg(self, func: str, func_tok: _Token) -> ColumnExpr:
        tok = self._peek()
        if tok.kind in {"IDENT", "QTABLE"} and self._peek(1).kind == "BRACKET":
            table = self._advance().value
            col = self._advance().value
            return self._normalize_col(table, col)
        if tok.kind == "BRACKET":
            col = self._advance().value
            return ColumnExpr(kind="column", column=col, table=None)
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "DAX_EXPECTED_COLUMN",
                f"{func}(...) requires a direct column reference",
                source=self._source_name,
                line=func_tok.line,
                column=func_tok.column,
            )
        )


def parse_dax(
    source: str,
    *,
    table_name: str | None = None,
    known_columns: AbstractSet[str] = frozenset(),
    known_measures: AbstractSet[str] = frozenset(),
    source_name: str = "<dax>",
    line_offset: int = 0,
    col_offset: int = 0,
) -> SemanticExpr:
    """Parse a safe-subset DAX expression into canonical SemanticExpr."""
    tokens = _tokenize(source, source_name, line_offset, col_offset)
    return _DaxParser(
        tokens,
        source_name=source_name,
        table_name=table_name,
        known_columns=known_columns,
        known_measures=known_measures,
    ).parse()
