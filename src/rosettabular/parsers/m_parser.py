"""Power Query M parser converting safe-subset M queries into canonical EtlIR."""

from __future__ import annotations

import base64
import binascii
import json
import math
import zlib
from dataclasses import dataclass

from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError, make_diagnostic
from rosettabular.ir.etl_ir import (
    AddColumnStep,
    AggFunc,
    AggregationSpec,
    BinaryExpr,
    BinaryOp,
    CastColumnsStep,
    CastExpr,
    ColumnCast,
    ColumnRefExpr,
    ColumnRename,
    ConcatStep,
    DataType,
    DistinctStep,
    DropColumnsStep,
    EtlExpr,
    EtlFuncName,
    EtlIR,
    EtlPipeline,
    EtlStep,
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
    SortKey,
    SortStep,
    SourceStep,
    UnaryExpr,
)

_M_TYPE_MAP: dict[str, DataType] = {
    "Int64.Type": "int64",
    "type number": "float64",
    "Currency.Type": "decimal",
    "type text": "string",
    "type logical": "bool",
    "type date": "date",
    "type datetime": "datetime",
    "Number.Type": "float64",
    "Text.Type": "string",
    "Logical.Type": "bool",
    "Date.Type": "date",
    "DateTime.Type": "datetime",
}

_M_FROM_TYPE_MAP: dict[str, DataType] = {
    "Int64.From": "int64",
    "Number.From": "float64",
    "Currency.From": "decimal",
    "Text.From": "string",
    "Logical.From": "bool",
    "Date.From": "date",
    "DateTime.From": "datetime",
}

_M_JOIN_KIND_MAP: dict[str, JoinKind] = {
    "JoinKind.Inner": "inner",
    "JoinKind.LeftOuter": "left",
    "JoinKind.RightOuter": "right",
    "JoinKind.FullOuter": "full",
}

_M_LIST_AGG_MAP: dict[str, AggFunc] = {
    "List.Sum": "sum",
    "List.Average": "mean",
    "List.Min": "min",
    "List.Max": "max",
    "List.NonNullCount": "count",
}

_M_SCALAR_FUNC_MAP: dict[str, EtlFuncName] = {
    "Text.Upper": "upper",
    "Text.Lower": "lower",
    "Text.Trim": "trim",
    "Text.Combine": "concat",
    "Date.Year": "year",
    "Date.Month": "month",
    "Date.Day": "day",
}

_M_CLOUD_SOURCE_FUNCS: frozenset[str] = frozenset(
    {
        "ActiveDirectory.Domains",
        "AnalysisServices.Databases",
        "AzureStorage.BlobContents",
        "AzureStorage.Blobs",
        "AzureStorage.DataLakeContents",
        "AzureStorage.FileContents",
        "GoogleBigQuery.Database",
        "Hdfs.Contents",
        "OData.Feed",
        "Odbc.DataSource",
        "Odbc.Query",
        "OleDb.DataSource",
        "OleDb.Query",
        "Salesforce.Data",
        "SharePoint.Contents",
        "SharePoint.Files",
        "Sql.Database",
        "Sql.Databases",
        "Web.BrowserContents",
        "Web.Contents",
    }
)

_M_ESCAPE_CODES: dict[str, str] = {
    "lf": "\n",
    "cr": "\r",
    "tab": "\t",
    "#": "#",
}

_KEYWORDS = frozenset(
    {
        "let",
        "in",
        "each",
        "if",
        "then",
        "else",
        "and",
        "or",
        "not",
        "true",
        "false",
        "null",
        "type",
        "section",
        "shared",
    }
)


_MAX_EXPR_DEPTH = 80


@dataclass(frozen=True)
class _Token:
    kind: str  # IDENT, QIDENT, NUMBER, STRING, KEYWORD, OP, EOF
    value: str
    line: int
    column: int


@dataclass(frozen=True)
class _IdentityRef:
    """Marker: a let binding that aliases a previously defined source-like binding
    (e.g. ``Table.PromoteHeaders(<source ref>, ...)``) and contributes no step."""

    name: str


@dataclass(frozen=True)
class _ParsedStep:
    """Parsed let-binding step together with its input table reference (None for head steps)."""

    input_name: str | None
    step: EtlStep


@dataclass(frozen=True)
class _ParsedNestedJoin:
    """Parsed Table.NestedJoin step awaiting an optional adjacent Table.ExpandTableColumn."""

    input_name: str
    nested_col: str
    step: JoinStep
    token: _Token


@dataclass(frozen=True)
class _ParsedExpand:
    """Parsed Table.ExpandTableColumn that merges with the immediately preceding NestedJoin."""

    join_name: str
    step: JoinStep


def _consume_escape(
    source: str,
    i: int,
    line: int,
    col: int,
    source_name: str,
) -> tuple[str, int, int, int]:
    """Decode an M escape sequence like ``#(lf)`` at position ``i`` (pointing at '#').

    Returns ``(decoded_char, new_i, new_line, new_col)``.
    """
    end = source.find(")", i + 2)
    if end == -1:
        raise ParseError(
            make_diagnostic(
                "M_UNTERMINATED_ESCAPE",
                "Unterminated escape sequence (expected '#(code)')",
                source=source_name,
                line=line,
                column=col,
            )
        )
    code = source[i + 2 : end]
    if code not in _M_ESCAPE_CODES:
        raise ParseError(
            make_diagnostic(
                "M_UNKNOWN_ESCAPE",
                f"Unknown escape sequence '#({code})' (supported: #(lf), #(cr), #(tab), #(#))",
                source=source_name,
                line=line,
                column=col,
            )
        )
    new_i = end + 1
    for k in range(i, new_i):
        if source[k] == "\n":
            line += 1
            col = 1
        else:
            col += 1
    return _M_ESCAPE_CODES[code], new_i, line, col


def _tokenize(source: str, source_name: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(source)
    line = 1
    col = 1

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
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_line, start_col = line, col
            i += 2
            col += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                i += 1
            if i + 1 >= n:
                raise ParseError(
                    make_diagnostic(
                        "M_UNTERMINATED_COMMENT",
                        "Unterminated block comment",
                        source=source_name,
                        line=start_line,
                        column=start_col,
                    )
                )
            i += 2
            col += 2
            continue
        if ch == "#" and i + 1 < n and source[i + 1] == '"':
            start_line, start_col = line, col
            i += 2
            col += 2
            chars: list[str] = []
            while i < n:
                c = source[i]
                if c == "#" and i + 1 < n and source[i + 1] == "(":
                    decoded, i, line, col = _consume_escape(source, i, line, col, source_name)
                    chars.append(decoded)
                    continue
                if c == '"':
                    if i + 1 < n and source[i + 1] == '"':
                        chars.append('"')
                        i += 2
                        col += 2
                        continue
                    i += 1
                    col += 1
                    tokens.append(_Token("QIDENT", "".join(chars), start_line, start_col))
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
                        "M_UNTERMINATED_IDENT",
                        "Unterminated quoted identifier",
                        source=source_name,
                        line=start_line,
                        column=start_col,
                    )
                )
            continue
        if ch == "#" and i + 1 < n and (source[i + 1].isalpha() or source[i + 1] == "_"):
            start_line, start_cl = line, col
            start = i
            i += 2
            col += 2
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            tokens.append(_Token("IDENT", source[start:i], start_line, start_cl))
            continue
        if ch == '"':
            start_line, start_col = line, col
            i += 1
            col += 1
            chars = []
            while i < n:
                c = source[i]
                if c == "#" and i + 1 < n and source[i + 1] == "(":
                    decoded, i, line, col = _consume_escape(source, i, line, col, source_name)
                    chars.append(decoded)
                    continue
                if c == '"':
                    if i + 1 < n and source[i + 1] == '"':
                        chars.append('"')
                        i += 2
                        col += 2
                        continue
                    i += 1
                    col += 1
                    tokens.append(_Token("STRING", "".join(chars), start_line, start_col))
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
                        "M_UNTERMINATED_STRING",
                        "Unterminated string literal",
                        source=source_name,
                        line=start_line,
                        column=start_col,
                    )
                )
            continue
        if ch.isdigit():
            start_line, start_col = line, col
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
                exp_idx = i + 1
                if exp_idx < n and source[exp_idx] in "+-":
                    exp_idx += 1
                if exp_idx < n and source[exp_idx].isdigit():
                    while exp_idx < n and source[exp_idx].isdigit():
                        exp_idx += 1
                    col += exp_idx - i
                    i = exp_idx
            tokens.append(_Token("NUMBER", source[start:i], start_line, start_col))
            continue
        if ch.isalpha() or ch == "_":
            start_line, start_col = line, col
            start = i
            while i < n and (source[i].isalnum() or source[i] in "_."):
                # Stop before a trailing dot not followed by an identifier character.
                if source[i] == "." and (
                    i + 1 >= n or not (source[i + 1].isalpha() or source[i + 1] == "_")
                ):
                    break
                i += 1
                col += 1
            word = source[start:i]
            kind = "KEYWORD" if word in _KEYWORDS else "IDENT"
            tokens.append(_Token(kind, word, start_line, start_col))
            continue
        two = source[i : i + 2]
        if two in {"<>", "<=", ">="}:
            tokens.append(_Token("OP", two, line, col))
            i += 2
            col += 2
            continue
        if ch in "(){}[],;=+-*/<>":
            tokens.append(_Token("OP", ch, line, col))
            i += 1
            col += 1
            continue
        raise ParseError(
            make_diagnostic(
                "M_UNEXPECTED_CHAR",
                f"Unexpected character {ch!r}",
                source=source_name,
                line=line,
                column=col,
            )
        )

    tokens.append(_Token("EOF", "", line, col))
    return tokens


class _MParser:
    def __init__(self, tokens: list[_Token], source_name: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source_name = source_name
        self._expr_depth = 0

    def _enter_expr(self) -> None:
        self._expr_depth += 1
        if self._expr_depth > _MAX_EXPR_DEPTH:
            tok = self._peek()
            raise ParseError(
                make_diagnostic(
                    "M_EXPRESSION_TOO_DEEP",
                    f"Expression nesting exceeds maximum depth of {_MAX_EXPR_DEPTH}",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )

    def _leave_expr(self) -> None:
        self._expr_depth -= 1

    def _parse_number_token(self, tok: _Token) -> int | float:
        raw = tok.value
        if "." in raw or "e" in raw or "E" in raw:
            try:
                val = float(raw)
            except ValueError as exc:
                raise ParseError(
                    make_diagnostic(
                        "M_INVALID_NUMBER",
                        f"Invalid numeric literal {raw!r}",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                ) from exc
            if not math.isfinite(val):
                raise ParseError(
                    make_diagnostic(
                        "M_INVALID_NUMBER",
                        f"Non-finite numeric literal {raw!r}",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
            return val
        try:
            return int(raw)
        except ValueError as exc:
            raise ParseError(
                make_diagnostic(
                    "M_INVALID_NUMBER",
                    f"Invalid integer literal: {exc}",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            ) from exc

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
                    "M_SYNTAX_ERROR",
                    f"Expected {expected}, got {tok.value!r} ({tok.kind})",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        return self._advance()

    def _match(self, kind: str, value: str | None = None) -> _Token | None:
        tok = self._peek()
        if tok.kind == kind and (value is None or tok.value == value):
            return self._advance()
        return None

    def parse_document(self, default_pipeline: str) -> EtlIR:
        if self._match("KEYWORD", "section") is not None:
            self._expect_name()
            self._expect("OP", ";")
            pipelines: list[EtlPipeline] = []
            seen_pipelines: set[str] = set()
            while self._peek().kind != "EOF":
                self._expect("KEYWORD", "shared")
                name_tok = self._peek()
                name = self._expect_name()
                if name in seen_pipelines:
                    raise ParseError(
                        make_diagnostic(
                            "M_DUPLICATE_PIPELINE",
                            f"Duplicate shared query '{name}' in section",
                            source=self._source_name,
                            line=name_tok.line,
                            column=name_tok.column,
                        )
                    )
                seen_pipelines.add(name)
                self._expect("OP", "=")
                steps = self._parse_let_block()
                self._expect("OP", ";")
                pipelines.append(EtlPipeline(name=name, steps=steps))
            if not pipelines:
                raise ParseError(
                    make_diagnostic(
                        "M_EMPTY_SECTION",
                        "Section contains no shared queries",
                        source=self._source_name,
                        line=self._peek().line,
                        column=self._peek().column,
                    )
                )
            return EtlIR(pipelines=tuple(pipelines))

        steps = self._parse_let_block()
        if self._peek().kind != "EOF":
            tok = self._peek()
            raise ParseError(
                make_diagnostic(
                    "M_TRAILING_TOKENS",
                    f"Unexpected trailing token {tok.value!r}",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        return EtlIR(pipelines=(EtlPipeline(name=default_pipeline, steps=steps),))

    def _expect_name(self) -> str:
        tok = self._peek()
        if tok.kind in {"IDENT", "QIDENT"}:
            return self._advance().value
        raise ParseError(
            make_diagnostic(
                "M_SYNTAX_ERROR",
                f"Expected identifier, got {tok.value!r}",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _parse_let_block(self) -> tuple[EtlStep, ...]:
        self._expect("KEYWORD", "let")
        steps_by_name: dict[str, EtlStep | None] = {}
        input_of: dict[str, str | None] = {}
        binding_toks: dict[str, _Token] = {}
        ordered_names: list[str] = []
        # Only the immediately preceding NestedJoin may be expanded.
        pending_join: tuple[str, str, JoinStep, _Token] | None = None
        # Direct file-source bindings that can be navigated (Excel.Workbook/Csv.Document).
        navigable_sources: set[str] = set()
        # Source-like bindings usable as Table.PromoteHeaders reference targets.
        source_names: set[str] = set()

        while True:
            name_tok = self._peek()
            if name_tok.kind not in {"IDENT", "QIDENT"}:
                raise ParseError(
                    make_diagnostic(
                        "M_SYNTAX_ERROR",
                        f"Expected step name in let block, got {name_tok.value!r}",
                        source=self._source_name,
                        line=name_tok.line,
                        column=name_tok.column,
                    )
                )
            step_name = self._advance().value
            if step_name in binding_toks:
                raise ParseError(
                    make_diagnostic(
                        "M_DUPLICATE_STEP",
                        f"Duplicate step binding '{step_name}' in let block",
                        source=self._source_name,
                        line=name_tok.line,
                        column=name_tok.column,
                    )
                )
            binding_toks[step_name] = name_tok
            self._expect("OP", "=")
            rhs_tok = self._peek()
            if (
                rhs_tok.kind in {"IDENT", "QIDENT"}
                and self._peek(1).kind == "OP"
                and self._peek(1).value in {"{", "["}
            ):
                pending_join = None
                base_name = self._parse_source_navigation(
                    step_name,
                    steps_by_name,
                    navigable_sources,
                    source_names,
                )
                steps_by_name[step_name] = None
                input_of[step_name] = base_name
                ordered_names.append(step_name)
            else:
                is_file_source = rhs_tok.kind == "IDENT" and rhs_tok.value in {
                    "Excel.Workbook",
                    "Csv.Document",
                }
                parsed = self._parse_step_rhs(pending_join, source_names)
                if isinstance(parsed, _ParsedNestedJoin):
                    pending_join = (step_name, parsed.nested_col, parsed.step, parsed.token)
                    steps_by_name[step_name] = parsed.step
                    input_of[step_name] = parsed.input_name
                    ordered_names.append(step_name)
                elif isinstance(parsed, _ParsedExpand):
                    pending_join = None
                    steps_by_name[parsed.join_name] = None
                    steps_by_name[step_name] = parsed.step
                    input_of[step_name] = parsed.join_name
                    ordered_names.append(step_name)
                elif isinstance(parsed, _IdentityRef):
                    pending_join = None
                    if parsed.name not in steps_by_name:
                        raise ParseError(
                            make_diagnostic(
                                "M_UNKNOWN_STEP",
                                f"Identity reference '{parsed.name}' is not defined",
                                source=self._source_name,
                                line=rhs_tok.line,
                                column=rhs_tok.column,
                            )
                        )
                    steps_by_name[step_name] = None
                    input_of[step_name] = parsed.name
                    ordered_names.append(step_name)
                else:
                    pending_join = None
                    step = parsed.step
                    if isinstance(step, LiteralTableStep) and ordered_names:
                        raise UnsupportedSemanticsError(
                            make_diagnostic(
                                "M_UNSUPPORTED_FROM_ROWS",
                                "Literal table step (Table.FromRows / #table) must be the first step of the pipeline",
                                source=self._source_name,
                                line=rhs_tok.line,
                                column=rhs_tok.column,
                            )
                        )
                    if isinstance(step, (SourceStep, ConcatStep)) and ordered_names:
                        raise UnsupportedSemanticsError(
                            make_diagnostic(
                                "M_NON_LINEAR_PIPELINE",
                                f"Head step '{step_name}' must be the first binding in the let block",
                                source=self._source_name,
                                line=rhs_tok.line,
                                column=rhs_tok.column,
                            )
                        )
                    steps_by_name[step_name] = step
                    input_of[step_name] = parsed.input_name
                    ordered_names.append(step_name)
                    if is_file_source and isinstance(step, SourceStep):
                        navigable_sources.add(step_name)
                        source_names.add(step_name)
            if self._match("OP", ",") is None:
                break

        self._expect("KEYWORD", "in")
        res_tok = self._peek()
        result_name = self._expect_name()
        if result_name not in binding_toks:
            raise ParseError(
                make_diagnostic(
                    "M_UNKNOWN_STEP",
                    f"Result step '{result_name}' is not defined in let block",
                    source=self._source_name,
                    line=res_tok.line,
                    column=res_tok.column,
                )
            )
        for sname in ordered_names:
            inp = input_of[sname]
            if inp is not None and inp not in binding_toks:
                btok = binding_toks[sname]
                raise ParseError(
                    make_diagnostic(
                        "M_UNKNOWN_STEP",
                        f"Step '{sname}' references undefined input step '{inp}'",
                        source=self._source_name,
                        line=btok.line,
                        column=btok.column,
                    )
                )

        chain_rev: list[str] = []
        visited: set[str] = set()
        curr: str | None = result_name
        while curr is not None:
            if curr in visited:
                btok = binding_toks[curr]
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_NON_LINEAR_PIPELINE",
                        f"Cyclic step reference involving '{curr}' in let block",
                        source=self._source_name,
                        line=btok.line,
                        column=btok.column,
                    )
                )
            visited.add(curr)
            chain_rev.append(curr)
            curr = input_of[curr]
        chain = list(reversed(chain_rev))
        if chain != ordered_names:
            unreferenced = [n for n in ordered_names if n not in visited]
            diag_tok = binding_toks[unreferenced[0]] if unreferenced else res_tok
            msg = (
                f"Dead or branching step binding '{unreferenced[0]}' in let block"
                if unreferenced
                else "Steps in let block must form a linear chain in definition order ending at the 'in' expression"
            )
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_NON_LINEAR_PIPELINE",
                    msg,
                    source=self._source_name,
                    line=diag_tok.line,
                    column=diag_tok.column,
                )
            )

        final_steps: list[EtlStep] = []
        for sname in chain:
            step_opt = steps_by_name[sname]
            if step_opt is not None:
                final_steps.append(step_opt)
        if not final_steps or not isinstance(
            final_steps[0], (SourceStep, LiteralTableStep, ConcatStep)
        ):
            head_tok = binding_toks[ordered_names[0]]
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_NON_LINEAR_PIPELINE",
                    "Pipeline must start with a source, Table.FromRows, #table, or Table.Combine step",
                    source=self._source_name,
                    line=head_tok.line,
                    column=head_tok.column,
                )
            )
        return tuple(final_steps)

    def _parse_sheet_navigation_suffix(self, anchor_tok: _Token, target_label: str) -> str:
        """Parse ``{[Item="X",Kind="Sheet"]}[Data]`` and return the sheet name."""
        opener = self._advance()
        if opener.value == "[":
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_NAVIGATION",
                    f"Field access on '{target_label}' is not supported; expected record navigation "
                    f'like {target_label}{{[Item="Sheet",Kind="Sheet"]}}[Data]',
                    source=self._source_name,
                    line=opener.line,
                    column=opener.column,
                )
            )
        if self._peek().kind != "OP" or self._peek().value != "[":
            tok = self._peek()
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_NAVIGATION",
                    "Index-based navigation is not supported; use the record form "
                    '{[Item="Sheet",Kind="Sheet"]}[Data]',
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        self._expect("OP", "[")
        item: str | None = None
        kind_val: str | None = None
        while True:
            key_tok = self._expect("IDENT")
            self._expect("OP", "=")
            val_tok = self._expect("STRING")
            if key_tok.value == "Item":
                item = val_tok.value
            elif key_tok.value == "Kind":
                if val_tok.value != "Sheet":
                    raise UnsupportedSemanticsError(
                        make_diagnostic(
                            "M_UNSUPPORTED_NAVIGATION",
                            f'Only Kind="Sheet" navigation is supported, got Kind={val_tok.value!r}',
                            source=self._source_name,
                            line=val_tok.line,
                            column=val_tok.column,
                        )
                    )
                kind_val = val_tok.value
            else:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_NAVIGATION",
                        f"Unsupported navigation key '{key_tok.value}' (only Item and Kind are supported)",
                        source=self._source_name,
                        line=key_tok.line,
                        column=key_tok.column,
                    )
                )
            if self._match("OP", ",") is None:
                break
        self._expect("OP", "]")
        self._expect("OP", "}")
        if self._peek().kind != "OP" or self._peek().value != "[":
            tok = self._peek()
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_NAVIGATION",
                    "Expected [Data] after the navigation record",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        self._expect("OP", "[")
        data_tok = self._expect("IDENT")
        if data_tok.value != "Data":
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_NAVIGATION",
                    f"Expected [Data] after the navigation record, got [{data_tok.value}]",
                    source=self._source_name,
                    line=data_tok.line,
                    column=data_tok.column,
                )
            )
        self._expect("OP", "]")
        if item is None:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_NAVIGATION",
                    'Navigation record must contain an Item="..." key',
                    source=self._source_name,
                    line=anchor_tok.line,
                    column=anchor_tok.column,
                )
            )
        if kind_val != "Sheet":
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_NAVIGATION",
                    'Navigation record must specify Kind="Sheet"',
                    source=self._source_name,
                    line=anchor_tok.line,
                    column=anchor_tok.column,
                )
            )
        return item

    def _parse_source_navigation(
        self,
        step_name: str,
        steps_by_name: dict[str, EtlStep | None],
        navigable_sources: set[str],
        source_names: set[str],
    ) -> str:
        """Parse ``Name = Base{[Item="X",Kind="Sheet"]}[Data]`` source navigation.

        The navigated sheet replaces the base binding's SourceStep in place and
        the navigation binding itself contributes no additional step.
        """
        base_tok = self._peek()
        base_name = self._expect_name()
        item = self._parse_sheet_navigation_suffix(base_tok, base_name)
        if base_name not in navigable_sources:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_NAVIGATION",
                    f"Navigation target '{base_name}' is not a file source binding "
                    "(Excel.Workbook/Csv.Document)",
                    source=self._source_name,
                    line=base_tok.line,
                    column=base_tok.column,
                )
            )
        base_step = steps_by_name[base_name]
        if not isinstance(base_step, SourceStep):
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_NAVIGATION",
                    f"Navigation target '{base_name}' does not hold a source step",
                    source=self._source_name,
                    line=base_tok.line,
                    column=base_tok.column,
                )
            )
        if base_step.sheet is not None:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_NAVIGATION",
                    f"Source binding '{base_name}' is already navigated; multiple sheet "
                    "navigations from one source are outside the safe subset",
                    source=self._source_name,
                    line=base_tok.line,
                    column=base_tok.column,
                )
            )
        new_step = SourceStep(op="source", format=base_step.format, path=base_step.path, sheet=item)
        steps_by_name[base_name] = new_step
        source_names.add(step_name)
        return base_name

    def _parse_step_rhs(
        self,
        pending_join: tuple[str, str, JoinStep, _Token] | None,
        source_names: set[str],
    ) -> _ParsedStep | _ParsedNestedJoin | _ParsedExpand | _IdentityRef:
        tok = self._peek()
        if tok.kind != "IDENT":
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_STEP",
                    f"Unsupported step expression starting with {tok.value!r}",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        func_name = tok.value

        if func_name in _M_CLOUD_SOURCE_FUNCS:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_CLOUD_SOURCE",
                    f"Cloud/external source '{func_name}' is outside the safe subset; "
                    "download the data manually and reference a local file via "
                    "File.Contents instead",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        if func_name == "Parquet.Document":
            return _ParsedStep(input_name=None, step=self._parse_parquet_source())
        if func_name == "Csv.Document":
            return _ParsedStep(input_name=None, step=self._parse_csv_source())
        if func_name == "Excel.Workbook":
            return _ParsedStep(input_name=None, step=self._parse_excel_source())
        if func_name == "Table.PromoteHeaders":
            promoted = self._parse_promote_headers(source_names)
            if isinstance(promoted, _IdentityRef):
                return promoted
            return _ParsedStep(input_name=None, step=promoted)
        if func_name == "Table.SelectColumns":
            return self._parse_select_columns()
        if func_name == "Table.SelectRows":
            return self._parse_select_rows()
        if func_name == "Table.TransformColumnTypes":
            return self._parse_transform_types()
        if func_name == "Table.AddColumn":
            return self._parse_add_column()
        if func_name == "Table.NestedJoin":
            return self._parse_nested_join()
        if func_name == "Table.ExpandTableColumn":
            return self._parse_expand_table_column(pending_join)
        if func_name == "Table.Group":
            return self._parse_group()
        if func_name == "Table.Sort":
            return self._parse_sort()
        if func_name == "Table.RenameColumns":
            return self._parse_rename_columns()
        if func_name == "Table.RemoveColumns":
            return self._parse_remove_columns()
        if func_name == "Table.Distinct":
            return self._parse_distinct()
        if func_name == "Table.ReplaceValue":
            return self._parse_replace_value()
        if func_name == "Table.FromRows":
            return _ParsedStep(input_name=None, step=self._parse_from_rows())
        if func_name == "#table":
            return _ParsedStep(input_name=None, step=self._parse_hash_table())
        if func_name == "Table.Combine":
            return _ParsedStep(input_name=None, step=self._parse_combine())

        raise UnsupportedSemanticsError(
            make_diagnostic(
                "M_UNSUPPORTED_FUNCTION",
                f"Unsupported Power Query M function '{func_name}'",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
                hint="Supported functions: Parquet/Csv/Excel source, FromRows, #table, Combine, SelectColumns, RenameColumns, RemoveColumns, Distinct, ReplaceValue(null/ReplaceText), SelectRows, TransformColumnTypes, AddColumn, NestedJoin, ExpandTableColumn, Group, Sort",
            )
        )

    def _parse_file_contents(self) -> str:
        tok = self._peek()
        if tok.kind == "IDENT" and tok.value in _M_CLOUD_SOURCE_FUNCS:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_CLOUD_SOURCE",
                    f"Cloud/external source '{tok.value}' is outside the safe subset; "
                    "download the data manually and reference a local file via "
                    "File.Contents instead",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        self._expect("IDENT", "File.Contents")
        self._expect("OP", "(")
        path_tok = self._expect("STRING")
        self._expect("OP", ")")
        return path_tok.value

    def _parse_parquet_source(self) -> SourceStep:
        self._expect("IDENT", "Parquet.Document")
        self._expect("OP", "(")
        path = self._parse_file_contents()
        self._expect("OP", ")")
        return SourceStep(op="source", format="parquet", path=path)

    def _parse_csv_source(self) -> SourceStep:
        self._expect("IDENT", "Csv.Document")
        self._expect("OP", "(")
        path = self._parse_file_contents()
        arg_idx = 1
        while self._match("OP", ",") is not None:
            arg_idx += 1
            tok = self._peek()
            if self._match("KEYWORD", "null") is not None:
                continue
            if arg_idx == 2 and self._match("OP", "[") is not None:
                if self._match("OP", "]") is None:
                    while True:
                        key_tok = self._expect("IDENT")
                        self._expect("OP", "=")
                        if key_tok.value == "Delimiter":
                            val_tok = self._peek()
                            if val_tok.kind == "STRING" and val_tok.value == ",":
                                self._advance()
                            else:
                                raise UnsupportedSemanticsError(
                                    make_diagnostic(
                                        "M_UNSUPPORTED_CSV_OPTION",
                                        'Only default Delimiter="," is supported in Csv.Document, '
                                        f"got {val_tok.value!r}",
                                        source=self._source_name,
                                        line=val_tok.line,
                                        column=val_tok.column,
                                    )
                                )
                        else:
                            raise UnsupportedSemanticsError(
                                make_diagnostic(
                                    "M_UNSUPPORTED_CSV_OPTION",
                                    f"Unsupported Csv.Document option '{key_tok.value}'",
                                    source=self._source_name,
                                    line=key_tok.line,
                                    column=key_tok.column,
                                )
                            )
                        if self._match("OP", ",") is None:
                            break
                    self._expect("OP", "]")
                continue
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_CSV_OPTION",
                    f"Unsupported Csv.Document option starting with {tok.value!r}",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        self._expect("OP", ")")
        return SourceStep(op="source", format="csv", path=path)

    def _parse_excel_source(self) -> SourceStep:
        tok = self._expect("IDENT", "Excel.Workbook")
        self._expect("OP", "(")
        path = self._parse_file_contents()
        while self._match("OP", ",") is not None:
            self._skip_balanced_arg()
        self._expect("OP", ")")
        sheet: str | None = None
        if self._peek().kind == "OP" and self._peek().value in {"{", "["}:
            sheet = self._parse_sheet_navigation_suffix(tok, "Excel.Workbook(...)")
        return SourceStep(op="source", format="excel", path=path, sheet=sheet)

    def _parse_promote_headers(self, source_names: set[str]) -> SourceStep | _IdentityRef:
        self._expect("IDENT", "Table.PromoteHeaders")
        self._expect("OP", "(")
        inner = self._peek()
        if inner.kind == "IDENT" and inner.value == "Csv.Document":
            source = self._parse_csv_source()
        elif inner.kind == "IDENT" and inner.value == "Excel.Workbook":
            source = self._parse_excel_source()
        elif inner.kind in {"IDENT", "QIDENT"} and inner.value in source_names:
            # Reference form: Table.PromoteHeaders(<source binding>, ...) is an
            # identity because headers are already handled by the SourceStep.
            ref_name = self._advance().value
            if self._match("OP", ",") is not None:
                self._skip_balanced_arg()
            self._expect("OP", ")")
            return _IdentityRef(name=ref_name)
        else:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_PROMOTE_HEADERS",
                    "Table.PromoteHeaders is only supported directly wrapping Csv.Document "
                    f"or Excel.Workbook, or referencing a source binding, got {inner.value!r}",
                    source=self._source_name,
                    line=inner.line,
                    column=inner.column,
                )
            )
        if self._match("OP", ",") is not None:
            self._skip_balanced_arg()
        self._expect("OP", ")")
        return source

    def _skip_balanced_arg(self) -> None:
        depth = 0
        while True:
            tok = self._peek()
            if tok.kind == "EOF":
                break
            if depth == 0 and tok.kind == "OP" and tok.value in {",", ")"}:
                break
            if tok.kind == "OP" and tok.value in {"(", "[", "{"}:
                depth += 1
            elif tok.kind == "OP" and tok.value in {")", "]", "}"}:
                depth -= 1
            self._advance()

    def _parse_string_list(self) -> tuple[str, ...]:
        self._expect("OP", "{")
        items: list[str] = []
        if self._match("OP", "}") is not None:
            return ()
        while True:
            items.append(self._expect("STRING").value)
            if self._match("OP", ",") is None:
                break
        self._expect("OP", "}")
        return tuple(items)

    def _parse_select_columns(self) -> _ParsedStep:
        self._expect("IDENT", "Table.SelectColumns")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        cols = self._parse_string_list()
        self._expect("OP", ")")
        return _ParsedStep(input_name=input_name, step=SelectColumnsStep(op="select", columns=cols))

    def _parse_select_rows(self) -> _ParsedStep:
        self._expect("IDENT", "Table.SelectRows")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        self._expect("KEYWORD", "each")
        pred = self._parse_expr()
        self._expect("OP", ")")
        return _ParsedStep(input_name=input_name, step=FilterRowsStep(op="filter", predicate=pred))

    def _parse_m_type(self) -> DataType:
        start = self._peek()
        if start.kind == "KEYWORD" and start.value == "type":
            self._advance()
            kind_tok = self._expect("IDENT")
            key = f"type {kind_tok.value}"
        else:
            key = self._expect("IDENT").value
        if key not in _M_TYPE_MAP:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_TYPE",
                    f"Unsupported Power Query M type '{key}'",
                    source=self._source_name,
                    line=start.line,
                    column=start.column,
                )
            )
        return _M_TYPE_MAP[key]

    def _parse_transform_types(self) -> _ParsedStep:
        self._expect("IDENT", "Table.TransformColumnTypes")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        self._expect("OP", "{")
        casts: list[ColumnCast] = []
        seen_cols: set[str] = set()
        if self._match("OP", "}") is None:
            while True:
                self._expect("OP", "{")
                col_tok = self._expect("STRING")
                col_name = col_tok.value
                if col_name in seen_cols:
                    raise ParseError(
                        make_diagnostic(
                            "M_DUPLICATE_COLUMN",
                            f"Duplicate column '{col_name}' in Table.TransformColumnTypes",
                            source=self._source_name,
                            line=col_tok.line,
                            column=col_tok.column,
                        )
                    )
                seen_cols.add(col_name)
                self._expect("OP", ",")
                dtype = self._parse_m_type()
                self._expect("OP", "}")
                casts.append(ColumnCast(column=col_name, data_type=dtype))
                if self._match("OP", ",") is None:
                    break
            self._expect("OP", "}")
        if self._match("OP", ",") is not None:
            self._expect("STRING")
        self._expect("OP", ")")
        return _ParsedStep(
            input_name=input_name, step=CastColumnsStep(op="cast", casts=tuple(casts))
        )

    def _parse_add_column(self) -> _ParsedStep:
        self._expect("IDENT", "Table.AddColumn")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        col_name = self._expect("STRING").value
        self._expect("OP", ",")
        self._expect("KEYWORD", "each")
        expr = self._parse_expr()
        if self._match("OP", ",") is not None:
            _ = self._parse_m_type()
        self._expect("OP", ")")
        return _ParsedStep(
            input_name=input_name, step=AddColumnStep(op="add_column", name=col_name, expr=expr)
        )

    def _parse_nested_join(self) -> _ParsedNestedJoin:
        tok = self._expect("IDENT", "Table.NestedJoin")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        left_on = self._parse_string_list()
        self._expect("OP", ",")
        right_pipeline = self._expect_name()
        self._expect("OP", ",")
        right_on = self._parse_string_list()
        self._expect("OP", ",")
        new_col = self._expect("STRING").value
        how: JoinKind = "left"
        if self._match("OP", ",") is not None:
            jk_tok = self._expect("IDENT")
            if jk_tok.value not in _M_JOIN_KIND_MAP:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_JOIN_KIND",
                        f"Unsupported join kind '{jk_tok.value}'",
                        source=self._source_name,
                        line=jk_tok.line,
                        column=jk_tok.column,
                    )
                )
            how = _M_JOIN_KIND_MAP[jk_tok.value]
        self._expect("OP", ")")
        join_step = JoinStep(
            op="join",
            right_pipeline=right_pipeline,
            left_on=left_on,
            right_on=right_on,
            how=how,
            right_columns=None,
        )
        return _ParsedNestedJoin(
            input_name=input_name, nested_col=new_col, step=join_step, token=tok
        )

    def _parse_expand_table_column(
        self,
        pending_join: tuple[str, str, JoinStep, _Token] | None,
    ) -> _ParsedExpand:
        tok = self._expect("IDENT", "Table.ExpandTableColumn")
        self._expect("OP", "(")
        prev_name = self._expect_name()
        self._expect("OP", ",")
        nested_col = self._expect("STRING").value
        self._expect("OP", ",")
        col_names = self._parse_string_list()
        if self._match("OP", ",") is not None:
            new_names = self._parse_string_list()
            if new_names != col_names:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_EXPAND_RENAME",
                        "Renaming columns inside Table.ExpandTableColumn is outside the safe subset",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
        self._expect("OP", ")")
        if pending_join is None or prev_name != pending_join[0]:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_ORPHAN_EXPAND",
                    f"Table.ExpandTableColumn must immediately follow Table.NestedJoin (got '{prev_name}')",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        _, expected_col, join_step, _ = pending_join
        if nested_col != expected_col:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_EXPAND_COLUMN_MISMATCH",
                    f"Expected to expand nested column '{expected_col}', got '{nested_col}'",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        return _ParsedExpand(
            join_name=prev_name,
            step=JoinStep(
                op="join",
                right_pipeline=join_step.right_pipeline,
                left_on=join_step.left_on,
                right_on=join_step.right_on,
                how=join_step.how,
                right_columns=col_names,
            ),
        )

    def _parse_group(self) -> _ParsedStep:
        self._expect("IDENT", "Table.Group")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        keys = self._parse_string_list()
        self._expect("OP", ",")
        self._expect("OP", "{")
        aggs: list[AggregationSpec] = []
        if self._match("OP", "}") is None:
            while True:
                self._expect("OP", "{")
                alias = self._expect("STRING").value
                self._expect("OP", ",")
                self._expect("KEYWORD", "each")
                agg = self._parse_agg_expr(alias)
                if self._match("OP", ",") is not None:
                    _ = self._parse_m_type()
                self._expect("OP", "}")
                aggs.append(agg)
                if self._match("OP", ",") is None:
                    break
            self._expect("OP", "}")
        self._expect("OP", ")")
        return _ParsedStep(
            input_name=input_name,
            step=GroupByStep(op="group_by", keys=keys, aggregations=tuple(aggs)),
        )

    def _parse_agg_expr(self, alias: str) -> AggregationSpec:
        tok = self._expect("IDENT")
        if tok.value == "Table.RowCount":
            self._expect("OP", "(")
            self._expect("IDENT", "_")
            self._expect("OP", ")")
            return AggregationSpec(alias=alias, func="count", column=None)
        if tok.value == "List.Count":
            self._expect("OP", "(")
            inner = self._expect("IDENT", "List.Distinct")
            _ = inner
            self._expect("OP", "(")
            col_name = self._parse_column_ref().name
            self._expect("OP", ")")
            self._expect("OP", ")")
            return AggregationSpec(alias=alias, func="n_unique", column=col_name)
        if tok.value in _M_LIST_AGG_MAP:
            self._expect("OP", "(")
            col_name = self._parse_column_ref().name
            self._expect("OP", ")")
            return AggregationSpec(alias=alias, func=_M_LIST_AGG_MAP[tok.value], column=col_name)
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "M_UNSUPPORTED_AGG",
                f"Unsupported aggregation function '{tok.value}' in Table.Group",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _parse_sort(self) -> _ParsedStep:
        self._expect("IDENT", "Table.Sort")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        self._expect("OP", "{")
        keys: list[SortKey] = []
        if self._match("OP", "}") is None:
            while True:
                self._expect("OP", "{")
                col = self._expect("STRING").value
                self._expect("OP", ",")
                order_tok = self._expect("IDENT")
                if order_tok.value == "Order.Ascending":
                    descending = False
                elif order_tok.value == "Order.Descending":
                    descending = True
                else:
                    raise UnsupportedSemanticsError(
                        make_diagnostic(
                            "M_UNSUPPORTED_SORT_ORDER",
                            f"Unsupported sort order '{order_tok.value}'",
                            source=self._source_name,
                            line=order_tok.line,
                            column=order_tok.column,
                        )
                    )
                self._expect("OP", "}")
                keys.append(SortKey(column=col, descending=descending))
                if self._match("OP", ",") is None:
                    break
            self._expect("OP", "}")
        self._expect("OP", ")")
        return _ParsedStep(input_name=input_name, step=SortStep(op="sort", by=tuple(keys)))

    def _parse_rename_columns(self) -> _ParsedStep:
        self._expect("IDENT", "Table.RenameColumns")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        self._expect("OP", "{")
        pairs: list[ColumnRename] = []
        seen_old: set[str] = set()
        if self._match("OP", "}") is None:
            while True:
                self._expect("OP", "{")
                old_tok = self._expect("STRING")
                old_name = old_tok.value
                if old_name in seen_old:
                    raise ParseError(
                        make_diagnostic(
                            "M_DUPLICATE_COLUMN",
                            f"Duplicate source column '{old_name}' in Table.RenameColumns",
                            source=self._source_name,
                            line=old_tok.line,
                            column=old_tok.column,
                        )
                    )
                seen_old.add(old_name)
                self._expect("OP", ",")
                new_name = self._expect("STRING").value
                self._expect("OP", "}")
                pairs.append(ColumnRename(old_name=old_name, new_name=new_name))
                if self._match("OP", ",") is None:
                    break
            self._expect("OP", "}")
        self._expect("OP", ")")
        return _ParsedStep(
            input_name=input_name, step=RenameColumnsStep(op="rename", mapping=tuple(pairs))
        )

    def _parse_remove_columns(self) -> _ParsedStep:
        self._expect("IDENT", "Table.RemoveColumns")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        cols = self._parse_string_list()
        self._expect("OP", ")")
        return _ParsedStep(input_name=input_name, step=DropColumnsStep(op="drop", columns=cols))

    def _parse_distinct(self) -> _ParsedStep:
        tok = self._expect("IDENT", "Table.Distinct")
        self._expect("OP", "(")
        input_name = self._expect_name()
        cols: tuple[str, ...] | None = None
        if self._match("OP", ",") is not None:
            cols = self._parse_string_list()
            if not cols:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_DISTINCT",
                        "Table.Distinct column list cannot be empty",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
        self._expect("OP", ")")
        return _ParsedStep(input_name=input_name, step=DistinctStep(op="distinct", columns=cols))

    def _parse_replace_value(self) -> _ParsedStep:
        tok = self._expect("IDENT", "Table.ReplaceValue")
        self._expect("OP", "(")
        input_name = self._expect_name()
        self._expect("OP", ",")
        old_expr = self._parse_expr()
        self._expect("OP", ",")
        new_expr = self._parse_expr()
        self._expect("OP", ",")
        replacer_tok = self._expect("IDENT")
        self._expect("OP", ",")
        cols = self._parse_string_list()
        self._expect("OP", ")")
        if replacer_tok.value == "Replacer.ReplaceValue":
            if not cols:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_REPLACE_VALUE",
                        "Table.ReplaceValue requires at least one target column",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
            if not (isinstance(old_expr, LiteralExpr) and old_expr.value is None):
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_REPLACE_VALUE",
                        "Table.ReplaceValue with Replacer.ReplaceValue is only supported "
                        "for replacing null values",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
            val: LiteralValue
            if isinstance(new_expr, LiteralExpr):
                val = new_expr.value
            elif (
                isinstance(new_expr, UnaryExpr)
                and new_expr.op == "neg"
                and isinstance(new_expr.operand, LiteralExpr)
                and isinstance(new_expr.operand.value, int | float)
                and not isinstance(new_expr.operand.value, bool)
            ):
                val = -new_expr.operand.value
            else:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_REPLACE_VALUE",
                        "Table.ReplaceValue replacement must be a literal value",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
            if val is None:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_REPLACE_VALUE",
                        "Table.ReplaceValue cannot replace null with null",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
            return _ParsedStep(
                input_name=input_name,
                step=FillNullStep(op="fill_null", columns=cols, value=val),
            )
        if replacer_tok.value == "Replacer.ReplaceText":
            if not cols:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_REPLACE_VALUE",
                        "Table.ReplaceValue requires at least one target column",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
            if not (isinstance(old_expr, LiteralExpr) and isinstance(old_expr.value, str)):
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_REPLACE_VALUE",
                        "Table.ReplaceValue with Replacer.ReplaceText requires a string "
                        "literal as the old value",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
            if not (isinstance(new_expr, LiteralExpr) and isinstance(new_expr.value, str)):
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_REPLACE_VALUE",
                        "Table.ReplaceValue with Replacer.ReplaceText requires a string "
                        "literal as the new value",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
            return _ParsedStep(
                input_name=input_name,
                step=ReplaceTextStep(
                    op="replace_text", columns=cols, old=old_expr.value, new=new_expr.value
                ),
            )
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "M_UNSUPPORTED_REPLACER",
                f"Unsupported replacer '{replacer_tok.value}' "
                "(expected Replacer.ReplaceValue or Replacer.ReplaceText)",
                source=self._source_name,
                line=replacer_tok.line,
                column=replacer_tok.column,
            )
        )

    def _parse_combine(self) -> ConcatStep:
        tok = self._expect("IDENT", "Table.Combine")
        self._expect("OP", "(")
        self._expect("OP", "{")
        names: list[str] = []
        if self._match("OP", "}") is None:
            while True:
                names.append(self._expect_name())
                if self._match("OP", ",") is None:
                    break
            self._expect("OP", "}")
        self._expect("OP", ")")
        if not names:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_COMBINE",
                    "Table.Combine requires at least one table",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        return ConcatStep(op="concat", pipelines=tuple(names))

    def _parse_from_rows(self) -> LiteralTableStep:
        tok = self._expect("IDENT", "Table.FromRows")
        self._expect("OP", "(")
        first = self._peek()
        if first.kind == "OP" and first.value == "{":
            # Literal form: Table.FromRows({{1, "a"}, {2, "b"}}, {"id", "name"})
            rows = self._parse_literal_rows()
            self._expect("OP", ",")
            columns = self._parse_string_list()
            if self._match("OP", ",") is not None:
                # Optional trailing type argument: skip it.
                self._skip_balanced_arg()
            self._expect("OP", ")")
            return self._build_literal_table(tok, columns, rows)
        if first.kind == "IDENT" and first.value == "Json.Document":
            # Embedded form (Power BI "Enter data" tables).
            columns, rows = self._parse_embedded_from_rows()
            self._expect("OP", ")")
            return self._build_literal_table(tok, columns, rows)
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "M_UNSUPPORTED_FROM_ROWS",
                "Table.FromRows requires a literal row list or an embedded "
                "Json.Document(Binary.Decompress(Binary.FromText(...))) payload",
                source=self._source_name,
                line=first.line,
                column=first.column,
            )
        )

    def _parse_hash_table(self) -> LiteralTableStep:
        tok = self._expect("IDENT", "#table")
        self._expect("OP", "(")
        first = self._peek()
        if first.kind == "OP" and first.value == "{":
            columns = self._parse_string_list()
        elif first.kind == "KEYWORD" and first.value in {"type", "let"}:
            columns = self._parse_table_type_columns()
        else:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_HASH_TABLE",
                    "#table requires a literal column list or 'type table [...]' as its first argument",
                    source=self._source_name,
                    line=first.line,
                    column=first.column,
                )
            )
        self._expect("OP", ",")
        rows_tok = self._peek()
        if rows_tok.kind != "OP" or rows_tok.value != "{":
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_HASH_TABLE",
                    "#table requires a literal row list as its second argument",
                    source=self._source_name,
                    line=rows_tok.line,
                    column=rows_tok.column,
                )
            )
        rows = self._parse_literal_rows()
        self._expect("OP", ")")
        return self._build_literal_table(tok, columns, rows)

    def _parse_literal_rows(self) -> list[list[LiteralValue]]:
        self._expect("OP", "{")
        rows: list[list[LiteralValue]] = []
        if self._match("OP", "}") is None:
            while True:
                self._expect("OP", "{")
                row: list[LiteralValue] = []
                if self._match("OP", "}") is None:
                    while True:
                        row.append(self._parse_literal_value())
                        if self._match("OP", ",") is None:
                            break
                    self._expect("OP", "}")
                rows.append(row)
                if self._match("OP", ",") is None:
                    break
            self._expect("OP", "}")
        return rows

    def _parse_literal_value(self) -> LiteralValue:
        tok = self._peek()
        neg = self._match("OP", "-") is not None
        if neg:
            tok = self._peek()
        if tok.kind == "NUMBER":
            self._advance()
            num = self._parse_number_token(tok)
            return -num if neg else num
        if neg:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_FROM_ROWS",
                    "Unary '-' is only supported before numeric literals in Table.FromRows",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        if tok.kind == "STRING":
            self._advance()
            return tok.value
        if tok.kind == "KEYWORD" and tok.value in {"true", "false", "null"}:
            self._advance()
            if tok.value == "true":
                return True
            if tok.value == "false":
                return False
            return None
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "M_UNSUPPORTED_FROM_ROWS",
                f"Unsupported literal value {tok.value!r} in Table.FromRows "
                "(only numbers, strings, true/false/null are supported)",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _parse_embedded_from_rows(self) -> tuple[tuple[str, ...], list[list[LiteralValue]]]:
        """Parse the Power BI embedded-table form of Table.FromRows.

        ``Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText(
        "<base64>", BinaryEncoding.Base64), Compression.Deflate))), <type expr>)``
        """
        self._expect("IDENT", "Json.Document")
        self._expect("OP", "(")
        self._expect("IDENT", "Binary.Decompress")
        self._expect("OP", "(")
        self._expect("IDENT", "Binary.FromText")
        self._expect("OP", "(")
        b64_tok = self._expect("STRING")
        self._expect("OP", ",")
        enc_tok = self._expect("IDENT")
        if enc_tok.value != "BinaryEncoding.Base64":
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_FROM_ROWS",
                    f"Unsupported binary encoding '{enc_tok.value}' "
                    "(expected BinaryEncoding.Base64)",
                    source=self._source_name,
                    line=enc_tok.line,
                    column=enc_tok.column,
                )
            )
        self._expect("OP", ")")
        self._expect("OP", ",")
        comp_tok = self._expect("IDENT")
        if comp_tok.value != "Compression.Deflate":
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_FROM_ROWS",
                    f"Unsupported compression '{comp_tok.value}' (expected Compression.Deflate)",
                    source=self._source_name,
                    line=comp_tok.line,
                    column=comp_tok.column,
                )
            )
        self._expect("OP", ")")
        self._expect("OP", ")")
        self._expect("OP", ",")
        columns = self._parse_table_type_columns()
        rows = self._decode_embedded_rows(b64_tok, columns)
        return columns, rows

    def _parse_table_type_columns(self) -> tuple[str, ...]:
        """Extract column names from a ``type table [Col = _t, ...]`` expression.

        The expression may be wrapped in ``let _t = ... in type table [...]``.
        """
        tok = self._peek()
        if tok.kind == "KEYWORD" and tok.value == "let":
            self._advance()
            depth = 0
            while True:
                t = self._peek()
                if t.kind == "EOF":
                    raise ParseError(
                        make_diagnostic(
                            "M_SYNTAX_ERROR",
                            "Unterminated let expression in table type declaration",
                            source=self._source_name,
                            line=t.line,
                            column=t.column,
                        )
                    )
                if t.kind == "KEYWORD" and t.value == "in" and depth == 0:
                    self._advance()
                    break
                if t.kind == "OP" and t.value in {"(", "[", "{"}:
                    depth += 1
                elif t.kind == "OP" and t.value in {")", "]", "}"}:
                    depth -= 1
                self._advance()
        self._expect("KEYWORD", "type")
        table_tok = self._expect("IDENT")
        if table_tok.value != "table":
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_FROM_ROWS",
                    f"Expected 'type table [...]' column declaration, got 'type {table_tok.value}'",
                    source=self._source_name,
                    line=table_tok.line,
                    column=table_tok.column,
                )
            )
        self._expect("OP", "[")
        columns: list[str] = []
        if self._match("OP", "]") is None:
            while True:
                name_tok = self._peek()
                if name_tok.kind not in {"IDENT", "QIDENT"}:
                    raise ParseError(
                        make_diagnostic(
                            "M_SYNTAX_ERROR",
                            "Expected column name in type table declaration, "
                            f"got {name_tok.value!r}",
                            source=self._source_name,
                            line=name_tok.line,
                            column=name_tok.column,
                        )
                    )
                columns.append(self._advance().value)
                self._expect("OP", "=")
                depth = 0
                while True:
                    t = self._peek()
                    if t.kind == "EOF":
                        raise ParseError(
                            make_diagnostic(
                                "M_SYNTAX_ERROR",
                                "Unterminated type table declaration",
                                source=self._source_name,
                                line=t.line,
                                column=t.column,
                            )
                        )
                    if depth == 0 and t.kind == "OP" and t.value in {",", "]"}:
                        break
                    if t.kind == "OP" and t.value in {"(", "[", "{"}:
                        depth += 1
                    elif t.kind == "OP" and t.value in {")", "]", "}"}:
                        depth -= 1
                    self._advance()
                if self._match("OP", ",") is None:
                    break
            self._expect("OP", "]")
        return tuple(columns)

    def _decode_embedded_rows(
        self, b64_tok: _Token, columns: tuple[str, ...]
    ) -> list[list[LiteralValue]]:
        try:
            compressed = base64.b64decode(b64_tok.value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_INVALID_EMBEDDED_TABLE",
                    f"Invalid base64 payload in Binary.FromText: {exc}",
                    source=self._source_name,
                    line=b64_tok.line,
                    column=b64_tok.column,
                )
            ) from exc
        try:
            raw = zlib.decompress(compressed, wbits=-15)
        except zlib.error as exc:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_INVALID_EMBEDDED_TABLE",
                    f"Invalid deflate payload in Binary.Decompress: {exc}",
                    source=self._source_name,
                    line=b64_tok.line,
                    column=b64_tok.column,
                )
            ) from exc

        def _reject_json_constant(const: str) -> object:
            raise ValueError(f"Non-finite JSON constant '{const}' is not allowed")

        try:
            data: object = json.loads(
                raw.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_INVALID_EMBEDDED_TABLE",
                    f"Invalid JSON payload in embedded table: {exc}",
                    source=self._source_name,
                    line=b64_tok.line,
                    column=b64_tok.column,
                )
            ) from exc
        if not isinstance(data, list):
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_INVALID_EMBEDDED_TABLE",
                    "Embedded table payload must be a JSON array of rows",
                    source=self._source_name,
                    line=b64_tok.line,
                    column=b64_tok.column,
                )
            )
        rows: list[list[LiteralValue]] = []
        for item in data:
            values: list[object]
            if isinstance(item, list):
                values = item
            elif isinstance(item, dict):
                values = [item.get(c) for c in columns]
            else:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_INVALID_EMBEDDED_TABLE",
                        "Each embedded table row must be a JSON array or object",
                        source=self._source_name,
                        line=b64_tok.line,
                        column=b64_tok.column,
                    )
                )
            rows.append([self._coerce_embedded_literal(v, b64_tok) for v in values])
        return rows

    def _coerce_embedded_literal(self, value: object, tok: _Token) -> LiteralValue:
        if isinstance(value, float) and not math.isfinite(value):
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_INVALID_EMBEDDED_TABLE",
                    f"Non-finite float value {value!r} in embedded table",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        if value is None or isinstance(value, bool | str | int | float):
            return value
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "M_INVALID_EMBEDDED_TABLE",
                f"Unsupported embedded table value {value!r} "
                "(only null/boolean/number/string are supported)",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )

    def _build_literal_table(
        self, tok: _Token, columns: tuple[str, ...], rows: list[list[LiteralValue]]
    ) -> LiteralTableStep:
        if len(set(columns)) != len(columns):
            raise ParseError(
                make_diagnostic(
                    "M_DUPLICATE_COLUMN",
                    "Duplicate column names in Table.FromRows",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        if not columns and rows:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "M_UNSUPPORTED_FROM_ROWS",
                    "Table.FromRows cannot have rows when no columns are declared",
                    source=self._source_name,
                    line=tok.line,
                    column=tok.column,
                )
            )
        width = len(columns)
        padded: list[tuple[LiteralValue, ...]] = []
        for row in rows:
            if len(row) > width:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "M_UNSUPPORTED_FROM_ROWS",
                        f"Table.FromRows row has {len(row)} values but only "
                        f"{width} columns are declared",
                        source=self._source_name,
                        line=tok.line,
                        column=tok.column,
                    )
                )
            padded.append(tuple(row) + (None,) * (width - len(row)))
        return LiteralTableStep(op="literal_table", columns=columns, rows=tuple(padded))

    def _parse_column_ref(self) -> ColumnRefExpr:
        self._expect("OP", "[")
        name_tok = self._peek()
        if name_tok.kind in {"IDENT", "QIDENT", "KEYWORD"}:
            name = self._advance().value
        else:
            raise ParseError(
                make_diagnostic(
                    "M_SYNTAX_ERROR",
                    f"Expected column name inside [...], got {name_tok.value!r}",
                    source=self._source_name,
                    line=name_tok.line,
                    column=name_tok.column,
                )
            )
        self._expect("OP", "]")
        return ColumnRefExpr(kind="column", name=name)

    def _parse_expr(self) -> EtlExpr:
        self._enter_expr()
        try:
            if self._match("KEYWORD", "if") is not None:
                cond = self._parse_or()
                self._expect("KEYWORD", "then")
                then_expr = self._parse_expr()
                self._expect("KEYWORD", "else")
                else_expr = self._parse_expr()
                return IfExpr(kind="if", condition=cond, then_expr=then_expr, else_expr=else_expr)
            return self._parse_or()
        finally:
            self._leave_expr()

    def _parse_or(self) -> EtlExpr:
        left = self._parse_and()
        while self._match("KEYWORD", "or") is not None:
            right = self._parse_and()
            left = BinaryExpr(kind="binary", op="or", left=left, right=right)
        return left

    def _parse_and(self) -> EtlExpr:
        left = self._parse_comparison()
        while self._match("KEYWORD", "and") is not None:
            right = self._parse_comparison()
            left = BinaryExpr(kind="binary", op="and", left=left, right=right)
        return left

    def _parse_comparison(self) -> EtlExpr:
        left = self._parse_additive()
        tok = self._peek()
        op_map: dict[str, BinaryOp] = {
            "=": "eq",
            "<>": "ne",
            "<": "lt",
            "<=": "le",
            ">": "gt",
            ">=": "ge",
        }
        if tok.kind == "OP" and tok.value in op_map:
            self._advance()
            right = self._parse_additive()
            op = op_map[tok.value]
            if op in {"eq", "ne"} and isinstance(right, LiteralExpr) and right.value is None:
                return IsNullExpr(kind="is_null", expr=left, negated=(op == "ne"))
            if op in {"eq", "ne"} and isinstance(left, LiteralExpr) and left.value is None:
                return IsNullExpr(kind="is_null", expr=right, negated=(op == "ne"))
            return BinaryExpr(kind="binary", op=op, left=left, right=right)
        return left

    def _parse_additive(self) -> EtlExpr:
        left = self._parse_multiplicative()
        while True:
            tok = self._peek()
            if tok.kind == "OP" and tok.value in {"+", "-"}:
                self._advance()
                right = self._parse_multiplicative()
                op: BinaryOp = "add" if tok.value == "+" else "sub"
                left = BinaryExpr(kind="binary", op=op, left=left, right=right)
            else:
                break
        return left

    def _parse_multiplicative(self) -> EtlExpr:
        left = self._parse_unary()
        while True:
            tok = self._peek()
            if tok.kind == "OP" and tok.value in {"*", "/"}:
                self._advance()
                right = self._parse_unary()
                op: BinaryOp = "mul" if tok.value == "*" else "div"
                left = BinaryExpr(kind="binary", op=op, left=left, right=right)
            else:
                break
        return left

    def _parse_unary(self) -> EtlExpr:
        if self._match("OP", "-") is not None:
            self._enter_expr()
            try:
                return UnaryExpr(kind="unary", op="neg", operand=self._parse_unary())
            finally:
                self._leave_expr()
        if self._match("KEYWORD", "not") is not None:
            self._enter_expr()
            try:
                return UnaryExpr(kind="unary", op="not", operand=self._parse_unary())
            finally:
                self._leave_expr()
        return self._parse_primary()

    def _parse_primary(self) -> EtlExpr:
        tok = self._peek()
        if tok.kind == "OP" and tok.value == "(":
            self._advance()
            expr = self._parse_expr()
            self._expect("OP", ")")
            return expr
        if tok.kind == "OP" and tok.value == "[":
            return self._parse_column_ref()
        if tok.kind == "NUMBER":
            self._advance()
            return LiteralExpr(kind="literal", value=self._parse_number_token(tok))
        if tok.kind == "STRING":
            self._advance()
            return LiteralExpr(kind="literal", value=tok.value)
        if tok.kind == "KEYWORD" and tok.value == "true":
            self._advance()
            return LiteralExpr(kind="literal", value=True)
        if tok.kind == "KEYWORD" and tok.value == "false":
            self._advance()
            return LiteralExpr(kind="literal", value=False)
        if tok.kind == "KEYWORD" and tok.value == "null":
            self._advance()
            return LiteralExpr(kind="literal", value=None)
        if tok.kind == "IDENT" and tok.value in _M_FROM_TYPE_MAP:
            func = self._advance().value
            self._expect("OP", "(")
            inner = self._parse_expr()
            self._expect("OP", ")")
            return CastExpr(kind="cast", expr=inner, data_type=_M_FROM_TYPE_MAP[func])
        if tok.kind == "IDENT" and tok.value in _M_SCALAR_FUNC_MAP:
            func = self._advance().value
            mapped = _M_SCALAR_FUNC_MAP[func]
            self._expect("OP", "(")
            if mapped == "concat":
                self._expect("OP", "{")
                args: list[EtlExpr] = []
                if self._match("OP", "}") is None:
                    while True:
                        args.append(self._parse_expr())
                        if self._match("OP", ",") is None:
                            break
                    self._expect("OP", "}")
                self._expect("OP", ")")
                if not args:
                    raise UnsupportedSemanticsError(
                        make_diagnostic(
                            "M_UNSUPPORTED_EXPR",
                            "Text.Combine requires at least one argument",
                            source=self._source_name,
                            line=tok.line,
                            column=tok.column,
                        )
                    )
                return FuncCallExpr(kind="func_call", func=mapped, args=tuple(args))
            inner = self._parse_expr()
            self._expect("OP", ")")
            return FuncCallExpr(kind="func_call", func=mapped, args=(inner,))
        raise UnsupportedSemanticsError(
            make_diagnostic(
                "M_UNSUPPORTED_EXPR",
                f"Unsupported expression token {tok.value!r}",
                source=self._source_name,
                line=tok.line,
                column=tok.column,
            )
        )


def parse_m(
    source: str,
    *,
    pipeline_name: str = "main",
    source_name: str = "<m>",
) -> EtlIR:
    """Parse a safe-subset Power Query M script into canonical EtlIR."""
    tokens = _tokenize(source, source_name)
    return _MParser(tokens, source_name).parse_document(pipeline_name)
