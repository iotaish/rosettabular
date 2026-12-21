"""TMDL parser converting safe-subset Tabular Model Definition Language into SemanticIR."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError, make_diagnostic
from rosettabular.ir.etl_ir import DataType, EtlIR, EtlPipeline
from rosettabular.ir.semantic_ir import (
    AggExpr,
    ColumnIR,
    DimensionIR,
    DivideExpr,
    FilteredExpr,
    MeasureIR,
    MeasureRefExpr,
    RelationshipIR,
    SemanticBinaryExpr,
    SemanticExpr,
    SemanticFuncExpr,
    SemanticIfExpr,
    SemanticIR,
    SemanticIsNullExpr,
    SemanticUnaryExpr,
    SwitchExpr,
    TableIR,
)
from rosettabular.parsers.dax_parser import parse_dax
from rosettabular.parsers.m_parser import parse_m

_TMDL_TYPE_MAP: dict[str, DataType] = {
    "int64": "int64",
    "double": "float64",
    "decimal": "decimal",
    "string": "string",
    "boolean": "bool",
    "date": "date",
    "dateTime": "datetime",
    "datetime": "datetime",
}

_FILE_CONTENTS_RE = re.compile(r'File\.Contents\("((?:[^"]|"")*)"\)')

_SKIPPABLE_TOP_LEVEL_PREFIXES = (
    "database ",
    "model ",
    "cultureInfo ",
    "ref table ",
    "ref cultureInfo ",
    "annotation ",
)

_TMDL_PROPERTY_PREFIXES = (
    "formatString:",
    "lineageTag:",
    "displayFolder:",
    "summarizeBy:",
    "dataType:",
    "dataCategory:",
    "sourceColumn:",
    "sortByColumn:",
    "description:",
    "annotation ",
    "changedProperty ",
    "extendedProperty ",
    "isHidden:",
    "isKey:",
    "isAvailableInMdx:",
    "isNameInferred:",
    "isDataTypeInferred:",
)

_TMDL_FLAG_PROPERTIES = frozenset(
    {
        "isHidden",
        "isKey",
        "isAvailableInMdx",
        "isNameInferred",
        "isDataTypeInferred",
        "isNullable",
        "isUnique",
        "isPrivate",
        "isDefaultLabel",
        "isDefaultImage",
        "isDefaultMeasure",
        "isSimpleMeasure",
        "showAsVariationsOnly",
        "isDirectQuery",
        "isRemoved",
    }
)

_PARTITION_PROPERTY_PREFIXES = (
    "mode:",
    "dataView:",
    "queryGroup:",
    "description:",
    "lineageTag:",
    "annotation ",
)

_CALC_PARTITION_RE = re.compile(r"=\s*calculated\b")


def _is_tmdl_property_line(stripped: str) -> bool:
    return stripped in _TMDL_FLAG_PROPERTIES or stripped.startswith(_TMDL_PROPERTY_PREFIXES)


def _strip_fence_indent(raw_lines: list[str], close_indent: str) -> list[str]:
    result: list[str] = []
    for raw in raw_lines:
        if close_indent and raw.startswith(close_indent):
            result.append(raw[len(close_indent) :])
        elif not raw.strip():
            result.append("")
        else:
            result.append(raw)
    return result


def _collect_calc_expr(
    lines: list[str],
    decl_line_idx: int,
    decl_indent: int,
    initial_rhs: str,
    decl_col_offset: int,
    source_name: str,
) -> tuple[str, int, int, int]:
    """Collect a single-line, indented multi-line, or triple-backtick DAX expression.

    Returns ``(expr_text, expr_line_no_1based, expr_col_offset, next_line_idx)``.
    """
    n = len(lines)
    if initial_rhs.startswith("```"):
        after_fence = initial_rhs[3:]
        if after_fence.endswith("```") and len(after_fence) >= 3:
            expr = after_fence[:-3].strip()
            i = decl_line_idx + 1
            while i < n:
                pstripped = lines[i].strip()
                if not pstripped or pstripped.startswith("//"):
                    i += 1
                    continue
                if _indent_level(lines[i]) <= decl_indent:
                    break
                i += 1
            return (expr, decl_line_idx + 1, decl_col_offset + 3, i)

        raw_body: list[str] = []
        expr_line_no = decl_line_idx + 2
        i = decl_line_idx + 1
        closed = False
        close_indent = ""
        while i < n:
            if lines[i].strip() == "```":
                ws_len = len(lines[i]) - len(lines[i].lstrip(" \t"))
                close_indent = lines[i][:ws_len]
                i += 1
                closed = True
                break
            raw_body.append(lines[i])
            i += 1
        if not closed:
            raise ParseError(
                make_diagnostic(
                    "TMDL_UNTERMINATED_FENCE",
                    "Unterminated triple-backtick (```) expression block",
                    source=source_name,
                    line=decl_line_idx + 1,
                    column=1,
                )
            )
        body_lines = _strip_fence_indent(raw_body, close_indent)
        if after_fence.strip():
            body_lines.insert(0, after_fence)
            expr_line_no = decl_line_idx + 1
        while i < n:
            pstripped = lines[i].strip()
            if not pstripped or pstripped.startswith("//"):
                i += 1
                continue
            if _indent_level(lines[i]) <= decl_indent:
                break
            i += 1
        return ("\n".join(body_lines).strip(), expr_line_no, 0, i)

    if initial_rhs:
        expr_lines: list[str] = [initial_rhs]
        i = decl_line_idx + 1
        while i < n:
            pline = lines[i]
            pstripped = pline.strip()
            if not pstripped or pstripped.startswith("//"):
                expr_lines.append("")
                i += 1
                continue
            if _indent_level(pline) <= decl_indent:
                break
            if _is_tmdl_property_line(pstripped):
                break
            expr_lines.append(pstripped)
            i += 1
        while i < n:
            pstripped = lines[i].strip()
            if not pstripped or pstripped.startswith("//"):
                i += 1
                continue
            if _indent_level(lines[i]) <= decl_indent:
                break
            i += 1
        return ("\n".join(expr_lines).strip(), decl_line_idx + 1, decl_col_offset, i)

    # Multi-line expression following an empty `=`
    expr_lines = []
    expr_line_no = decl_line_idx + 1
    i = decl_line_idx + 1
    while i < n:
        pline = lines[i]
        pstripped = pline.strip()
        if not pstripped or pstripped.startswith("//"):
            if expr_lines:
                expr_lines.append("")
            i += 1
            continue
        if _indent_level(pline) <= decl_indent:
            break
        if _is_tmdl_property_line(pstripped):
            break
        if not expr_lines:
            expr_line_no = i + 1
        expr_lines.append(pstripped)
        i += 1
    # Skip any remaining property lines belonging to this declaration.
    while i < n:
        pstripped = lines[i].strip()
        if not pstripped or pstripped.startswith("//"):
            i += 1
            continue
        if _indent_level(lines[i]) <= decl_indent:
            break
        i += 1
    return ("\n".join(expr_lines).strip(), expr_line_no, 0, i)


def _extract_partition_m_source(
    partition_lines: list[str],
    *,
    source_name: str = "<tmdl>",
    line_numbers: list[int] | None = None,
) -> str | None:
    """Extract the M expression text under ``source =`` from a partition block."""
    src_idx: int | None = None
    src_indent = 0
    inline = ""
    for idx, line in enumerate(partition_lines):
        stripped = line.strip()
        if stripped.startswith("source") and "=" in stripped:
            lhs, rhs = stripped.split("=", 1)
            if lhs.strip() == "source":
                src_idx = idx
                src_indent = _indent_level(line)
                inline = rhs.strip()
                break
    if src_idx is None:
        return None
    src_line_no = line_numbers[src_idx] if line_numbers is not None else src_idx + 1
    if inline.startswith("```"):
        after_fence = inline[3:]
        if after_fence.endswith("```") and len(after_fence) >= 3:
            text = after_fence[:-3].strip()
            return text if text else None
        raw_body: list[str] = []
        closed = False
        close_indent = ""
        for line in partition_lines[src_idx + 1 :]:
            if line.strip() == "```":
                ws_len = len(line) - len(line.lstrip(" \t"))
                close_indent = line[:ws_len]
                closed = True
                break
            raw_body.append(line)
        if not closed:
            raise ParseError(
                make_diagnostic(
                    "TMDL_UNTERMINATED_FENCE",
                    "Unterminated triple-backtick (```) partition source block",
                    source=source_name,
                    line=src_line_no,
                    column=1,
                )
            )
        body_lines = _strip_fence_indent(raw_body, close_indent)
        if after_fence.strip():
            body_lines.insert(0, after_fence)
        text = "\n".join(body_lines).strip()
        return text if text else None

    collected: list[str] = []
    if inline:
        collected.append(inline)
    for line in partition_lines[src_idx + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if _indent_level(line) <= src_indent:
            break
        if stripped.startswith(_PARTITION_PROPERTY_PREFIXES):
            break
        collected.append(stripped)
    text = "\n".join(collected).strip()
    return text if text else None


def _indent_level(line: str) -> int:
    count = 0
    for ch in line:
        if ch == "\t":
            count += 1
        elif ch == " ":
            count += 1
        else:
            break
    return count


def _unquote_tmdl_name(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    return text


def _split_qualified_column(raw: str, source_name: str, line_no: int) -> tuple[str, str]:
    text = raw.strip()
    if text.startswith("'"):
        i = 1
        chars: list[str] = []
        while i < len(text):
            if text[i] == "'":
                if i + 1 < len(text) and text[i + 1] == "'":
                    chars.append("'")
                    i += 2
                    continue
                i += 1
                break
            chars.append(text[i])
            i += 1
        if i >= len(text) or text[i] != ".":
            raise ParseError(
                make_diagnostic(
                    "TMDL_INVALID_COLUMN_REF",
                    f"Invalid qualified column reference '{raw}'",
                    source=source_name,
                    line=line_no,
                    column=1,
                )
            )
        return ("".join(chars), _unquote_tmdl_name(text[i + 1 :]))
    if "." not in text:
        raise ParseError(
            make_diagnostic(
                "TMDL_INVALID_COLUMN_REF",
                f"Expected Table.Column reference, got '{raw}'",
                source=source_name,
                line=line_no,
                column=1,
            )
        )
    table, col = text.split(".", 1)
    return (_unquote_tmdl_name(table), _unquote_tmdl_name(col))


def _split_decl_eq(rest: str) -> tuple[str, str | None, int]:
    """Split ``<name> = <rhs>`` respecting single-quoted names.

    Returns ``(name, rhs_or_none, rhs_col_offset_in_rest)``.
    """
    i = 0
    n = len(rest)
    in_quote = False
    while i < n:
        ch = rest[i]
        if ch == "'":
            if in_quote and i + 1 < n and rest[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
        elif ch == "=" and not in_quote:
            name = _unquote_tmdl_name(rest[:i])
            rhs_raw = rest[i + 1 :]
            leading_ws = len(rhs_raw) - len(rhs_raw.lstrip())
            return (name, rhs_raw.strip(), i + 1 + leading_ws)
        i += 1
    return (_unquote_tmdl_name(rest), None, 0)


@dataclass
class _RawCalc:
    name: str
    expr: str
    line_no: int
    col_offset: int


@dataclass
class _RawTable:
    name: str
    source_path: str = ""
    columns: list[ColumnIR] = field(default_factory=list)
    primary_key: str | None = None
    dimensions: list[_RawCalc] = field(default_factory=list)
    measures: list[_RawCalc] = field(default_factory=list)


def _find_measure_construct(expr: SemanticExpr) -> SemanticExpr | None:
    if isinstance(expr, (AggExpr, MeasureRefExpr, FilteredExpr)):
        return expr
    if isinstance(expr, SemanticBinaryExpr):
        return _find_measure_construct(expr.left) or _find_measure_construct(expr.right)
    if isinstance(expr, SemanticUnaryExpr):
        return _find_measure_construct(expr.operand)
    if isinstance(expr, SemanticIsNullExpr):
        return _find_measure_construct(expr.expr)
    if isinstance(expr, DivideExpr):
        found = _find_measure_construct(expr.numerator) or _find_measure_construct(expr.denominator)
        if found is not None:
            return found
        if expr.alternate is not None:
            return _find_measure_construct(expr.alternate)
        return None
    if isinstance(expr, SemanticIfExpr):
        return (
            _find_measure_construct(expr.condition)
            or _find_measure_construct(expr.then_expr)
            or _find_measure_construct(expr.else_expr)
        )
    if isinstance(expr, SwitchExpr):
        for case in expr.cases:
            found = _find_measure_construct(case.condition) or _find_measure_construct(case.result)
            if found is not None:
                return found
        return _find_measure_construct(expr.default)
    if isinstance(expr, SemanticFuncExpr):
        for arg in expr.args:
            found = _find_measure_construct(arg)
            if found is not None:
                return found
    return None


def _resolve_rel_endpoint(
    raw_table: str | None,
    raw_col: tuple[str, int] | None,
    source_name: str,
) -> tuple[str | None, str | None]:
    if raw_col is None:
        return (raw_table, None)
    col_val, col_line = raw_col
    if raw_table is not None:
        return (raw_table, _unquote_tmdl_name(col_val))
    return _split_qualified_column(col_val, source_name, col_line)


def parse_tmdl(source: str, *, source_name: str = "<tmdl>") -> SemanticIR:
    """Parse a safe-subset TMDL text document into canonical SemanticIR."""
    lines = source.splitlines()
    raw_tables: list[_RawTable] = []
    seen_tables: set[str] = set()
    relationships: list[RelationshipIR] = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            i += 1
            continue

        top_indent = _indent_level(line)
        if stripped.startswith("table "):
            table_name = _unquote_tmdl_name(stripped[len("table ") :])
            if table_name in seen_tables:
                raise ParseError(
                    make_diagnostic(
                        "TMDL_DUPLICATE_TABLE",
                        f"Duplicate table declaration '{table_name}'",
                        source=source_name,
                        line=i + 1,
                        column=1,
                    )
                )
            seen_tables.add(table_name)
            raw_table = _RawTable(name=table_name)
            i += 1
            while i < n:
                tline = lines[i]
                tstripped = tline.strip()
                if not tstripped or tstripped.startswith("//"):
                    i += 1
                    continue
                tindent = _indent_level(tline)
                if tindent <= top_indent:
                    break

                if tstripped.startswith("column "):
                    rest = tstripped[len("column ") :]
                    col_name, rhs, rhs_off = _split_decl_eq(rest)
                    if rhs is not None:
                        col_off = tline.find(rest) + rhs_off
                        expr_text, expr_line_no, expr_col_off, next_i = _collect_calc_expr(
                            lines, i, tindent, rhs, col_off, source_name
                        )
                        if not expr_text:
                            raise ParseError(
                                make_diagnostic(
                                    "TMDL_INVALID_COLUMN",
                                    f"Calculated column '{col_name}' is missing a DAX expression",
                                    source=source_name,
                                    line=i + 1,
                                    column=1,
                                )
                            )
                        raw_table.dimensions.append(
                            _RawCalc(
                                name=col_name,
                                expr=expr_text,
                                line_no=expr_line_no,
                                col_offset=expr_col_off,
                            )
                        )
                        i = next_i
                    else:
                        data_type: DataType = "string"
                        is_key = False
                        i += 1
                        while i < n:
                            pline = lines[i]
                            pstripped = pline.strip()
                            if not pstripped or pstripped.startswith("//"):
                                i += 1
                                continue
                            if _indent_level(pline) <= tindent:
                                break
                            if pstripped == "isKey":
                                is_key = True
                            elif pstripped.startswith("isKey:"):
                                is_key = pstripped.split(":", 1)[1].strip().lower() == "true"
                            elif pstripped.startswith("dataType:"):
                                dt_raw = pstripped.split(":", 1)[1].strip()
                                if dt_raw not in _TMDL_TYPE_MAP:
                                    raise UnsupportedSemanticsError(
                                        make_diagnostic(
                                            "TMDL_UNSUPPORTED_TYPE",
                                            f"Unsupported TMDL dataType '{dt_raw}'",
                                            source=source_name,
                                            line=i + 1,
                                            column=1,
                                        )
                                    )
                                data_type = _TMDL_TYPE_MAP[dt_raw]
                            i += 1
                        raw_table.columns.append(ColumnIR(name=col_name, data_type=data_type))
                        if is_key:
                            raw_table.primary_key = col_name
                elif tstripped.startswith("measure "):
                    rest = tstripped[len("measure ") :]
                    m_name, rhs, rhs_off = _split_decl_eq(rest)
                    if rhs is None:
                        raise ParseError(
                            make_diagnostic(
                                "TMDL_INVALID_MEASURE",
                                f"Measure '{m_name}' is missing '= <DAX>' expression",
                                source=source_name,
                                line=i + 1,
                                column=1,
                            )
                        )
                    col_off = tline.find(rest) + rhs_off
                    expr_text, expr_line_no, expr_col_off, next_i = _collect_calc_expr(
                        lines, i, tindent, rhs, col_off, source_name
                    )
                    if not expr_text:
                        raise ParseError(
                            make_diagnostic(
                                "TMDL_INVALID_MEASURE",
                                f"Measure '{m_name}' is missing '= <DAX>' expression",
                                source=source_name,
                                line=i + 1,
                                column=1,
                            )
                        )
                    raw_table.measures.append(
                        _RawCalc(
                            name=m_name,
                            expr=expr_text,
                            line_no=expr_line_no,
                            col_offset=expr_col_off,
                        )
                    )
                    i = next_i
                elif tstripped.startswith("partition "):
                    if _CALC_PARTITION_RE.search(tstripped) is not None:
                        raise UnsupportedSemanticsError(
                            make_diagnostic(
                                "TMDL_UNSUPPORTED_CALCULATED_PARTITION",
                                f"Calculated partition '{tstripped}' is outside the safe subset",
                                source=source_name,
                                line=i + 1,
                                column=1,
                            )
                        )
                    i += 1
                    partition_lines: list[str] = []
                    while i < n:
                        pline = lines[i]
                        pstripped = pline.strip()
                        if not pstripped or pstripped.startswith("//"):
                            i += 1
                            continue
                        if _indent_level(pline) <= tindent:
                            break
                        partition_lines.append(pstripped)
                        i += 1
                    joined_part = "\n".join(partition_lines)
                    match = _FILE_CONTENTS_RE.search(joined_part)
                    if match is not None:
                        raw_table.source_path = match.group(1).replace('""', '"')
                elif tstripped == "calculationGroup" or tstripped.startswith("calculationGroup "):
                    raise UnsupportedSemanticsError(
                        make_diagnostic(
                            "TMDL_UNSUPPORTED_CALCULATION_GROUP",
                            "Calculation groups are outside the safe subset",
                            source=source_name,
                            line=i + 1,
                            column=1,
                        )
                    )
                elif tstripped == "tablePermission" or tstripped.startswith("tablePermission "):
                    raise UnsupportedSemanticsError(
                        make_diagnostic(
                            "TMDL_UNSUPPORTED_TABLE_PERMISSION",
                            "Row-level security tablePermission declarations are outside the safe subset",
                            source=source_name,
                            line=i + 1,
                            column=1,
                        )
                    )
                else:
                    i += 1
                    while i < n:
                        pline = lines[i]
                        pstripped = pline.strip()
                        if not pstripped or pstripped.startswith("//"):
                            i += 1
                            continue
                        if _indent_level(pline) <= tindent:
                            break
                        i += 1
            raw_tables.append(raw_table)
        elif stripped.startswith("relationship "):
            raw_from_table: str | None = None
            raw_from_col: tuple[str, int] | None = None
            raw_to_table: str | None = None
            raw_to_col: tuple[str, int] | None = None
            rel_start_line = i + 1
            i += 1
            while i < n:
                rline = lines[i]
                rstripped = rline.strip()
                if not rstripped or rstripped.startswith("//"):
                    i += 1
                    continue
                if _indent_level(rline) <= top_indent:
                    break
                if rstripped.startswith("fromTable:"):
                    raw_from_table = _unquote_tmdl_name(rstripped.split(":", 1)[1])
                elif rstripped.startswith("fromColumn:"):
                    raw_from_col = (rstripped.split(":", 1)[1].strip(), i + 1)
                elif rstripped.startswith("toTable:"):
                    raw_to_table = _unquote_tmdl_name(rstripped.split(":", 1)[1])
                elif rstripped.startswith("toColumn:"):
                    raw_to_col = (rstripped.split(":", 1)[1].strip(), i + 1)
                elif rstripped.startswith("isActive:"):
                    active_val = rstripped.split(":", 1)[1].strip().lower()
                    if active_val == "false":
                        raise UnsupportedSemanticsError(
                            make_diagnostic(
                                "TMDL_INACTIVE_RELATIONSHIP",
                                "Inactive relationships (isActive: false) are outside the safe subset",
                                source=source_name,
                                line=i + 1,
                                column=1,
                            )
                        )
                elif rstripped.startswith("crossFilteringBehavior:"):
                    behavior = rstripped.split(":", 1)[1].strip()
                    if behavior not in {"oneDirection", "singleDirection"}:
                        raise UnsupportedSemanticsError(
                            make_diagnostic(
                                "TMDL_UNSUPPORTED_CROSS_FILTER",
                                f"Unsupported crossFilteringBehavior '{behavior}'",
                                source=source_name,
                                line=i + 1,
                                column=1,
                            )
                        )
                elif rstripped.startswith("fromCardinality:") or rstripped.startswith(
                    "toCardinality:"
                ):
                    card = rstripped.split(":", 1)[1].strip()
                    key = rstripped.split(":", 1)[0].strip()
                    if (key == "fromCardinality" and card != "many") or (
                        key == "toCardinality" and card != "one"
                    ):
                        raise UnsupportedSemanticsError(
                            make_diagnostic(
                                "TMDL_UNSUPPORTED_CARDINALITY",
                                f"Only many-to-one relationships are supported (got {key}: {card})",
                                source=source_name,
                                line=i + 1,
                                column=1,
                            )
                        )
                i += 1
            from_table, from_column = _resolve_rel_endpoint(
                raw_from_table, raw_from_col, source_name
            )
            to_table, to_column = _resolve_rel_endpoint(raw_to_table, raw_to_col, source_name)
            if not (from_table and from_column and to_table and to_column):
                raise ParseError(
                    make_diagnostic(
                        "TMDL_INCOMPLETE_RELATIONSHIP",
                        "Relationship must specify both fromColumn and toColumn",
                        source=source_name,
                        line=rel_start_line,
                        column=1,
                    )
                )
            relationships.append(
                RelationshipIR(
                    from_table=from_table,
                    from_column=from_column,
                    to_table=to_table,
                    to_column=to_column,
                    cardinality="many_to_one",
                )
            )
        elif stripped == "calculationGroup" or stripped.startswith("calculationGroup "):
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "TMDL_UNSUPPORTED_CALCULATION_GROUP",
                    "Calculation groups are outside the safe subset",
                    source=source_name,
                    line=i + 1,
                    column=1,
                )
            )
        elif stripped == "tablePermission" or stripped.startswith("tablePermission "):
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "TMDL_UNSUPPORTED_TABLE_PERMISSION",
                    "Row-level security tablePermission declarations are outside the safe subset",
                    source=source_name,
                    line=i + 1,
                    column=1,
                )
            )
        elif stripped.startswith(_SKIPPABLE_TOP_LEVEL_PREFIXES):
            i += 1
            while i < n:
                sline = lines[i]
                sstripped = sline.strip()
                if not sstripped or sstripped.startswith("//"):
                    i += 1
                    continue
                if _indent_level(sline) <= top_indent:
                    break
                i += 1
        else:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "TMDL_UNSUPPORTED_BLOCK",
                    f"Unsupported top-level TMDL declaration: '{stripped}'",
                    source=source_name,
                    line=i + 1,
                    column=1,
                )
            )

    tables: list[TableIR] = []
    for raw_t in raw_tables:
        known_cols = frozenset(c.name for c in raw_t.columns) | frozenset(
            d.name for d in raw_t.dimensions
        )
        known_measures = frozenset(m.name for m in raw_t.measures)
        dim_list: list[DimensionIR] = []
        for d in raw_t.dimensions:
            dim_expr = parse_dax(
                d.expr,
                table_name=raw_t.name,
                known_columns=known_cols,
                known_measures=known_measures,
                source_name=source_name,
                line_offset=d.line_no - 1,
                col_offset=d.col_offset,
            )
            bad_node = _find_measure_construct(dim_expr)
            if bad_node is not None:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "TMDL_AGG_IN_DIMENSION",
                        f"Calculated column '{d.name}' cannot contain aggregation, measure reference, or CALCULATE filter ({bad_node.kind})",
                        source=source_name,
                        line=d.line_no,
                        column=d.col_offset + 1,
                    )
                )
            dim_list.append(DimensionIR(name=d.name, expr=dim_expr))
        dims = tuple(dim_list)
        measures = tuple(
            MeasureIR(
                name=m.name,
                expr=parse_dax(
                    m.expr,
                    table_name=raw_t.name,
                    known_columns=known_cols,
                    known_measures=known_measures,
                    source_name=source_name,
                    line_offset=m.line_no - 1,
                    col_offset=m.col_offset,
                ),
            )
            for m in raw_t.measures
        )
        tables.append(
            TableIR(
                name=raw_t.name,
                source_path=raw_t.source_path,
                columns=tuple(raw_t.columns),
                primary_key=raw_t.primary_key,
                dimensions=dims,
                measures=measures,
            )
        )

    return SemanticIR(tables=tuple(tables), relationships=tuple(relationships))


def parse_tmdl_dir(path: Path) -> SemanticIR:
    """Parse all ``.tmdl`` files inside a directory into a single SemanticIR."""
    tmdl_files = sorted(path.glob("*.tmdl"))
    combined_tables: list[TableIR] = []
    combined_rels: list[RelationshipIR] = []
    seen_tables: set[str] = set()
    for file_path in tmdl_files:
        parsed = parse_tmdl(file_path.read_text(encoding="utf-8"), source_name=str(file_path))
        for table in parsed.tables:
            if table.name in seen_tables:
                raise ParseError(
                    make_diagnostic(
                        "TMDL_DUPLICATE_TABLE",
                        f"Duplicate table declaration '{table.name}' across TMDL files",
                        source=str(file_path),
                        line=1,
                        column=1,
                    )
                )
            seen_tables.add(table.name)
        combined_tables.extend(parsed.tables)
        combined_rels.extend(parsed.relationships)
    return SemanticIR(tables=tuple(combined_tables), relationships=tuple(combined_rels))


def parse_tmdl_partitions(source: str, *, source_name: str = "<tmdl>") -> EtlIR:
    """Extract safe-subset Power Query M partitions from TMDL into canonical EtlIR."""
    lines = source.splitlines()
    pipelines: list[EtlPipeline] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            i += 1
            continue
        top_indent = _indent_level(line)
        if not stripped.startswith("table "):
            i += 1
            continue
        table_name = _unquote_tmdl_name(stripped[len("table ") :])
        i += 1
        while i < n:
            tline = lines[i]
            tstripped = tline.strip()
            if not tstripped or tstripped.startswith("//"):
                i += 1
                continue
            tindent = _indent_level(tline)
            if tindent <= top_indent:
                break
            if tstripped.startswith("partition ") and "= m" in tstripped:
                i += 1
                part_lines: list[str] = []
                part_line_nos: list[int] = []
                while i < n:
                    pline = lines[i]
                    pstripped = pline.strip()
                    if not pstripped or pstripped.startswith("//"):
                        i += 1
                        continue
                    if _indent_level(pline) <= tindent:
                        break
                    part_lines.append(pline)
                    part_line_nos.append(i + 1)
                    i += 1
                m_text = _extract_partition_m_source(
                    part_lines,
                    source_name=source_name,
                    line_numbers=part_line_nos,
                )
                if m_text is not None and re.search(r"\blet\b", m_text):
                    parsed_etl = parse_m(
                        m_text,
                        pipeline_name=table_name,
                        source_name=source_name,
                    )
                    pipelines.extend(parsed_etl.pipelines)
            else:
                i += 1

    return EtlIR(pipelines=tuple(pipelines))
