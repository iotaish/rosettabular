"""TMDL parser converting safe-subset Tabular Model Definition Language into SemanticIR."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError, make_diagnostic
from rosettabular.ir.etl_ir import DataType
from rosettabular.ir.semantic_ir import (
    ColumnIR,
    DimensionIR,
    MeasureIR,
    RelationshipIR,
    SemanticIR,
    TableIR,
)
from rosettabular.parsers.dax_parser import parse_dax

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


def parse_tmdl(source: str, *, source_name: str = "<tmdl>") -> SemanticIR:
    """Parse a safe-subset TMDL text document into canonical SemanticIR."""
    lines = source.splitlines()
    raw_tables: list[_RawTable] = []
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
                        raw_table.dimensions.append(
                            _RawCalc(name=col_name, expr=rhs, line_no=i + 1, col_offset=col_off)
                        )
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
                    raw_table.measures.append(
                        _RawCalc(name=m_name, expr=rhs, line_no=i + 1, col_offset=col_off)
                    )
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
                elif tstripped.startswith("partition "):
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
            from_table: str | None = None
            from_column: str | None = None
            to_table: str | None = None
            to_column: str | None = None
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
                    from_table = _unquote_tmdl_name(rstripped.split(":", 1)[1])
                elif rstripped.startswith("fromColumn:"):
                    val = rstripped.split(":", 1)[1].strip()
                    if from_table is not None and "." not in val:
                        from_column = _unquote_tmdl_name(val)
                    else:
                        from_table, from_column = _split_qualified_column(val, source_name, i + 1)
                elif rstripped.startswith("toTable:"):
                    to_table = _unquote_tmdl_name(rstripped.split(":", 1)[1])
                elif rstripped.startswith("toColumn:"):
                    val = rstripped.split(":", 1)[1].strip()
                    if to_table is not None and "." not in val:
                        to_column = _unquote_tmdl_name(val)
                    else:
                        to_table, to_column = _split_qualified_column(val, source_name, i + 1)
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
        known_cols = frozenset(c.name for c in raw_t.columns)
        known_measures = frozenset(m.name for m in raw_t.measures)
        dims = tuple(
            DimensionIR(
                name=d.name,
                expr=parse_dax(
                    d.expr,
                    table_name=raw_t.name,
                    known_columns=known_cols,
                    known_measures=known_measures,
                    source_name=source_name,
                    line_offset=d.line_no - 1,
                    col_offset=d.col_offset,
                ),
            )
            for d in raw_t.dimensions
        )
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
    for file_path in tmdl_files:
        parsed = parse_tmdl(file_path.read_text(encoding="utf-8"), source_name=str(file_path))
        combined_tables.extend(parsed.tables)
        combined_rels.extend(parsed.relationships)
    return SemanticIR(tables=tuple(combined_tables), relationships=tuple(combined_rels))
