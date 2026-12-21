"""TMDL emitter rendering canonical SemanticIR into TMDL text."""

from __future__ import annotations

import re

from rosettabular.emitters.dax_emitter import emit_dax
from rosettabular.ir.etl_ir import DataType
from rosettabular.ir.semantic_ir import SemanticIR

_TMDL_TYPE_EMIT: dict[DataType, str] = {
    "int64": "int64",
    "float64": "double",
    "decimal": "decimal",
    "string": "string",
    "bool": "boolean",
    "date": "date",
    "datetime": "dateTime",
}

_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _quote_name(name: str) -> str:
    if _SIMPLE_IDENT_RE.match(name):
        return name
    return "'" + name.replace("'", "''") + "'"


def _escape_m_string(value: str) -> str:
    return value.replace('"', '""')


def _format_dax_decl(prefix: str, dax: str) -> list[str]:
    if "\n" in dax:
        out = [f"{prefix} = ```"]
        for dline in dax.split("\n"):
            out.append(f"\t\t{dline}")
        out.append("\t\t```")
        return out
    return [f"{prefix} = {dax}"]


def emit_tmdl(semantic_ir: SemanticIR) -> str:
    """Emit canonical SemanticIR as a TMDL document."""
    blocks: list[str] = []

    for table in semantic_ir.tables:
        lines: list[str] = [f"table {_quote_name(table.name)}"]

        for col in table.columns:
            lines.append(f"\tcolumn {_quote_name(col.name)}")
            lines.append(f"\t\tdataType: {_TMDL_TYPE_EMIT[col.data_type]}")
            if table.primary_key == col.name:
                lines.append("\t\tisKey")

        for dim in table.dimensions:
            dax = emit_dax(dim.expr, table_name=table.name, in_row_context=True)
            lines.extend(_format_dax_decl(f"\tcolumn {_quote_name(dim.name)}", dax))

        for measure in table.measures:
            dax = emit_dax(measure.expr, table_name=table.name, in_row_context=False)
            lines.extend(_format_dax_decl(f"\tmeasure {_quote_name(measure.name)}", dax))

        if table.source_path:
            escaped = _escape_m_string(table.source_path)
            lines.append(f"\tpartition {_quote_name(table.name + '-Partition')} = m")
            lines.append("\t\tmode: import")
            lines.append("\t\tsource =")
            lines.append("\t\t\tlet")
            lines.append(f'\t\t\t\tSource = Parquet.Document(File.Contents("{escaped}"))')
            lines.append("\t\t\tin")
            lines.append("\t\t\t\tSource")

        blocks.append("\n".join(lines))

    for rel in semantic_ir.relationships:
        rel_id = f"rel_{rel.from_table}_{rel.from_column}_{rel.to_table}_{rel.to_column}"
        lines = [
            f"relationship {_quote_name(rel_id)}",
            f"\tfromColumn: {_quote_name(rel.from_table)}.{_quote_name(rel.from_column)}",
            f"\ttoColumn: {_quote_name(rel.to_table)}.{_quote_name(rel.to_column)}",
            "\tcrossFilteringBehavior: oneDirection",
        ]
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks) + ("\n" if blocks else "")
