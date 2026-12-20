"""Power BI Template (.pbit) reader and writer using TMSL DataModelSchema JSON."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from rosettabular.emitters import emit_dax, emit_m
from rosettabular.ir import (
    ColumnIR,
    DataType,
    DimensionIR,
    EtlIR,
    EtlPipeline,
    MeasureIR,
    ParseError,
    ProjectIR,
    RelationshipIR,
    SemanticIR,
    TableIR,
    UnsupportedSemanticsError,
    make_diagnostic,
)
from rosettabular.parsers import parse_dax, parse_m
from rosettabular.projects.bundle import ProjectBundle, ensure_bundle_layers
from rosettabular.projects.datamashup import decode_datamashup_bytes, encode_datamashup_bytes

_TMSL_TYPE_TO_IR: dict[str, DataType] = {
    "int64": "int64",
    "double": "float64",
    "decimal": "decimal",
    "string": "string",
    "boolean": "bool",
    "date": "date",
    "dateTime": "datetime",
    "datetime": "datetime",
}

_IR_TO_TMSL_TYPE: dict[DataType, str] = {
    "int64": "int64",
    "float64": "double",
    "decimal": "decimal",
    "string": "string",
    "bool": "boolean",
    "date": "date",
    "datetime": "dateTime",
}

_FILE_CONTENTS_RE = re.compile(r'File\.Contents\("((?:[^"]|"")*)"\)')

_PBIT_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="json" ContentType="application/json"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/Version" ContentType=""/>'
    '<Override PartName="/DataModelSchema" ContentType=""/>'
    '<Override PartName="/DataMashup" ContentType=""/>'
    '<Override PartName="/Metadata" ContentType=""/>'
    '<Override PartName="/Settings" ContentType=""/>'
    '<Override PartName="/Report/Layout" ContentType=""/>'
    "</Types>"
)


def _decode_pbit_text(raw: bytes) -> str:
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16")
    if b"\x00" in raw[:64]:
        return raw.decode("utf-16-le")
    return raw.decode("utf-8-sig")


def _join_expr(raw: object) -> str:
    if isinstance(raw, list):
        return "\n".join(str(item) for item in raw)
    if isinstance(raw, str):
        return raw
    return ""


def read_pbit(pbit_path: Path | str) -> ProjectBundle:
    """Read a Power BI Template (``.pbit``) file into a ProjectBundle."""
    path = Path(pbit_path)
    if not path.exists():
        raise ParseError(
            make_diagnostic(
                "PBIT_FILE_NOT_FOUND",
                f"PBIT file not found: {path}",
                source=str(path),
                line=1,
                column=1,
            )
        )

    with zipfile.ZipFile(path, mode="r") as zf:
        names = set(zf.namelist())
        if "DataModelSchema" not in names:
            raise ParseError(
                make_diagnostic(
                    "PBIT_MISSING_SCHEMA",
                    "PBIT archive does not contain DataModelSchema",
                    source=str(path),
                    line=1,
                    column=1,
                )
            )
        schema_text = _decode_pbit_text(zf.read("DataModelSchema"))
        mashup_raw = zf.read("DataMashup") if "DataMashup" in names else None

    try:
        schema = json.loads(schema_text)
    except json.JSONDecodeError as exc:
        raise ParseError(
            make_diagnostic(
                "PBIT_INVALID_JSON",
                f"Failed to parse DataModelSchema JSON: {exc.msg}",
                source=f"{path}:DataModelSchema",
                line=exc.lineno,
                column=exc.colno,
            )
        ) from exc

    model = schema.get("model", {})
    raw_tables = model.get("tables", [])
    raw_rels = model.get("relationships", [])

    tables: list[TableIR] = []
    pipelines: list[EtlPipeline] = []

    for tbl in raw_tables:
        tname = str(tbl.get("name", ""))
        base_cols: list[ColumnIR] = []
        raw_calcs: list[tuple[str, str]] = []
        primary_key: str | None = None

        for col in tbl.get("columns", []):
            cname = str(col.get("name", ""))
            if col.get("type") == "calculated":
                raw_calcs.append((cname, _join_expr(col.get("expression"))))
                continue
            dt_raw = str(col.get("dataType", "string"))
            if dt_raw not in _TMSL_TYPE_TO_IR:
                raise UnsupportedSemanticsError(
                    make_diagnostic(
                        "PBIT_UNSUPPORTED_TYPE",
                        f"Unsupported TMSL dataType '{dt_raw}' on {tname}.{cname}",
                        source=f"{path}:DataModelSchema",
                        line=1,
                        column=1,
                    )
                )
            base_cols.append(ColumnIR(name=cname, data_type=_TMSL_TYPE_TO_IR[dt_raw]))
            if col.get("isKey"):
                primary_key = cname

        known_cols = frozenset(c.name for c in base_cols)
        raw_measures = [
            (str(m.get("name", "")), _join_expr(m.get("expression")))
            for m in tbl.get("measures", [])
        ]
        known_measures = frozenset(name for name, _ in raw_measures)

        dims = tuple(
            DimensionIR(
                name=cname,
                expr=parse_dax(
                    expr,
                    table_name=tname,
                    known_columns=known_cols,
                    known_measures=known_measures,
                    source_name=f"{path}:{tname}.{cname}",
                ),
            )
            for cname, expr in raw_calcs
        )
        measures = tuple(
            MeasureIR(
                name=mname,
                expr=parse_dax(
                    expr,
                    table_name=tname,
                    known_columns=known_cols,
                    known_measures=known_measures,
                    source_name=f"{path}:{tname}.{mname}",
                ),
            )
            for mname, expr in raw_measures
        )

        source_path = ""
        for part in tbl.get("partitions", []):
            src = part.get("source", {})
            if src.get("type") == "m":
                m_text = _join_expr(src.get("expression"))
                if m_text:
                    match = _FILE_CONTENTS_RE.search(m_text)
                    if match is not None and not source_path:
                        source_path = match.group(1).replace('""', '"')
                    parsed_etl = parse_m(
                        m_text,
                        pipeline_name=tname,
                        source_name=f"{path}:{tname}.partition",
                    )
                    pipelines.extend(parsed_etl.pipelines)

        tables.append(
            TableIR(
                name=tname,
                source_path=source_path,
                columns=tuple(base_cols),
                primary_key=primary_key,
                dimensions=dims,
                measures=measures,
            )
        )

    if not pipelines and mashup_raw is not None:
        m_text = decode_datamashup_bytes(mashup_raw, source_name=f"{path}:DataMashup")
        pipelines.extend(parse_m(m_text, source_name=f"{path}:DataMashup").pipelines)

    relationships: list[RelationshipIR] = []
    for rel in raw_rels:
        behavior = str(rel.get("crossFilteringBehavior", "oneDirection"))
        if behavior not in {"oneDirection", "singleDirection"}:
            raise UnsupportedSemanticsError(
                make_diagnostic(
                    "PBIT_UNSUPPORTED_CROSS_FILTER",
                    f"Unsupported crossFilteringBehavior '{behavior}'",
                    source=f"{path}:DataModelSchema",
                    line=1,
                    column=1,
                )
            )
        relationships.append(
            RelationshipIR(
                from_table=str(rel["fromTable"]),
                from_column=str(rel["fromColumn"]),
                to_table=str(rel["toTable"]),
                to_column=str(rel["toColumn"]),
                cardinality="many_to_one",
            )
        )

    project_name = str(schema.get("name") or path.stem)
    return ProjectBundle(
        ir=ProjectIR(
            name=project_name,
            etl=EtlIR(pipelines=tuple(pipelines)),
            semantic=SemanticIR(tables=tuple(tables), relationships=tuple(relationships)),
        )
    )


def write_pbit(bundle: ProjectBundle, pbit_path: Path | str) -> Path:
    """Write a ProjectBundle as a Power BI Template (``.pbit``) archive."""
    out = Path(pbit_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    normalized = ensure_bundle_layers(bundle, data_dir_prefix="data")

    pipelines_by_name = {p.name: p for p in normalized.ir.etl.pipelines}
    tables_json: list[dict[str, object]] = []
    for table in normalized.ir.semantic.tables:
        cols_json: list[dict[str, object]] = []
        for col in table.columns:
            col_obj: dict[str, object] = {
                "name": col.name,
                "dataType": _IR_TO_TMSL_TYPE[col.data_type],
                "sourceColumn": col.name,
            }
            if table.primary_key == col.name:
                col_obj["isKey"] = True
            cols_json.append(col_obj)
        for dim in table.dimensions:
            cols_json.append(
                {
                    "name": dim.name,
                    "type": "calculated",
                    "expression": emit_dax(dim.expr, table_name=table.name, in_row_context=True),
                }
            )
        measures_json = [
            {
                "name": m.name,
                "expression": emit_dax(m.expr, table_name=table.name, in_row_context=False),
            }
            for m in table.measures
        ]
        pipe = pipelines_by_name.get(table.name)
        if pipe is not None:
            m_text = emit_m(EtlIR(pipelines=(pipe,))).rstrip()
        else:
            escaped = table.source_path.replace('"', '""')
            m_text = (
                f'let\n    Source = Parquet.Document(File.Contents("{escaped}"))\nin\n    Source'
            )

        tables_json.append(
            {
                "name": table.name,
                "columns": cols_json,
                "measures": measures_json,
                "partitions": [
                    {
                        "name": f"{table.name}-Partition",
                        "mode": "import",
                        "source": {
                            "type": "m",
                            "expression": m_text.splitlines(),
                        },
                    }
                ],
            }
        )

    rels_json = [
        {
            "name": f"rel_{r.from_table}_{r.from_column}_{r.to_table}_{r.to_column}",
            "fromTable": r.from_table,
            "fromColumn": r.from_column,
            "toTable": r.to_table,
            "toColumn": r.to_column,
            "crossFilteringBehavior": "oneDirection",
        }
        for r in normalized.ir.semantic.relationships
    ]

    schema_obj = {
        "name": normalized.ir.name or out.stem,
        "compatibilityLevel": 1550,
        "model": {
            "culture": "en-US",
            "tables": tables_json,
            "relationships": rels_json,
        },
    }

    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _PBIT_CONTENT_TYPES.encode("utf-8"))
        zf.writestr("Version", "1.28".encode("utf-16-le"))
        zf.writestr(
            "DataModelSchema",
            json.dumps(schema_obj, indent=2, ensure_ascii=False).encode("utf-16-le"),
        )
        if normalized.ir.etl.pipelines:
            zf.writestr("DataMashup", encode_datamashup_bytes(emit_m(normalized.ir.etl)))
        zf.writestr("Metadata", json.dumps({"Version": 5}).encode("utf-16-le"))
        zf.writestr("Settings", json.dumps({"Version": 4}).encode("utf-16-le"))
        zf.writestr(
            "Report/Layout",
            json.dumps({"id": 0, "sections": [], "config": "{}"}).encode("utf-16-le"),
        )

    return out
