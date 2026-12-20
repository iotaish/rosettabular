"""Power BI Project (PBIP) folder reader and writer."""

from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl

from rosettabular.emitters import emit_dax, emit_m
from rosettabular.ir import (
    DataType,
    EtlIR,
    EtlPipeline,
    ParseError,
    ProjectIR,
    RelationshipIR,
    SemanticIR,
    SourceStep,
    TableIR,
    make_diagnostic,
)
from rosettabular.parsers import parse_tmdl, parse_tmdl_partitions
from rosettabular.projects.bundle import ProjectBundle, ensure_bundle_layers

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


def _quote_tmdl_name(name: str) -> str:
    if _SIMPLE_IDENT_RE.match(name):
        return name
    return "'" + name.replace("'", "''") + "'"


def _resolve_pbip_layout(pbip_path: Path) -> tuple[str, Path, Path]:
    if pbip_path.is_file() and pbip_path.suffix == ".pbip":
        project_root = pbip_path.parent
        project_name = pbip_path.stem
    elif pbip_path.is_dir():
        project_root = pbip_path
        pbip_files = sorted(project_root.glob("*.pbip"))
        project_name = pbip_files[0].stem if pbip_files else project_root.name
    else:
        raise ParseError(
            make_diagnostic(
                "PBIP_NOT_FOUND",
                f"PBIP path not found: {pbip_path}",
                source=str(pbip_path),
                line=1,
                column=1,
            )
        )

    semantic_dirs = sorted(project_root.glob("*.SemanticModel"))
    if not semantic_dirs:
        raise ParseError(
            make_diagnostic(
                "PBIP_MISSING_SEMANTIC_MODEL",
                f"No *.SemanticModel directory found under {project_root}",
                source=str(project_root),
                line=1,
                column=1,
            )
        )
    def_dir = semantic_dirs[0] / "definition"
    if not def_dir.exists():
        raise ParseError(
            make_diagnostic(
                "PBIP_MISSING_DEFINITION",
                f"Missing definition directory: {def_dir}",
                source=str(def_dir),
                line=1,
                column=1,
            )
        )
    return (project_name, project_root, def_dir)


def _try_load_source_data(source_path: str, project_root: Path) -> pl.DataFrame | None:
    if not source_path:
        return None
    candidate = Path(source_path)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    if not candidate.exists():
        return None
    suffix = candidate.suffix.lower()
    if suffix == ".parquet":
        return pl.read_parquet(candidate)
    if suffix == ".csv":
        return pl.read_csv(candidate)
    return None


def read_pbip_project(pbip_path: Path | str) -> ProjectBundle:
    """Read a PBIP folder (or ``.pbip`` file) into a ProjectBundle."""
    project_name, project_root, def_dir = _resolve_pbip_layout(Path(pbip_path))

    tables: list[TableIR] = []
    relationships: list[RelationshipIR] = []
    pipelines: list[EtlPipeline] = []

    tables_dir = def_dir / "tables"
    if tables_dir.exists():
        for tmdl_file in sorted(tables_dir.glob("*.tmdl")):
            text = tmdl_file.read_text(encoding="utf-8")
            sem = parse_tmdl(text, source_name=str(tmdl_file))
            tables.extend(sem.tables)
            relationships.extend(sem.relationships)
            etl = parse_tmdl_partitions(text, source_name=str(tmdl_file))
            pipelines.extend(etl.pipelines)

    rels_file = def_dir / "relationships.tmdl"
    if rels_file.exists():
        rel_sem = parse_tmdl(rels_file.read_text(encoding="utf-8"), source_name=str(rels_file))
        relationships.extend(rel_sem.relationships)

    semantic_ir = SemanticIR(tables=tuple(tables), relationships=tuple(relationships))
    etl_ir = EtlIR(pipelines=tuple(pipelines))

    data_tables: dict[str, pl.DataFrame] = {}
    for table in semantic_ir.tables:
        loaded = _try_load_source_data(table.source_path, project_root)
        if loaded is not None:
            data_tables[table.name] = loaded
    for pipe in etl_ir.pipelines:
        if pipe.name in data_tables:
            continue
        if pipe.steps and isinstance(pipe.steps[0], SourceStep):
            loaded = _try_load_source_data(pipe.steps[0].path, project_root)
            if loaded is not None:
                data_tables[pipe.name] = loaded

    return ProjectBundle(
        ir=ProjectIR(name=project_name, etl=etl_ir, semantic=semantic_ir),
        data_tables=data_tables,
    )


def _format_table_tmdl(table: TableIR, pipeline: EtlPipeline | None) -> str:
    lines: list[str] = [f"table {_quote_tmdl_name(table.name)}"]

    for col in table.columns:
        lines.append(f"\tcolumn {_quote_tmdl_name(col.name)}")
        lines.append(f"\t\tdataType: {_TMDL_TYPE_EMIT[col.data_type]}")
        if table.primary_key == col.name:
            lines.append("\t\tisKey")

    for dim in table.dimensions:
        dax = emit_dax(dim.expr, table_name=table.name, in_row_context=True)
        lines.append(f"\tcolumn {_quote_tmdl_name(dim.name)} = {dax}")

    for measure in table.measures:
        dax = emit_dax(measure.expr, table_name=table.name, in_row_context=False)
        lines.append(f"\tmeasure {_quote_tmdl_name(measure.name)} = {dax}")

    if pipeline is not None:
        m_text = emit_m(EtlIR(pipelines=(pipeline,))).rstrip()
    else:
        escaped = table.source_path.replace('"', '""')
        m_text = f'let\n    Source = Parquet.Document(File.Contents("{escaped}"))\nin\n    Source'

    lines.append(f"\tpartition {_quote_tmdl_name(table.name + '-Partition')} = m")
    lines.append("\t\tmode: import")
    lines.append("\t\tsource =")
    for m_line in m_text.splitlines():
        lines.append(f"\t\t\t{m_line}")

    return "\n".join(lines) + "\n"


def write_pbip_project(bundle: ProjectBundle, output_dir: Path | str) -> Path:
    """Write a ProjectBundle as a Power BI Project (PBIP) folder."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    normalized = ensure_bundle_layers(bundle, data_dir_prefix="data")

    project_name = normalized.ir.name or out.name
    report_dir = out / f"{project_name}.Report"
    model_dir = out / f"{project_name}.SemanticModel"
    def_dir = model_dir / "definition"
    tables_dir = def_dir / "tables"
    data_dir = out / "data"

    report_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    if normalized.data_tables:
        data_dir.mkdir(parents=True, exist_ok=True)
        for table_name, df in normalized.data_tables.items():
            df.write_parquet(data_dir / f"{table_name}.parquet")

    pbip_payload = {
        "version": "1.0",
        "artifacts": [{"report": {"path": f"{project_name}.Report"}}],
        "settings": {"enableAutoRecovery": True},
    }
    pbip_file = out / f"{project_name}.pbip"
    pbip_file.write_text(json.dumps(pbip_payload, indent=2) + "\n", encoding="utf-8")

    pbir_payload = {
        "version": "4.0",
        "datasetReference": {"byPath": {"path": f"../{project_name}.SemanticModel"}},
    }
    (report_dir / "definition.pbir").write_text(
        json.dumps(pbir_payload, indent=2) + "\n", encoding="utf-8"
    )
    (report_dir / "report.json").write_text(
        json.dumps({"config": "{}", "sections": []}, indent=2) + "\n", encoding="utf-8"
    )

    pbism_payload = {
        "version": "4.0",
        "settings": {},
    }
    (model_dir / "definition.pbism").write_text(
        json.dumps(pbism_payload, indent=2) + "\n", encoding="utf-8"
    )
    (def_dir / "database.tmdl").write_text(
        "database database\n\tcompatibilityLevel: 1550\n", encoding="utf-8"
    )

    model_lines = [
        "model Model",
        "\tculture: en-US",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "",
    ]
    for table in normalized.ir.semantic.tables:
        model_lines.append(f"ref table {_quote_tmdl_name(table.name)}")
    (def_dir / "model.tmdl").write_text("\n".join(model_lines) + "\n", encoding="utf-8")

    rel_blocks: list[str] = []
    for rel in normalized.ir.semantic.relationships:
        rel_id = f"rel_{rel.from_table}_{rel.from_column}_{rel.to_table}_{rel.to_column}"
        rel_blocks.append(
            "\n".join(
                [
                    f"relationship {_quote_tmdl_name(rel_id)}",
                    f"\tfromColumn: {_quote_tmdl_name(rel.from_table)}.{_quote_tmdl_name(rel.from_column)}",
                    f"\ttoColumn: {_quote_tmdl_name(rel.to_table)}.{_quote_tmdl_name(rel.to_column)}",
                    "\tcrossFilteringBehavior: oneDirection",
                ]
            )
        )
    (def_dir / "relationships.tmdl").write_text(
        "\n\n".join(rel_blocks) + ("\n" if rel_blocks else ""),
        encoding="utf-8",
    )

    pipelines_by_name = {p.name: p for p in normalized.ir.etl.pipelines}
    for table in normalized.ir.semantic.tables:
        table_tmdl = _format_table_tmdl(table, pipelines_by_name.get(table.name))
        (tables_dir / f"{table.name}.tmdl").write_text(table_tmdl, encoding="utf-8")

    return pbip_file
