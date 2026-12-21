"""Power BI Project (PBIP) folder reader and writer."""

from __future__ import annotations

import json
import re
from pathlib import Path, PureWindowsPath

import polars as pl

from rosettabular.emitters import emit_dax, emit_m
from rosettabular.ir import (
    DataType,
    EtlIR,
    EtlPipeline,
    ParseError,
    ProjectIR,
    RelationshipIR,
    RosettabularError,
    SemanticIR,
    SourceStep,
    TableIR,
    make_diagnostic,
)
from rosettabular.parsers import parse_m, parse_tmdl, parse_tmdl_partitions
from rosettabular.projects.bundle import ProjectBundle, ensure_bundle_layers, safe_child_path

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


_EXPR_META_PREFIXES = (
    "lineageTag:",
    "queryGroup:",
    "resultType:",
    "description:",
    "annotation ",
    "isHidden",
    "expression ",
)


def _indent_level(line: str) -> int:
    count = 0
    for ch in line:
        if ch in {"\t", " "}:
            count += 1
        else:
            break
    return count


def _unquote_tmdl_name(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    return text


def _split_expr_decl(rest: str) -> tuple[str, str]:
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
            return (_unquote_tmdl_name(rest[:i]), rest[i + 1 :].strip())
        i += 1
    return (_unquote_tmdl_name(rest), "")


def _parse_expressions_tmdl(source: str, *, source_name: str) -> list[EtlPipeline]:
    """Parse ``expression <name> =`` M blocks from ``definition/expressions.tmdl``."""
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
        if not stripped.startswith("expression "):
            i += 1
            continue
        expr_name, inline_rhs = _split_expr_decl(stripped[len("expression ") :])
        i += 1
        body_lines: list[str] = []
        if inline_rhs.startswith("```"):
            after = inline_rhs[3:]
            if after.endswith("```") and len(after) >= 3:
                body_lines.append(after[:-3].strip())
            else:
                if after.strip():
                    body_lines.append(after)
                while i < n:
                    if lines[i].strip() == "```":
                        i += 1
                        break
                    body_lines.append(lines[i].strip())
                    i += 1
            while i < n:
                pstripped = lines[i].strip()
                if not pstripped or pstripped.startswith("//"):
                    i += 1
                    continue
                if _indent_level(lines[i]) <= top_indent:
                    break
                i += 1
        else:
            if inline_rhs:
                body_lines.append(inline_rhs)
            while i < n:
                pline = lines[i]
                pstripped = pline.strip()
                if not pstripped or pstripped.startswith("//"):
                    i += 1
                    continue
                if _indent_level(pline) <= top_indent:
                    break
                if pstripped.startswith(_EXPR_META_PREFIXES):
                    i += 1
                    while i < n:
                        mstripped = lines[i].strip()
                        if not mstripped or mstripped.startswith("//"):
                            i += 1
                            continue
                        if _indent_level(lines[i]) <= top_indent:
                            break
                        i += 1
                    break
                body_lines.append(pstripped)
                i += 1
        m_text = "\n".join(body_lines).strip()
        if expr_name and m_text and re.search(r"\blet\b", m_text):
            parsed = parse_m(
                m_text,
                pipeline_name=expr_name,
                source_name=f"{source_name}:{expr_name}",
            )
            pipelines.extend(parsed.pipelines)
    return pipelines


def _resolve_pbip_layout(pbip_path: Path) -> tuple[str, Path, Path]:
    if pbip_path.is_file() and pbip_path.suffix.lower() == ".pbip":
        project_root = pbip_path.parent
        project_name = pbip_path.stem
    elif pbip_path.is_dir():
        project_root = pbip_path
        pbip_files = sorted(
            p for p in project_root.iterdir() if p.is_file() and p.suffix.lower() == ".pbip"
        )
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
    preferred_model_dir = project_root / f"{project_name}.SemanticModel"
    model_dir = preferred_model_dir if preferred_model_dir in semantic_dirs else semantic_dirs[0]
    def_dir = model_dir / "definition"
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
    if not source_path or "\x00" in source_path:
        return None
    if Path(source_path).is_absolute() or PureWindowsPath(source_path).is_absolute():
        return None
    normalized_rel = source_path.replace("\\", "/")
    if normalized_rel.startswith("/"):
        return None
    root_resolved = project_root.resolve()
    candidate = (root_resolved / normalized_rel).resolve()
    if not candidate.is_relative_to(root_resolved) or candidate == root_resolved:
        return None
    if not candidate.is_file():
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
            text = tmdl_file.read_text(encoding="utf-8-sig")
            sem = parse_tmdl(text, source_name=str(tmdl_file))
            tables.extend(sem.tables)
            relationships.extend(sem.relationships)
            etl = parse_tmdl_partitions(text, source_name=str(tmdl_file))
            pipelines.extend(etl.pipelines)

    exprs_file = def_dir / "expressions.tmdl"
    if exprs_file.exists():
        expr_pipes = _parse_expressions_tmdl(
            exprs_file.read_text(encoding="utf-8-sig"),
            source_name=str(exprs_file),
        )
        existing_pipe_names = {p.name for p in pipelines}
        for pipe in expr_pipes:
            if pipe.name not in existing_pipe_names:
                pipelines.append(pipe)
                existing_pipe_names.add(pipe.name)

    rels_file = def_dir / "relationships.tmdl"
    if rels_file.exists():
        rel_sem = parse_tmdl(rels_file.read_text(encoding="utf-8-sig"), source_name=str(rels_file))
        relationships.extend(rel_sem.relationships)

    semantic_ir = SemanticIR(tables=tuple(tables), relationships=tuple(relationships))
    etl_ir = EtlIR(pipelines=tuple(pipelines))

    data_tables: dict[str, pl.DataFrame] = {}
    data_dir = project_root / "data"
    for table in semantic_ir.tables:
        loaded = _try_load_source_data(table.source_path, project_root)
        if loaded is None and not table.source_path and data_dir.is_dir():
            try:
                fallback_pq = safe_child_path(data_dir, f"{table.name}.parquet", label="table")
            except RosettabularError:
                fallback_pq = None
            if fallback_pq is not None and fallback_pq.is_file():
                loaded = pl.read_parquet(fallback_pq)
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
        if "\n" in dax:
            lines.append(f"\tcolumn {_quote_tmdl_name(dim.name)} = ```")
            for dax_line in dax.splitlines():
                lines.append(f"\t\t{dax_line}")
            lines.append("\t\t```")
        else:
            lines.append(f"\tcolumn {_quote_tmdl_name(dim.name)} = {dax}")

    for measure in table.measures:
        dax = emit_dax(measure.expr, table_name=table.name, in_row_context=False)
        if "\n" in dax:
            lines.append(f"\tmeasure {_quote_tmdl_name(measure.name)} = ```")
            for dax_line in dax.splitlines():
                lines.append(f"\t\t{dax_line}")
            lines.append("\t\t```")
        else:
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


def _format_expression_tmdl(pipeline: EtlPipeline) -> str:
    m_text = emit_m(EtlIR(pipelines=(pipeline,))).rstrip()
    lines = [f"expression {_quote_tmdl_name(pipeline.name)} ="]
    for m_line in m_text.splitlines():
        lines.append(f"\t{m_line}")
    return "\n".join(lines)


def write_pbip_project(bundle: ProjectBundle, output_dir: Path | str) -> Path:
    """Write a ProjectBundle as a Power BI Project (PBIP) folder."""
    out = Path(output_dir)
    normalized = ensure_bundle_layers(bundle, data_dir_prefix="data")

    project_name = normalized.ir.name or out.name
    pbip_file = safe_child_path(out, f"{project_name}.pbip", label="project")
    report_dir = safe_child_path(out, f"{project_name}.Report", label="report directory")
    model_dir = safe_child_path(
        out, f"{project_name}.SemanticModel", label="semantic model directory"
    )
    def_dir = model_dir / "definition"
    tables_dir = def_dir / "tables"
    data_dir = out / "data"

    # Validate all output file names before creating directories or writing files.
    parquet_targets: list[tuple[Path, pl.DataFrame]] = [
        (safe_child_path(data_dir, f"{table_name}.parquet", label="table"), df)
        for table_name, df in normalized.data_tables.items()
    ]
    tmdl_targets: list[tuple[Path, TableIR]] = [
        (safe_child_path(tables_dir, f"{table.name}.tmdl", label="table"), table)
        for table in normalized.ir.semantic.tables
    ]

    out.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    if parquet_targets:
        data_dir.mkdir(parents=True, exist_ok=True)
        for pq_path, df in parquet_targets:
            df.write_parquet(pq_path)

    pbip_payload = {
        "version": "1.0",
        "artifacts": [{"report": {"path": f"{project_name}.Report"}}],
        "settings": {"enableAutoRecovery": True},
    }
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
    table_names = {t.name for t in normalized.ir.semantic.tables}
    for tmdl_path, table in tmdl_targets:
        table_tmdl = _format_table_tmdl(table, pipelines_by_name.get(table.name))
        tmdl_path.write_text(table_tmdl, encoding="utf-8")

    staging_pipelines = [p for p in normalized.ir.etl.pipelines if p.name not in table_names]
    if staging_pipelines:
        expr_blocks = [_format_expression_tmdl(pipe) for pipe in staging_pipelines]
        (def_dir / "expressions.tmdl").write_text(
            "\n\n".join(expr_blocks) + "\n",
            encoding="utf-8",
        )

    return pbip_file
