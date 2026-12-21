"""Executable uv Python project writer and reader."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import polars as pl

from rosettabular.emitters import emit_malloy, emit_polars
from rosettabular.ir import EtlIR, ParseError, ProjectIR, SemanticIR, TableIR, make_diagnostic
from rosettabular.parsers import parse_malloy, parse_polars
from rosettabular.projects.bundle import (
    ProjectBundle,
    ensure_bundle_layers,
    infer_table_ir_from_df,
    safe_child_path,
)

_SAFE_PKG_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _sanitize_project_name(name: str) -> str:
    cleaned = _SAFE_PKG_NAME_RE.sub("-", name.strip().lower()).strip("-_")
    return cleaned or "rosettabular-project"


def _build_main_py() -> str:
    return """\"\"\"Entry point verifying ETL pipelines and Parquet datasets with DuckDB.\"\"\"

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import polars as pl


def main() -> None:
    project_root = Path(__file__).resolve().parent
    os.chdir(project_root)

    from etl import pipeline

    for name, value in vars(pipeline).items():
        if isinstance(value, pl.LazyFrame):
            df = value.collect()
            print(f"[ETL] {name}: {df.height} rows, {df.width} cols")

    data_dir = project_root / "data"
    if data_dir.exists():
        con = duckdb.connect()
        try:
            for pq_file in sorted(data_dir.glob("*.parquet")):
                cur = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(pq_file)])
                row = cur.fetchone()
                count = row[0] if row is not None else 0
                print(f"[DuckDB] {pq_file.name}: {count} rows")
        finally:
            con.close()


if __name__ == "__main__":
    main()
"""


def _has_executable_python(source: str) -> bool:
    return any(line.strip() and not line.strip().startswith("#") for line in source.splitlines())


def write_python_project(bundle: ProjectBundle, output_dir: Path | str) -> Path:
    """Write a ProjectBundle as a runnable uv Python project directory."""
    out = Path(output_dir)
    data_dir = out / "data"
    etl_dir = out / "etl"
    semantic_dir = out / "semantic"

    normalized = ensure_bundle_layers(bundle, data_dir_prefix="data")
    parquet_targets: list[tuple[Path, pl.DataFrame]] = [
        (safe_child_path(data_dir, f"{table_name}.parquet", label="table"), df)
        for table_name, df in normalized.data_tables.items()
    ]

    out.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    etl_dir.mkdir(parents=True, exist_ok=True)
    semantic_dir.mkdir(parents=True, exist_ok=True)

    for pq_path, df in parquet_targets:
        df.write_parquet(pq_path)

    pkg_name = _sanitize_project_name(normalized.ir.name)
    pyproject_text = (
        "[project]\n"
        f'name = "{pkg_name}"\n'
        'version = "0.1.0"\n'
        'requires-python = ">=3.12"\n'
        'dependencies = ["polars>=1.0", "duckdb>=1.0"]\n'
    )
    (out / "pyproject.toml").write_text(pyproject_text, encoding="utf-8")
    (out / ".python-version").write_text("3.12\n", encoding="utf-8")
    (etl_dir / "__init__.py").write_text(
        '"""Generated Polars ETL pipelines."""\n', encoding="utf-8"
    )
    pipeline_code = (
        emit_polars(normalized.ir.etl) if normalized.ir.etl.pipelines else "# No ETL pipelines\n"
    )
    (etl_dir / "pipeline.py").write_text(pipeline_code, encoding="utf-8")
    (semantic_dir / "model.malloy").write_text(
        emit_malloy(normalized.ir.semantic), encoding="utf-8"
    )
    (out / "main.py").write_text(_build_main_py(), encoding="utf-8")
    return out


def read_python_project(project_dir: Path | str) -> ProjectBundle:
    """Read a generated uv Python project directory back into a ProjectBundle."""
    root = Path(project_dir)
    if not root.is_dir():
        raise ParseError(
            make_diagnostic(
                "PYTHON_PROJECT_NOT_FOUND",
                f"Python project directory not found: {root}",
                source=str(root),
                line=1,
                column=1,
            )
        )
    project_name = root.name
    pyproject_path = root / "pyproject.toml"
    if pyproject_path.exists():
        try:
            meta = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ParseError(
                make_diagnostic(
                    "PYTHON_INVALID_PYPROJECT",
                    f"Failed to parse pyproject.toml: {exc}",
                    source=str(pyproject_path),
                    line=1,
                    column=1,
                )
            ) from exc
        raw_name = meta.get("project", {}).get("name")
        if isinstance(raw_name, str) and raw_name.strip():
            project_name = raw_name.strip()

    data_tables: dict[str, pl.DataFrame] = {}
    data_dir = root / "data"
    if data_dir.exists():
        for pq_path in sorted(data_dir.glob("*.parquet")):
            data_tables[pq_path.stem] = pl.read_parquet(pq_path)

    etl_ir = EtlIR()
    pipeline_path = root / "etl" / "pipeline.py"
    if pipeline_path.exists():
        pipeline_text = pipeline_path.read_text(encoding="utf-8")
        if _has_executable_python(pipeline_text):
            etl_ir = parse_polars(
                pipeline_text,
                source_name=str(pipeline_path),
            )

    semantic_ir = SemanticIR()
    malloy_path = root / "semantic" / "model.malloy"
    if malloy_path.exists():
        parsed_sem = parse_malloy(
            malloy_path.read_text(encoding="utf-8"),
            source_name=str(malloy_path),
        )
        enriched_tables: list[TableIR] = []
        for table in parsed_sem.tables:
            if not table.columns and table.name in data_tables:
                cols = infer_table_ir_from_df(
                    table.name, data_tables[table.name], table.source_path
                ).columns
                enriched_tables.append(
                    TableIR(
                        name=table.name,
                        source_path=table.source_path,
                        columns=cols,
                        primary_key=table.primary_key,
                        dimensions=table.dimensions,
                        measures=table.measures,
                    )
                )
            else:
                enriched_tables.append(table)
        semantic_ir = SemanticIR(
            tables=tuple(enriched_tables),
            relationships=parsed_sem.relationships,
        )

    ir = ProjectIR(name=project_name, etl=etl_ir, semantic=semantic_ir)
    return ProjectBundle(ir=ir, data_tables=data_tables)
