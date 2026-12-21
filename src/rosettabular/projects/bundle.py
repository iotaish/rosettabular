"""Shared project bundle container and schema normalization helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

import polars as pl
from polars.datatypes import DataTypeClass

from rosettabular.ir import (
    ColumnIR,
    DataType,
    EtlIR,
    EtlPipeline,
    EtlStep,
    ProjectIR,
    RosettabularError,
    SemanticIR,
    SourceStep,
    TableIR,
    make_diagnostic,
)

_IR_TO_POLARS: dict[DataType, pl.DataType | DataTypeClass] = {
    "int64": pl.Int64,
    "float64": pl.Float64,
    "decimal": pl.Decimal(18, 4),
    "string": pl.String,
    "bool": pl.Boolean,
    "date": pl.Date,
    "datetime": pl.Datetime,
}


def ir_dtype_to_polars(data_type: DataType) -> pl.DataType | DataTypeClass:
    """Convert canonical IR DataType to a Polars DataType."""
    return _IR_TO_POLARS[data_type]


def polars_dtype_to_ir(dtype: pl.DataType) -> DataType:
    """Convert a Polars DataType to canonical IR DataType."""
    if dtype == pl.Boolean:
        return "bool"
    if dtype.is_integer():
        return "int64"
    if isinstance(dtype, pl.Decimal):
        return "decimal"
    if dtype.is_float():
        return "float64"
    if dtype == pl.Date:
        return "date"
    if isinstance(dtype, pl.Datetime):
        return "datetime"
    return "string"


def infer_table_ir_from_df(name: str, df: pl.DataFrame, source_path: str) -> TableIR:
    """Build a base TableIR with column schema inferred from a Polars DataFrame."""
    columns = tuple(
        ColumnIR(name=col_name, data_type=polars_dtype_to_ir(dtype))
        for col_name, dtype in df.schema.items()
    )
    return TableIR(name=name, source_path=source_path, columns=columns)


@dataclass(frozen=True)
class ProjectBundle:
    """Complete project payload pairing canonical ProjectIR with table data."""

    ir: ProjectIR
    data_tables: dict[str, pl.DataFrame] = field(default_factory=dict)


def safe_child_path(base_dir: Path, filename: str, *, label: str) -> Path:
    """Resolve a direct child path under ``base_dir``, rejecting traversal attempts."""
    if (
        not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or "\x00" in filename
    ):
        raise RosettabularError(
            make_diagnostic(
                "IO_UNSAFE_PATH",
                f"Unsafe {label} name {filename!r}",
                source=str(base_dir),
                line=1,
                column=1,
            )
        )
    base_resolved = base_dir.resolve()
    candidate = (base_dir / filename).resolve()
    if not candidate.is_relative_to(base_resolved) or candidate == base_resolved:
        raise RosettabularError(
            make_diagnostic(
                "IO_UNSAFE_PATH",
                f"Path for {label} escapes base directory: {filename!r}",
                source=str(base_dir),
                line=1,
                column=1,
            )
        )
    return base_dir / filename


def _resolve_table_name(raw_path: str, fallback_name: str, available: set[str]) -> str | None:
    if fallback_name in available:
        return fallback_name
    stem = PureWindowsPath(raw_path).stem if raw_path else ""
    if stem and stem in available:
        return stem
    return None


def ensure_bundle_layers(bundle: ProjectBundle, *, data_dir_prefix: str = "data") -> ProjectBundle:
    """Normalize source paths and fill missing minimal ETL/Semantic layers from data tables."""
    available = set(bundle.data_tables.keys())

    # Normalize existing ETL pipelines or synthesize source-only pipelines.
    new_pipelines: list[EtlPipeline] = []
    if bundle.ir.etl.pipelines:
        for pipe in bundle.ir.etl.pipelines:
            new_steps: list[EtlStep] = []
            for step in pipe.steps:
                if isinstance(step, SourceStep):
                    matched = _resolve_table_name(step.path, pipe.name, available)
                    if matched is not None:
                        new_steps.append(
                            SourceStep(
                                op="source",
                                format="parquet",
                                path=f"{data_dir_prefix}/{matched}.parquet",
                            )
                        )
                    else:
                        new_steps.append(step)
                else:
                    new_steps.append(step)
            new_pipelines.append(EtlPipeline(name=pipe.name, steps=tuple(new_steps)))
    else:
        table_names = [t.name for t in bundle.ir.semantic.tables] or sorted(available)
        for tname in table_names:
            new_pipelines.append(
                EtlPipeline(
                    name=tname,
                    steps=(
                        SourceStep(
                            op="source",
                            format="parquet",
                            path=f"{data_dir_prefix}/{tname}.parquet",
                        ),
                    ),
                )
            )

    # Normalize existing Semantic tables or synthesize base schemas from DataFrames.
    new_tables: list[TableIR] = []
    if bundle.ir.semantic.tables:
        for table in bundle.ir.semantic.tables:
            matched = _resolve_table_name(table.source_path, table.name, available)
            src_path = (
                f"{data_dir_prefix}/{matched}.parquet"
                if matched is not None
                else table.source_path or f"{data_dir_prefix}/{table.name}.parquet"
            )
            cols = table.columns
            if not cols and matched is not None and matched in bundle.data_tables:
                cols = infer_table_ir_from_df(
                    table.name, bundle.data_tables[matched], src_path
                ).columns
            new_tables.append(
                TableIR(
                    name=table.name,
                    source_path=src_path,
                    columns=cols,
                    primary_key=table.primary_key,
                    dimensions=table.dimensions,
                    measures=table.measures,
                )
            )
    else:
        for tname in sorted(available):
            new_tables.append(
                infer_table_ir_from_df(
                    tname,
                    bundle.data_tables[tname],
                    f"{data_dir_prefix}/{tname}.parquet",
                )
            )

    new_ir = ProjectIR(
        name=bundle.ir.name,
        etl=EtlIR(pipelines=tuple(new_pipelines)),
        semantic=SemanticIR(
            tables=tuple(new_tables),
            relationships=bundle.ir.semantic.relationships,
        ),
        diagnostics=bundle.ir.diagnostics,
    )
    return ProjectBundle(ir=new_ir, data_tables=dict(bundle.data_tables))


def normalize_bundle_for_data_dir(
    bundle: ProjectBundle,
    data_dir_prefix: str = "data",
) -> ProjectBundle:
    """Normalize existing ETL/Semantic source paths to ``<data_dir_prefix>/<table>.parquet``."""
    available = set(bundle.data_tables.keys())
    new_pipelines: list[EtlPipeline] = []
    for pipe in bundle.ir.etl.pipelines:
        new_steps: list[EtlStep] = []
        for step in pipe.steps:
            if isinstance(step, SourceStep):
                matched = _resolve_table_name(step.path, pipe.name, available)
                if matched is not None:
                    new_steps.append(
                        SourceStep(
                            op="source",
                            format="parquet",
                            path=f"{data_dir_prefix}/{matched}.parquet",
                        )
                    )
                else:
                    new_steps.append(step)
            else:
                new_steps.append(step)
        new_pipelines.append(EtlPipeline(name=pipe.name, steps=tuple(new_steps)))

    new_tables: list[TableIR] = []
    for table in bundle.ir.semantic.tables:
        matched = _resolve_table_name(table.source_path, table.name, available)
        src_path = (
            f"{data_dir_prefix}/{matched}.parquet" if matched is not None else table.source_path
        )
        new_tables.append(
            TableIR(
                name=table.name,
                source_path=src_path,
                columns=table.columns,
                primary_key=table.primary_key,
                dimensions=table.dimensions,
                measures=table.measures,
            )
        )

    new_ir = ProjectIR(
        name=bundle.ir.name,
        etl=EtlIR(pipelines=tuple(new_pipelines)),
        semantic=SemanticIR(
            tables=tuple(new_tables),
            relationships=bundle.ir.semantic.relationships,
        ),
        diagnostics=bundle.ir.diagnostics,
    )
    return ProjectBundle(ir=new_ir, data_tables=dict(bundle.data_tables))
