"""Write a ProjectBundle as a .pbix file via the optional pbix-mcp dependency.

``pbix-mcp`` is a clean-room, pure-Python reimplementation of the PBIX binary
format (including the VertiPaq ``DataModel``). It is an optional dependency
(``rosettabular[pbix]`` extra) so the core package stays lightweight; when it
is not installed, :func:`write_pbix_project` raises a ``PBIX_WRITE_DEPS_MISSING``
diagnostic instead of failing silently.

Scope of this writer (v1):

- Data tables are embedded as VertiPaq tables (all seven canonical data types;
  ``date`` maps to ``DateTime`` because the builder has no pure Date type).
- Measures are attached as DAX measures via the existing :func:`emit_dax`.
- Many-to-one relationships are attached with single-direction cross-filtering.
- Calculated columns (``Dimensions``) and ETL M pipelines are NOT embedded yet;
  warning diagnostics (``PBIX_DIMENSIONS_NOT_EMBEDDED`` / ``PBIX_M_NOT_EMBEDDED``)
  are emitted instead of silently dropping them. Partitions are auto-generated
  "Enter data" queries, so the file opens with data but Refresh re-enters the
  embedded rows rather than re-running the transpiled M.
"""

from __future__ import annotations

import datetime as dt
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

from rosettabular.emitters.dax_emitter import emit_dax
from rosettabular.ir import DataType, Diagnostic, RosettabularError, make_diagnostic
from rosettabular.projects.bundle import ProjectBundle, ensure_bundle_layers

_PBIX_TYPE_MAP: dict[DataType, str] = {
    "int64": "Int64",
    "float64": "Double",
    "decimal": "Decimal",
    "string": "String",
    "bool": "Boolean",
    "date": "DateTime",
    "datetime": "DateTime",
}


def _load_builder_type() -> Any:
    """Import ``PBIXBuilder`` lazily so the core package works without the extra."""
    try:
        from pbix_mcp.builder import PBIXBuilder  # pyright: ignore[reportMissingTypeStubs]
    except ImportError as exc:
        raise RosettabularError(
            make_diagnostic(
                "PBIX_WRITE_DEPS_MISSING",
                "Writing .pbix requires the optional 'pbix' extra (pbix-mcp)",
                hint="Install with: uv add 'rosettabular[pbix]'",
            )
        ) from exc
    return PBIXBuilder


def _cell_value(value: object) -> object:
    """Convert a Polars cell value into a value pbix-mcp can encode."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            return value.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return value
    if isinstance(value, dt.date):
        # The builder has no pure Date type; DateTime covers it.
        return dt.datetime(value.year, value.month, value.day)
    return value


def _note(diagnostic: Diagnostic, diagnostics: list[Diagnostic] | None) -> None:
    """Collect a warning diagnostic, or surface it via ``warnings.warn``."""
    if diagnostics is not None:
        diagnostics.append(diagnostic)
    else:
        warnings.warn(f"[{diagnostic.code}] {diagnostic.message}", stacklevel=3)


def write_pbix_project(
    bundle: ProjectBundle,
    pbix_path: Path | str,
    *,
    diagnostics: list[Diagnostic] | None = None,
) -> Path:
    """Write a ProjectBundle as a ``.pbix`` file using the optional pbix-mcp extra.

    Warning diagnostics are collected into ``diagnostics`` when given, otherwise
    surfaced via ``warnings.warn``. Any failure raises :class:`RosettabularError`
    with a ``PBIX_WRITE_FAILED`` diagnostic; no partial file is left behind.
    """
    out = Path(pbix_path)
    # Check optional dependency before creating output directories.
    builder_type = _load_builder_type()
    # Capture before normalization: ensure_bundle_layers synthesizes source-only
    # pipelines from data tables, which must not trigger the M warning by itself.
    source_has_etl = bool(bundle.ir.etl.pipelines)
    normalized = ensure_bundle_layers(bundle, data_dir_prefix="data")

    tmp_path: Path | None = None
    tz_warned: set[tuple[str, str]] = set()
    try:
        builder = builder_type(normalized.ir.name)
        for tbl in normalized.ir.semantic.tables:
            columns = [
                {"name": c.name, "data_type": _PBIX_TYPE_MAP[c.data_type]} for c in tbl.columns
            ]
            df = normalized.data_tables.get(tbl.name)
            rows = None
            if df is not None:
                rows = []
                for row in df.iter_rows():
                    row_dict: dict[str, object] = {}
                    for name, value in zip(df.columns, row, strict=True):
                        if (
                            isinstance(value, dt.datetime)
                            and value.tzinfo is not None
                            and (tbl.name, name) not in tz_warned
                        ):
                            tz_warned.add((tbl.name, name))
                            _note(
                                make_diagnostic(
                                    "PBIX_TIMEZONE_NORMALIZED",
                                    f"Timezone-aware datetime values in '{tbl.name}.{name}' were "
                                    "normalized to naive UTC for .pbix output",
                                    severity="warning",
                                    source=f"{tbl.name}.{name}",
                                ),
                                diagnostics,
                            )
                        row_dict[name] = _cell_value(value)
                    rows.append(row_dict)
            builder.add_table(tbl.name, columns, rows=rows)
            for measure in tbl.measures:
                builder.add_measure(
                    tbl.name, measure.name, emit_dax(measure.expr, table_name=tbl.name)
                )
            if tbl.dimensions:
                _note(
                    make_diagnostic(
                        "PBIX_DIMENSIONS_NOT_EMBEDDED",
                        f"Calculated columns on table '{tbl.name}' are not embedded in .pbix output yet: "
                        + ", ".join(d.name for d in tbl.dimensions),
                        severity="warning",
                        hint="Calculated columns require a follow-up pbix-mcp integration",
                    ),
                    diagnostics,
                )
        for rel in normalized.ir.semantic.relationships:
            builder.add_relationship(
                rel.from_table,
                rel.from_column,
                rel.to_table,
                rel.to_column,
                auto_orient=False,
            )
        if source_has_etl:
            _note(
                make_diagnostic(
                    "PBIX_M_NOT_EMBEDDED",
                    "ETL M pipelines are not embedded as partition queries in .pbix output yet; "
                    "partitions are auto-generated 'Enter data' queries",
                    severity="warning",
                    hint="Refresh in Power BI Desktop re-enters embedded rows instead of re-running M",
                ),
                diagnostics,
            )
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out.stem}_",
            suffix=".pbix.tmp",
            dir=out.parent,
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        builder.save(str(tmp_path))
        os.replace(tmp_path, out)
        tmp_path = None
    except RosettabularError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise RosettabularError(
            make_diagnostic(
                "PBIX_WRITE_FAILED",
                f"Failed to write .pbix via pbix-mcp: {exc}",
                source=str(out),
            )
        ) from exc
    return out
