"""Typer CLI for rosettabular."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer

from rosettabular import __version__
from rosettabular.emitters import compile_malloy, emit_m, emit_malloy, emit_polars, emit_tmdl
from rosettabular.io import excel_to_parquet as convert_excel_to_parquet
from rosettabular.ir import DataType, Diagnostic, ProjectIR, RosettabularError
from rosettabular.parsers import parse_m, parse_malloy, parse_polars, parse_tmdl
from rosettabular.projects import (
    audit_project,
    detect_project_format,
    format_audit_report,
    read_excel_project,
    read_pbip_project,
    read_pbit,
    read_pbix,
    read_python_project,
    write_excel_project,
    write_pbip_project,
    write_pbit,
    write_pbix_project,
    write_python_project,
)

app = typer.Typer(
    name="rosettabular",
    help="Bidirectional transpiler between Excel/Power BI and Polars/Malloy via canonical IR.",
    no_args_is_help=True,
)

FormatName = Literal["m", "polars", "tmdl", "malloy"]
ValidateFormat = Literal["polars", "malloy"]
ProjectFormat = Literal["excel", "pbip", "pbit", "pbix", "python"]

_ETL_FORMATS: frozenset[str] = frozenset({"m", "polars"})
_SEMANTIC_FORMATS: frozenset[str] = frozenset({"tmdl", "malloy"})
_DATA_TYPE_MAP: dict[str, DataType] = {
    "int64": "int64",
    "float64": "float64",
    "decimal": "decimal",
    "string": "string",
    "bool": "bool",
    "date": "date",
    "datetime": "datetime",
}


def _read_source(input_path: Path | None) -> tuple[str, str]:
    if input_path is None:
        return (sys.stdin.read(), "<stdin>")
    if not input_path.exists():
        typer.echo(f"Error: input file not found: {input_path}", err=True)
        raise typer.Exit(code=1)
    if not input_path.is_file():
        typer.echo(f"Error: input path is not a file: {input_path}", err=True)
        raise typer.Exit(code=1)
    try:
        return (input_path.read_text(encoding="utf-8"), str(input_path))
    except (OSError, UnicodeDecodeError) as exc:
        typer.echo(f"Error: failed to read input file '{input_path}': {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _write_output(text: str, output_path: Path | None) -> None:
    if output_path is None:
        typer.echo(text, nl=False)
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")


def _parse_schema_spec(schema_spec: str) -> dict[str, DataType]:
    schema: dict[str, DataType] = {}
    for entry in schema_spec.split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" not in item:
            typer.echo(
                f"Error: invalid schema entry '{item}' (expected column:type)",
                err=True,
            )
            raise typer.Exit(code=1)
        col_name, type_name = item.split(":", 1)
        col = col_name.strip()
        dtype = type_name.strip()
        if not col or dtype not in _DATA_TYPE_MAP:
            valid = ", ".join(sorted(_DATA_TYPE_MAP))
            typer.echo(
                f"Error: invalid schema type '{dtype}' for column '{col}' (valid: {valid})",
                err=True,
            )
            raise typer.Exit(code=1)
        schema[col] = _DATA_TYPE_MAP[dtype]
    return schema


@app.command("transpile")
def transpile_cmd(
    source_format: Annotated[
        FormatName,
        typer.Option("--from", help="Source format (m, polars, tmdl, malloy)."),
    ],
    target_format: Annotated[
        FormatName,
        typer.Option("--to", help="Target format (m, polars, tmdl, malloy)."),
    ],
    input_path: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Input file path (defaults to stdin)."),
    ] = None,
    output_path: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output file path (defaults to stdout)."),
    ] = None,
) -> None:
    """Transpile between formats strictly via canonical IR."""
    in_etl = source_format in _ETL_FORMATS and target_format in _ETL_FORMATS
    in_semantic = source_format in _SEMANTIC_FORMATS and target_format in _SEMANTIC_FORMATS
    if not (in_etl or in_semantic):
        typer.echo(
            f"Error: cannot transpile across tracks ('{source_format}' -> '{target_format}'). "
            "Supported tracks: ETL (m <=> polars) and Semantic (tmdl <=> malloy).",
            err=True,
        )
        raise typer.Exit(code=1)

    content, source_name = _read_source(input_path)
    try:
        if in_etl:
            etl_ir = (
                parse_m(content, source_name=source_name)
                if source_format == "m"
                else parse_polars(content, source_name=source_name)
            )
            result = emit_m(etl_ir) if target_format == "m" else emit_polars(etl_ir)
        else:
            semantic_ir = (
                parse_tmdl(content, source_name=source_name)
                if source_format == "tmdl"
                else parse_malloy(content, source_name=source_name)
            )
            result = emit_tmdl(semantic_ir) if target_format == "tmdl" else emit_malloy(semantic_ir)
    except RosettabularError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    _write_output(result, output_path)


@app.command("excel-to-parquet")
def excel_to_parquet_cmd(
    excel_path: Annotated[Path, typer.Argument(help="Input Excel (.xlsx) file path.")],
    parquet_path: Annotated[Path, typer.Argument(help="Output Parquet (.parquet) file path.")],
    sheet: Annotated[
        str,
        typer.Option("--sheet", help="Worksheet name or 0-based index."),
    ] = "0",
    schema: Annotated[
        str | None,
        typer.Option("--schema", help="Explicit schema as col1:type1,col2:type2."),
    ] = None,
) -> None:
    """Convert an Excel worksheet to Parquet with inferred or explicit schema."""
    parsed_schema = _parse_schema_spec(schema) if schema is not None else None
    try:
        written = convert_excel_to_parquet(
            excel_path,
            parquet_path,
            sheet=sheet,
            schema=parsed_schema,
        )
    except RosettabularError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(str(written))


@app.command("inspect-ir")
def inspect_ir_cmd(
    source_format: Annotated[
        FormatName,
        typer.Option("--from", help="Source format (m, polars, tmdl, malloy)."),
    ],
    input_path: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Input file path (defaults to stdin)."),
    ] = None,
) -> None:
    """Parse input and print the canonical ProjectIR as formatted JSON."""
    content, source_name = _read_source(input_path)
    try:
        if source_format == "m":
            project = ProjectIR(
                name=Path(source_name).stem,
                etl=parse_m(content, source_name=source_name),
            )
        elif source_format == "polars":
            project = ProjectIR(
                name=Path(source_name).stem,
                etl=parse_polars(content, source_name=source_name),
            )
        elif source_format == "tmdl":
            project = ProjectIR(
                name=Path(source_name).stem,
                semantic=parse_tmdl(content, source_name=source_name),
            )
        else:
            project = ProjectIR(
                name=Path(source_name).stem,
                semantic=parse_malloy(content, source_name=source_name),
            )
    except RosettabularError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(project.model_dump_json(indent=2))


@app.command("validate")
def validate_cmd(
    fmt: Annotated[
        ValidateFormat,
        typer.Option("--format", help="Target format to validate (polars, malloy)."),
    ],
    input_path: Annotated[
        Path,
        typer.Option(
            "--input", "-i", help="Path to generated Polars (.py) or Malloy (.malloy) file."
        ),
    ],
    query: Annotated[
        str | None,
        typer.Option("--query", help="Optional Malloy query string to compile to DuckDB SQL."),
    ] = None,
) -> None:
    """Validate generated Polars syntax (ast.parse) or Malloy compilation (malloy-cli)."""
    content, _ = _read_source(input_path)

    if fmt == "polars":
        try:
            ast.parse(content, filename=str(input_path))
        except SyntaxError as exc:
            typer.echo(
                f"[POLARS_SYNTAX_ERROR] {input_path}:{exc.lineno or 1}:{exc.offset or 1}: {exc.msg}",
                err=True,
            )
            raise typer.Exit(code=1) from exc
        typer.echo(f"Valid Polars syntax: {input_path}")
        return

    workdir = (
        input_path.parent.parent
        if input_path.parent.name == "semantic" and (input_path.parent.parent / "data").is_dir()
        else input_path.parent
    )
    try:
        sql = compile_malloy(content, query=query, workdir=workdir)
    except RosettabularError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if query is not None:
        typer.echo(sql)
    else:
        typer.echo(f"Valid Malloy model: {input_path}")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"rosettabular {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Show rosettabular version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Bidirectional transpiler CLI."""
    _ = version


def _detect_project_format(input_path: Path) -> ProjectFormat:
    try:
        return detect_project_format(input_path)
    except ValueError as exc:
        raise typer.BadParameter(f"{exc} Pass --from explicitly.") from exc


@app.command("project")
def project_cmd(
    target_format: Annotated[
        ProjectFormat,
        typer.Option("--to", help="Target project format (python, pbip, pbit, excel, pbix)."),
    ],
    input_path: Annotated[
        Path,
        typer.Option("--input", "-i", help="Source project file or directory path."),
    ],
    output_path: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination project file or directory path."),
    ],
    source_format: Annotated[
        ProjectFormat | None,
        typer.Option(
            "--from",
            help="Source project format (excel, pbip, pbit, pbix, python). Auto-detected when omitted.",
        ),
    ] = None,
) -> None:
    """Transpile an entire Excel / Power BI / uv Python project via ProjectBundle."""
    if not input_path.exists():
        typer.echo(f"Error: input path not found: {input_path}", err=True)
        raise typer.Exit(code=1)

    resolved_from = (
        source_format if source_format is not None else _detect_project_format(input_path)
    )
    write_diags: list[Diagnostic] = []
    try:
        if resolved_from == "excel":
            bundle = read_excel_project(input_path)
        elif resolved_from == "pbip":
            bundle = read_pbip_project(input_path)
        elif resolved_from == "pbit":
            bundle = read_pbit(input_path)
        elif resolved_from == "pbix":
            bundle = read_pbix(input_path)
        else:
            bundle = read_python_project(input_path)

        if target_format == "python":
            written = write_python_project(bundle, output_path)
        elif target_format == "pbip":
            written = write_pbip_project(bundle, output_path)
        elif target_format == "pbit":
            written = write_pbit(bundle, output_path)
        elif target_format == "pbix":
            written = write_pbix_project(bundle, output_path, diagnostics=write_diags)
        else:
            written = write_excel_project(bundle, output_path, diagnostics=write_diags)
    except RosettabularError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    for diag in (*bundle.ir.diagnostics, *write_diags):
        typer.echo(f"[{diag.code}] {diag.message}", err=True)

    typer.echo(str(written))


@app.command("audit")
def audit_cmd(
    input_path: Annotated[
        Path,
        typer.Option("--input", "-i", help="Source project file or directory path to audit."),
    ],
    source_format: Annotated[
        ProjectFormat | None,
        typer.Option(
            "--from",
            help="Source project format (excel, pbip, pbit, pbix, python). Auto-detected when omitted.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Output structured JSON report."),
    ] = False,
    output_path: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output file path (defaults to stdout)."),
    ] = None,
) -> None:
    """Audit safe-subset migration coverage without aborting on unsupported constructs."""
    if not input_path.exists():
        typer.echo(f"Error: input path not found: {input_path}", err=True)
        raise typer.Exit(code=1)

    resolved_from = (
        source_format if source_format is not None else _detect_project_format(input_path)
    )
    try:
        report = audit_project(input_path, source_format=resolved_from)
    except RosettabularError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    text = report.model_dump_json(indent=2) + "\n" if as_json else format_audit_report(report)
    _write_output(text, output_path)


if __name__ == "__main__":
    app()
