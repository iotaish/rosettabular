"""Malloy emitter and malloy-cli compile helper for canonical SemanticIR."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from rosettabular.ir.diagnostics import EmitError, make_diagnostic
from rosettabular.ir.etl_ir import BinaryOp
from rosettabular.ir.semantic_ir import (
    AggExpr,
    ColumnExpr,
    DivideExpr,
    FilteredExpr,
    MeasureRefExpr,
    RelationshipIR,
    SemanticBinaryExpr,
    SemanticExpr,
    SemanticFuncExpr,
    SemanticIfExpr,
    SemanticIR,
    SemanticIsNullExpr,
    SemanticLiteralExpr,
    SemanticUnaryExpr,
    SwitchExpr,
    TableIR,
)

_MALLOY_OP_EMIT: dict[BinaryOp, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "eq": "=",
    "ne": "!=",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "and": "and",
    "or": "or",
}

_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_MALLOY_RESERVED_KEYWORDS: frozenset[str] = frozenset(
    {
        "accept",
        "aggregate",
        "all",
        "and",
        "as",
        "asc",
        "avg",
        "boolean",
        "by",
        "calculate",
        "case",
        "concat",
        "connection",
        "count",
        "date",
        "day",
        "declare",
        "desc",
        "dimension",
        "duckdb",
        "else",
        "end",
        "except",
        "extend",
        "false",
        "for",
        "from",
        "group_by",
        "has",
        "having",
        "hour",
        "ignore",
        "import",
        "in",
        "include",
        "index",
        "is",
        "join_cross",
        "join_many",
        "join_one",
        "like",
        "limit",
        "lower",
        "max",
        "measure",
        "min",
        "minute",
        "month",
        "nest",
        "not",
        "now",
        "null",
        "number",
        "on",
        "or",
        "order",
        "pick",
        "primary_key",
        "project",
        "quarter",
        "query",
        "refine",
        "rename",
        "run",
        "second",
        "select",
        "source",
        "sql",
        "string",
        "sum",
        "then",
        "timestamp",
        "timezone",
        "to",
        "top",
        "trim",
        "true",
        "upper",
        "view",
        "week",
        "when",
        "where",
        "with",
        "year",
    }
)


def _quote_ident(name: str) -> str:
    if "`" in name:
        raise EmitError(
            make_diagnostic(
                "MALLOY_INVALID_IDENT",
                f"Malloy identifier cannot contain backticks: {name!r}",
            )
        )
    if _SIMPLE_IDENT_RE.match(name) and name.lower() not in _MALLOY_RESERVED_KEYWORDS:
        return name
    return f"`{name}`"


def _escape_single(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _format_column(col: ColumnExpr) -> str:
    if col.table is None:
        return _quote_ident(col.column)
    return f"{_quote_ident(col.table)}.{_quote_ident(col.column)}"


def _emit_expr(expr: SemanticExpr) -> str:
    if isinstance(expr, ColumnExpr):
        return _format_column(expr)
    if isinstance(expr, MeasureRefExpr):
        return _quote_ident(expr.name)
    if isinstance(expr, SemanticLiteralExpr):
        val = expr.value
        if val is None:
            return "null"
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, (int, float)):
            if isinstance(val, float) and not math.isfinite(val):
                raise EmitError(
                    make_diagnostic(
                        "MALLOY_NON_FINITE_FLOAT",
                        f"Non-finite float literal is not supported in Malloy: {val!r}",
                    )
                )
            return repr(val)
        return f"'{_escape_single(val)}'"
    if isinstance(expr, AggExpr):
        if expr.func == "count":
            if expr.column is None:
                return "count()"
            return f"count() {{ where: {_format_column(expr.column)} is not null }}"
        if expr.column is None:
            raise EmitError(
                make_diagnostic(
                    "MALLOY_EMIT_AGG_ERROR",
                    f"Aggregation '{expr.func}' requires a column reference",
                )
            )
        if expr.func == "distinct_count":
            return f"count({_format_column(expr.column)})"
        return f"{expr.func}({_format_column(expr.column)})"
    if isinstance(expr, SemanticBinaryExpr):
        op = _MALLOY_OP_EMIT[expr.op]
        return f"({_emit_expr(expr.left)} {op} {_emit_expr(expr.right)})"
    if isinstance(expr, SemanticUnaryExpr):
        if expr.op == "neg":
            return f"(-{_emit_expr(expr.operand)})"
        return f"(not {_emit_expr(expr.operand)})"
    if isinstance(expr, DivideExpr):
        alt = _emit_expr(expr.alternate) if expr.alternate is not None else "null"
        den = _emit_expr(expr.denominator)
        num = _emit_expr(expr.numerator)
        return f"(pick {alt} when ({den} = 0 or {den} is null) else ({num} / {den}))"
    if isinstance(expr, SemanticIfExpr):
        return (
            f"(pick {_emit_expr(expr.then_expr)} "
            f"when {_emit_expr(expr.condition)} "
            f"else {_emit_expr(expr.else_expr)})"
        )
    if isinstance(expr, FilteredExpr):
        filters_stack: list[tuple[SemanticExpr, ...]] = []
        cur: SemanticExpr = expr
        while isinstance(cur, FilteredExpr):
            if not cur.filters:
                raise EmitError(
                    make_diagnostic(
                        "MALLOY_EMIT_EMPTY_FILTERS",
                        "FilteredExpr must contain at least one filter",
                    )
                )
            filters_stack.append(cur.filters)
            cur = cur.expr
        flat_filters: list[SemanticExpr] = []
        for flts in reversed(filters_stack):
            flat_filters.extend(flts)
        filter_parts = [_emit_expr(f) for f in flat_filters]
        if isinstance(cur, AggExpr) and cur.func == "count" and cur.column is not None:
            all_filters = [f"{_format_column(cur.column)} is not null", *filter_parts]
            return f"count() {{ where: {', '.join(all_filters)} }}"
        base = _emit_expr(cur)
        return f"{base} {{ where: {', '.join(filter_parts)} }}"
    if isinstance(expr, SemanticIsNullExpr):
        op = "is not null" if expr.negated else "is null"
        return f"({_emit_expr(expr.expr)} {op})"
    if isinstance(expr, SwitchExpr):
        if not expr.cases:
            raise EmitError(
                make_diagnostic(
                    "MALLOY_EMIT_EMPTY_SWITCH",
                    "SwitchExpr must contain at least one case",
                )
            )
        clauses = " ".join(
            f"pick {_emit_expr(c.result)} when {_emit_expr(c.condition)}" for c in expr.cases
        )
        return f"({clauses} else {_emit_expr(expr.default)})"
    if isinstance(expr, SemanticFuncExpr):
        args_str = ", ".join(_emit_expr(a) for a in expr.args)
        return f"{expr.func}({args_str})"
    raise EmitError(make_diagnostic("MALLOY_EMIT_ERROR", f"Unsupported SemanticExpr: {expr!r}"))


def _topo_sort_tables(
    tables: tuple[TableIR, ...],
    relationships: tuple[RelationshipIR, ...],
) -> list[TableIR]:
    by_name = {t.name: t for t in tables}
    deps: dict[str, list[str]] = {t.name: [] for t in tables}
    for rel in relationships:
        if rel.from_table in deps and rel.to_table in by_name:
            deps[rel.from_table].append(rel.to_table)

    visited: set[str] = set()
    visiting: set[str] = set()
    ordered: list[TableIR] = []

    def visit(table_name: str) -> None:
        if table_name in visited:
            return
        if table_name in visiting:
            raise EmitError(
                make_diagnostic(
                    "MALLOY_CYCLE_ERROR",
                    f"Cyclic relationship detected involving table '{table_name}'",
                )
            )
        visiting.add(table_name)
        for dep in deps.get(table_name, []):
            visit(dep)
        visiting.remove(table_name)
        visited.add(table_name)
        ordered.append(by_name[table_name])

    for table in tables:
        visit(table.name)
    return ordered


def emit_malloy(semantic_ir: SemanticIR) -> str:
    """Emit canonical SemanticIR as a valid Malloy model using DuckDB tables."""
    table_names: set[str] = set()
    for table in semantic_ir.tables:
        if table.name in table_names:
            raise EmitError(
                make_diagnostic(
                    "MALLOY_DUPLICATE_TABLE",
                    f"Duplicate table name '{table.name}' in SemanticIR",
                )
            )
        table_names.add(table.name)

    seen_joins: set[tuple[str, str]] = set()
    for rel in semantic_ir.relationships:
        if rel.from_table not in table_names:
            raise EmitError(
                make_diagnostic(
                    "MALLOY_DANGLING_RELATIONSHIP",
                    f"Relationship references unknown from_table '{rel.from_table}'",
                )
            )
        if rel.to_table not in table_names:
            raise EmitError(
                make_diagnostic(
                    "MALLOY_DANGLING_RELATIONSHIP",
                    f"Relationship references unknown to_table '{rel.to_table}'",
                )
            )
        pair = (rel.from_table, rel.to_table)
        if pair in seen_joins:
            raise EmitError(
                make_diagnostic(
                    "MALLOY_DUPLICATE_JOIN",
                    f"Duplicate join_one target '{rel.to_table}' from table '{rel.from_table}'",
                )
            )
        seen_joins.add(pair)

    ordered = _topo_sort_tables(semantic_ir.tables, semantic_ir.relationships)
    rels_by_from: dict[str, list[RelationshipIR]] = {}
    for rel in semantic_ir.relationships:
        rels_by_from.setdefault(rel.from_table, []).append(rel)

    blocks: list[str] = []
    for table in ordered:
        lines: list[str] = []
        for col in table.columns:
            lines.append(f"-- @column {col.name}: {col.data_type}")

        table_rels = rels_by_from.get(table.name, [])
        has_body = bool(table.primary_key or table_rels or table.dimensions or table.measures)
        header = f"source: {_quote_ident(table.name)} is duckdb.table('{_escape_single(table.source_path)}')"
        if not has_body:
            lines.append(header)
            blocks.append("\n".join(lines))
            continue

        lines.append(f"{header} extend {{")
        if table.primary_key is not None:
            lines.append(f"  primary_key: {_quote_ident(table.primary_key)}")
        for rel in table_rels:
            lines.append(
                f"  join_one: {_quote_ident(rel.to_table)} on "
                f"{_quote_ident(rel.from_column)} = {_quote_ident(rel.to_table)}.{_quote_ident(rel.to_column)}"
            )
        if table.dimensions:
            lines.append("")
            lines.append("  dimension:")
            for dim in table.dimensions:
                lines.append(f"    {_quote_ident(dim.name)} is {_emit_expr(dim.expr)}")
        if table.measures:
            lines.append("")
            lines.append("  measure:")
            for measure in table.measures:
                lines.append(f"    {_quote_ident(measure.name)} is {_emit_expr(measure.expr)}")
        lines.append("}")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _malloy_cli_command() -> list[str]:
    binary = shutil.which("malloy-cli")
    if binary is not None:
        return [binary]
    return ["npx", "--yes", "@malloydata/cli"]


def compile_malloy(
    malloy_source: str,
    *,
    query: str | None = None,
    workdir: Path | None = None,
) -> str:
    """Compile a Malloy model (and optional query) into DuckDB SQL via malloy-cli."""
    cmd_base = _malloy_cli_command()
    if workdir is not None:
        workdir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=workdir,
            prefix=".rosettabular_tmp_",
            suffix=".malloy",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tmp:
            tmp.write(malloy_source)
            model_path = Path(tmp.name)
        try:
            return _run_malloy_compile(cmd_base, model_path, query)
        finally:
            model_path.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory() as td:
        model_path = Path(td) / "model.malloy"
        model_path.write_text(malloy_source, encoding="utf-8")
        return _run_malloy_compile(cmd_base, model_path, query)


def _run_malloy_compile(cmd_base: list[str], model_path: Path, query: str | None) -> str:
    cmd = [*cmd_base, "compile", str(model_path)]
    if query is not None:
        cmd.append(query)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(model_path.parent),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise EmitError(
            make_diagnostic(
                "MALLOY_CLI_NOT_FOUND",
                f"Failed to execute malloy-cli ({cmd[0]}): {exc}",
                source=str(model_path),
                line=1,
                column=1,
                hint="Install @malloydata/cli (malloy-cli) or ensure npx is on PATH",
            )
        ) from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        line_match = re.search(r"line\s+(\d+):", detail)
        line_no = int(line_match.group(1)) if line_match is not None else 1
        raise EmitError(
            make_diagnostic(
                "MALLOY_COMPILE_ERROR",
                f"malloy-cli compile failed: {detail}",
                source=str(model_path),
                line=line_no,
                column=1,
            )
        )
    stdout = proc.stdout.strip()
    if stdout.startswith("Compiled SQL:"):
        return stdout.split("Compiled SQL:", 1)[1].strip()
    return stdout
