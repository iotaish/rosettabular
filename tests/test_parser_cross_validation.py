"""Cross-validation of rosettabular's hand-written parsers against pbi-parsers.

Design policy 「格式は委譲、意味は自前、境界は diagnostic」: our parsers remain
the system of record for the safe subset, but their acceptance and semantic
reads are cross-checked against an independent grammar implementation.
`pbi-parsers` is a dev-only dependency; this module skips when it is absent.

Checks performed for every corpus expression:

1. Acceptance consistency — anything our parser accepts must also parse under
   pbi-parsers (our accepted subset must be syntactically valid M / DAX).
2. Function-read consistency (M) — every function our EtlIR implies must appear
   in pbi-parsers' AST for the same source (our semantic reads match an
   independent grammar).
3. Function-read consistency (DAX) — curated expected function names must appear
   in pbi-parsers' DAX AST.

Known upstream gap locked in below: pbi-parsers 0.9.5 cannot parse M `section`
documents (it fails at the header semicolon). Our emitter produces section
documents for multi-pipeline EtlIR, so the section fixture is additionally
validated per shared-query let body. If upstream adds section support, the
gap assertion fails loudly and this module should be re-evaluated.
"""

from __future__ import annotations

import base64
import enum
import json
import re
import zlib
from pathlib import Path
from typing import Any

import pytest

from rosettabular.ir import (
    AddColumnStep,
    BinaryExpr,
    CastColumnsStep,
    CastExpr,
    ColumnRefExpr,
    ConcatStep,
    DistinctStep,
    DropColumnsStep,
    EtlIR,
    FillNullStep,
    FilterRowsStep,
    FuncCallExpr,
    GroupByStep,
    IfExpr,
    IsNullExpr,
    JoinStep,
    LiteralExpr,
    LiteralTableStep,
    RenameColumnsStep,
    ReplaceTextStep,
    SelectColumnsStep,
    SortStep,
    SourceStep,
    UnaryExpr,
)
from rosettabular.parsers import parse_dax, parse_m

pbi_pq = pytest.importorskip("pbi_parsers.pq", reason="dev-only cross-validation dependency")
pbi_dax = pytest.importorskip("pbi_parsers.dax", reason="dev-only cross-validation dependency")

_FIXTURES = Path(__file__).parent / "fixtures"

_KNOWN_COLUMNS = frozenset(
    {"amount", "region", "quantity", "order_id", "product_id", "released", "tier", "category"}
)


# ---------------------------------------------------------------------------
# pbi-parsers AST walking helpers
# ---------------------------------------------------------------------------


def _token_text(tok: Any) -> str:
    ts = tok.text_slice
    return str(ts.full_text[ts.start : ts.end])


def _collect_function_names(node: Any, out: set[str], depth: int = 0) -> None:
    """Walk a pbi-parsers AST collecting called function names.

    Handles both node shapes: M ``FunctionExpression`` exposes ``.name`` (an
    IdentifierExpression with ``name_parts``), DAX exposes ``name_parts``
    directly. Token back/forward links and enum members are skipped.
    """
    if depth > 16 or isinstance(node, enum.Enum):
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            _collect_function_names(item, out, depth + 1)
        return
    if not hasattr(node, "__dict__"):
        return
    if type(node).__name__ == "FunctionExpression":
        parts = getattr(node, "name_parts", None)
        if parts is None:
            parts = getattr(getattr(node, "name", None), "name_parts", None)
        if parts:
            out.add(".".join(_token_text(t) for t in parts))
    for key, value in vars(node).items():
        if key in {"prior_token", "next_token"}:
            continue
        _collect_function_names(value, out, depth + 1)


def _pbi_m_functions(source: str) -> set[str]:
    out: set[str] = set()
    _collect_function_names(pbi_pq.to_ast(source), out)
    return out


def _pbi_dax_functions(source: str) -> set[str]:
    out: set[str] = set()
    _collect_function_names(pbi_dax.to_ast(source), out)
    return {name.upper() for name in out}


# ---------------------------------------------------------------------------
# Our IR -> implied M function names (the cross-validation contract)
# ---------------------------------------------------------------------------

_SCALAR_FUNC_HINTS = {
    "upper": "Text.Upper",
    "lower": "Text.Lower",
    "trim": "Text.Trim",
    "concat": "Text.Combine",
    "year": "Date.Year",
    "month": "Date.Month",
    "day": "Date.Day",
}

_CAST_FUNC_HINTS = {
    "int64": "Int64.From",
    "float64": "Number.From",
    "decimal": "Currency.From",
    "string": "Text.From",
    "bool": "Logical.From",
    "date": "Date.From",
    "datetime": "DateTime.From",
}

_AGG_FUNC_HINTS = {
    "sum": "List.Sum",
    "mean": "List.Average",
    "min": "List.Min",
    "max": "List.Max",
    "count": "List.NonNullCount",
    "n_unique": "List.Count",
}

_SOURCE_FUNC_HINTS = {
    "parquet": {"Parquet.Document", "File.Contents"},
    "csv": {"Csv.Document", "File.Contents"},
    "excel": {"Excel.Workbook", "File.Contents"},
}


_EXPR_TYPES = (
    ColumnRefExpr,
    LiteralExpr,
    BinaryExpr,
    UnaryExpr,
    IfExpr,
    CastExpr,
    IsNullExpr,
    FuncCallExpr,
)


def _expr_function_hints(expr: object) -> set[str]:
    hints: set[str] = set()
    if isinstance(expr, FuncCallExpr):
        hints.add(_SCALAR_FUNC_HINTS[expr.func])
        for arg in expr.args:
            hints |= _expr_function_hints(arg)
    elif isinstance(expr, CastExpr):
        hints.add(_CAST_FUNC_HINTS[expr.data_type])
        hints |= _expr_function_hints(expr.expr)
    elif isinstance(expr, _EXPR_TYPES):
        for value in vars(expr).values():
            if isinstance(value, _EXPR_TYPES):
                hints |= _expr_function_hints(value)
            elif isinstance(value, tuple):
                for item in value:
                    if isinstance(item, _EXPR_TYPES):
                        hints |= _expr_function_hints(item)
    return hints


def _ir_function_hints(etl_ir: EtlIR) -> set[str]:
    """Function names our parsed EtlIR implies for the source it came from."""
    hints: set[str] = set()
    for pipeline in etl_ir.pipelines:
        for step in pipeline.steps:
            if isinstance(step, SourceStep):
                hints |= _SOURCE_FUNC_HINTS[step.format]
            elif isinstance(step, SelectColumnsStep):
                hints.add("Table.SelectColumns")
            elif isinstance(step, FilterRowsStep):
                hints.add("Table.SelectRows")
                hints |= _expr_function_hints(step.predicate)
            elif isinstance(step, CastColumnsStep):
                hints.add("Table.TransformColumnTypes")
            elif isinstance(step, AddColumnStep):
                hints.add("Table.AddColumn")
                hints |= _expr_function_hints(step.expr)
            elif isinstance(step, JoinStep):
                hints.add("Table.NestedJoin")
                if step.right_columns:
                    hints.add("Table.ExpandTableColumn")
            elif isinstance(step, GroupByStep):
                hints.add("Table.Group")
                for agg in step.aggregations:
                    if agg.func == "count" and agg.column is None:
                        hints.add("Table.RowCount")
                    else:
                        hints.add(_AGG_FUNC_HINTS[agg.func])
                    if agg.func == "n_unique":
                        hints.add("List.Distinct")
            elif isinstance(step, SortStep):
                hints.add("Table.Sort")
            elif isinstance(step, RenameColumnsStep):
                hints.add("Table.RenameColumns")
            elif isinstance(step, DropColumnsStep):
                hints.add("Table.RemoveColumns")
            elif isinstance(step, DistinctStep):
                hints.add("Table.Distinct")
            elif isinstance(step, (FillNullStep, ReplaceTextStep)):
                hints.add("Table.ReplaceValue")
            elif isinstance(step, ConcatStep):
                hints.add("Table.Combine")
            elif isinstance(step, LiteralTableStep):
                hints.add("Table.FromRows")
    return hints


# ---------------------------------------------------------------------------
# M corpus
# ---------------------------------------------------------------------------


def _embedded_from_rows_source() -> str:
    """Power BI Desktop style embedded table (base64 + raw deflate + JSON)."""
    payload = json.dumps([["7", "January"], ["12", "June"]]).encode()
    compressor = zlib.compressobj(level=9, wbits=-15)
    compressed = compressor.compress(payload) + compressor.flush()
    b64 = base64.b64encode(compressed).decode()
    return (
        "let\n"
        f'    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("{b64}", BinaryEncoding.Base64), Compression.Deflate)), let _t = ((type text) meta [Serialized.Text = true]) in type table [ID = _t, Month = _t]),\n'
        '    Typed = Table.TransformColumnTypes(Source, {{"ID", Int64.Type}, {"Month", type text}})\n'
        "in\n"
        "    Typed"
    )


M_LET_CASES: list[tuple[str, str]] = [
    (
        "source_select",
        'let\n    Source = Parquet.Document(File.Contents("data/products.parquet")),\n'
        '    Selected = Table.SelectColumns(Source, {"product_id", "category"})\nin\n    Selected',
    ),
    (
        "filter_cast_addcolumn",
        'let\n    Source = Parquet.Document(File.Contents("data/sales.parquet")),\n'
        '    Typed = Table.TransformColumnTypes(Source, {{"quantity", Int64.Type}, {"amount", type number}}),\n'
        "    Filtered = Table.SelectRows(Typed, each ([quantity] > 0) and ([region] <> null)),\n"
        '    Added = Table.AddColumn(Filtered, "tier", each if [amount] >= 100 then "High" else "Low")\n'
        "in\n    Added",
    ),
    (
        "join_expand_group_sort",
        'let\n    Source = Parquet.Document(File.Contents("data/sales.parquet")),\n'
        '    Joined = Table.NestedJoin(Source, {"product_id"}, products, {"product_id"}, "prod", JoinKind.Inner),\n'
        '    Expanded = Table.ExpandTableColumn(Joined, "prod", {"category"}, {"category"}),\n'
        '    Grouped = Table.Group(Expanded, {"category"}, {{"total", each List.Sum([amount])}, {"rows", each Table.RowCount(_)}, {"distinct_products", each List.Count(List.Distinct([product_id]))}}),\n'
        '    Sorted = Table.Sort(Grouped, {{"category", Order.Ascending}})\n'
        "in\n    Sorted",
    ),
    (
        "rename_drop_distinct",
        'let\n    Source = Csv.Document(File.Contents("data/x.csv")),\n'
        '    Renamed = Table.RenameColumns(Source, {{"old", "new"}}),\n'
        '    Dropped = Table.RemoveColumns(Renamed, {"old"}),\n'
        '    Distinct = Table.Distinct(Dropped, {"new"})\n'
        "in\n    Distinct",
    ),
    (
        "fill_null",
        'let\n    Source = Parquet.Document(File.Contents("data/x.parquet")),\n'
        '    Filled = Table.ReplaceValue(Source, null, 0, Replacer.ReplaceValue, {"amount"})\n'
        "in\n    Filled",
    ),
    (
        "replace_text_with_escape",
        'let\n    Source = Table.FromRows({{"June#(lf)June"}}, {"Month"}),\n'
        '    Replaced = Table.ReplaceValue(Source, "June#(lf)June", "June", Replacer.ReplaceText, {"Month"})\n'
        "in\n    Replaced",
    ),
    (
        "from_rows_literal",
        'let\n    Source = Table.FromRows({{1, "a"}, {2, "b"}}, {"id", "name"}),\n'
        '    Typed = Table.TransformColumnTypes(Source, {{"id", Int64.Type}})\n'
        "in\n    Typed",
    ),
    ("from_rows_embedded", _embedded_from_rows_source()),
    (
        "navigation_promote",
        'let\n    Source = Excel.Workbook(File.Contents("C:\\\\data\\\\Backorders.xlsx"), null, true),\n'
        '    Sheet = Source{[Item="Sheet1",Kind="Sheet"]}[Data],\n'
        "    Promoted = Table.PromoteHeaders(Sheet, [PromoteAllScalars=true]),\n"
        '    Typed = Table.TransformColumnTypes(Promoted, {{"ID", Int64.Type}})\n'
        "in\n    Typed",
    ),
    (
        "each_true",
        'let\n    Source = Parquet.Document(File.Contents("data/x.parquet")),\n'
        "    Filtered = Table.SelectRows(Source, each true)\n"
        "in\n    Filtered",
    ),
    (
        "scalar_funcs",
        'let\n    Source = Parquet.Document(File.Contents("data/x.parquet")),\n'
        '    Added = Table.AddColumn(Source, "y", each Date.Year([released]) + Text.Upper([region]))\n'
        "in\n    Added",
    ),
    (
        "transform_types_culture",
        'let\n    Source = Parquet.Document(File.Contents("data/x.parquet")),\n'
        '    Typed = Table.TransformColumnTypes(Source, {{"amount", type number}}, "en-US")\n'
        "in\n    Typed",
    ),
    (
        "not_precedence_and_sci_float",
        'let\n    Source = Parquet.Document(File.Contents("data/x.parquet")),\n'
        "    Filtered = Table.SelectRows(Source, each (not [flag] = null) and ([amount] > 1e-05)),\n"
        '    Filled = Table.ReplaceValue(Filtered, null, -1, Replacer.ReplaceValue, {"amount"})\n'
        "in\n    Filled",
    ),
]


@pytest.mark.parametrize("name,source", M_LET_CASES, ids=[name for name, _ in M_LET_CASES])
def test_m_let_case_cross_validation(name: str, source: str) -> None:
    """Our parse must agree with pbi-parsers on acceptance and function reads."""
    etl_ir = parse_m(source, source_name=f"{name}.m")
    pbi_functions = _pbi_m_functions(source)
    hints = _ir_function_hints(etl_ir)
    missing = hints - pbi_functions
    assert not missing, (
        f"{name}: our IR implies {sorted(missing)} but pbi-parsers AST has {sorted(pbi_functions)}"
    )


def _shared_let_bodies(section_source: str) -> list[str]:
    """Extract `let ... in ...` bodies from an M section document.

    Our emitter and the fixture separate shared queries with semicolons and let
    bodies contain none, so a non-greedy match up to the first `;` is safe here.
    """
    return re.findall(r"shared\s+[^\s=]+\s*=\s*(let\b.*?);", section_source, re.DOTALL)


def test_m_section_document_known_upstream_gap() -> None:
    """pbi-parsers 0.9.5 cannot parse M section documents (known upstream gap).

    Our emitter produces section documents for multi-pipeline EtlIR, so the
    fixture is validated per shared-query let body below. If upstream adds
    section support this assertion fails loudly and this test must be updated.
    """
    source = (_FIXTURES / "etl_pipeline.m").read_text(encoding="utf-8")
    etl_ir = parse_m(source, source_name="etl_pipeline.m")
    assert len(etl_ir.pipelines) == 2

    with pytest.raises(ValueError):
        pbi_pq.to_ast(source)

    bodies = _shared_let_bodies(source)
    assert len(bodies) == 2
    for body in bodies:
        body_ir = parse_m(body, source_name="section-body.m")
        pbi_functions = _pbi_m_functions(body)
        missing = _ir_function_hints(body_ir) - pbi_functions
        assert not missing, f"section body: missing {sorted(missing)} in {sorted(pbi_functions)}"


def test_m_section_concat_case() -> None:
    """Table.Combine across shared queries (section mode) — our-side validation.

    A single-let concat of two literal tables is outside the safe subset (the IR
    allows only one LiteralTableStep, in first position), so concat is exercised
    in section mode with file sources. pbi-parsers cannot parse section documents
    (known upstream gap), so this case has no independent cross-check.
    """
    source = (
        "section Section1;\n\n"
        'shared a = let\n    Source = Parquet.Document(File.Contents("data/a.parquet"))\nin\n    Source;\n\n'
        'shared b = let\n    Source = Parquet.Document(File.Contents("data/b.parquet"))\nin\n    Source;\n\n'
        "shared combined = let\n    Combined = Table.Combine({a, b})\nin\n    Combined;\n"
    )
    etl_ir = parse_m(source, source_name="concat.m")
    combined = [p for p in etl_ir.pipelines if p.name == "combined"]
    assert len(combined) == 1
    assert len(combined[0].steps) == 1
    concat = combined[0].steps[0]
    assert isinstance(concat, ConcatStep)
    assert concat.pipelines == ("a", "b")


# ---------------------------------------------------------------------------
# DAX corpus
# ---------------------------------------------------------------------------

DAX_CASES: list[tuple[str, str, set[str]]] = [
    ("sum", "SUM(sales[amount])", {"SUM"}),
    ("average", "AVERAGE(sales[amount])", {"AVERAGE"}),
    ("countrows", "COUNTROWS(sales)", {"COUNTROWS"}),
    ("distinctcount", "DISTINCTCOUNT(sales[product_id])", {"DISTINCTCOUNT"}),
    ("divide", "DIVIDE(SUM(sales[amount]), COUNTROWS(sales))", {"DIVIDE", "SUM", "COUNTROWS"}),
    ("if", 'IF(sales[amount] >= 100, "High", "Low")', {"IF"}),
    ("switch", 'SWITCH(TRUE(), sales[amount] >= 100, "High", "Low")', {"SWITCH"}),
    ("isblank", "ISBLANK(sales[region])", {"ISBLANK"}),
    ("not_isblank", "NOT(ISBLANK(sales[region]))", {"ISBLANK"}),
    (
        "calculate_keepfilters",
        'CALCULATE(SUM(sales[amount]), KEEPFILTERS(sales[region] = "East"))',
        {"CALCULATE", "KEEPFILTERS", "SUM"},
    ),
    ("upper", "UPPER(sales[region])", {"UPPER"}),
    ("year", "YEAR(sales[released])", {"YEAR"}),
    ("arithmetic", "sales[amount] * 2 + 1", set()),
    ("min_max", "MIN(sales[amount]) + MAX(sales[amount])", {"MIN", "MAX"}),
]


@pytest.mark.parametrize(
    "name,source,expected",
    DAX_CASES,
    ids=[name for name, _, _ in DAX_CASES],
)
def test_dax_case_cross_validation(name: str, source: str, expected: set[str]) -> None:
    """Our parse must agree with pbi-parsers on acceptance and function reads."""
    parse_dax(
        source,
        table_name="sales",
        known_columns=_KNOWN_COLUMNS,
        known_measures=frozenset(),
        source_name=f"{name}.dax",
    )
    pbi_functions = _pbi_dax_functions(source)
    missing = expected - pbi_functions
    assert not missing, (
        f"{name}: expected {sorted(missing)} but pbi-parsers AST has {sorted(pbi_functions)}"
    )


@pytest.mark.parametrize(
    "name,source",
    [
        (
            "hash_table_empty_typed",
            "let\n    Source = #table(type table [id = Int64.Type, x = Number.Type], {})\nin\n    Source",
        ),
        (
            "hash_table_literal_list",
            'let\n    Source = #table({"id", "x"}, {{1, 2.5}, {2, null}})\nin\n    Source',
        ),
    ],
)
def test_m_hash_table_cross_validation(name: str, source: str) -> None:
    """Our #table(...) parse must agree with pbi-parsers on acceptance and function name."""
    etl_ir = parse_m(source, source_name=f"{name}.m")
    assert isinstance(etl_ir.pipelines[0].steps[0], LiteralTableStep)
    assert "#table" in _pbi_m_functions(source)
