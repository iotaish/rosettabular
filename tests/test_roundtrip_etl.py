"""Phase 2 roundtrip tests for ETL track: M <=> EtlIR <=> Polars."""

from __future__ import annotations

import ast
import base64
import datetime as dt
import json
import math
import zlib
from pathlib import Path
from typing import cast

import polars as pl
import pytest
from pydantic import ValidationError

from rosettabular.emitters.m_emitter import emit_m
from rosettabular.emitters.polars_emitter import emit_polars
from rosettabular.ir.diagnostics import EmitError, ParseError, UnsupportedSemanticsError
from rosettabular.ir.etl_ir import (
    AddColumnStep,
    BinaryExpr,
    CastColumnsStep,
    ColumnCast,
    ColumnRefExpr,
    ColumnRename,
    ConcatStep,
    DistinctStep,
    DropColumnsStep,
    EtlIR,
    EtlPipeline,
    FillNullStep,
    FilterRowsStep,
    FuncCallExpr,
    IsNullExpr,
    JoinStep,
    LiteralExpr,
    LiteralTableStep,
    RenameColumnsStep,
    ReplaceTextStep,
    SelectColumnsStep,
    SourceStep,
    UnaryExpr,
)
from rosettabular.parsers.m_parser import parse_m
from rosettabular.parsers.polars_parser import parse_polars


def test_roundtrip_m_to_polars_to_m_all_ops() -> None:
    m_source = """
section Section1;

shared products = let
    Source = Parquet.Document(File.Contents("data/products.parquet")),
    Selected = Table.SelectColumns(Source, {"product_id", "category"})
in
    Selected;

shared sales_summary = let
    Source = Parquet.Document(File.Contents("data/sales.parquet")),
    Typed = Table.TransformColumnTypes(Source, {{"quantity", Int64.Type}, {"amount", type number}}),
    Filtered = Table.SelectRows(Typed, each ([amount] > 0) and ([region] <> null) and (not ([region] = "Test"))),
    Added = Table.AddColumn(Filtered, "tier", each if [amount] >= 100 then "high" else "low"),
    Joined = Table.NestedJoin(Added, {"product_id"}, products, {"product_id"}, "prod", JoinKind.LeftOuter),
    Expanded = Table.ExpandTableColumn(Joined, "prod", {"category"}, {"category"}),
    Grouped = Table.Group(Expanded, {"category", "tier"}, {
        {"total_amount", each List.Sum([amount])},
        {"avg_amount", each List.Average([amount])},
        {"min_amount", each List.Min([amount])},
        {"max_amount", each List.Max([amount])},
        {"row_count", each Table.RowCount(_)},
        {"non_null_qty", each List.NonNullCount([quantity])},
        {"distinct_orders", each List.Count(List.Distinct([order_id]))}
    }),
    Sorted = Table.Sort(Grouped, {{"total_amount", Order.Descending}, {"category", Order.Ascending}})
in
    Sorted;
"""
    ir1 = parse_m(m_source, source_name="test.m")
    polars_code = emit_polars(ir1)
    ast.parse(polars_code)

    ir2 = parse_polars(polars_code, source_name="test.py")
    assert ir2 == ir1

    m_roundtrip = emit_m(ir2)
    ir3 = parse_m(m_roundtrip, source_name="roundtrip.m")
    assert ir3 == ir1


def test_roundtrip_polars_to_m_to_polars_and_csv_excel_sources() -> None:
    polars_source = """
import polars as pl

csv_pipe = (
    pl.scan_csv("data/raw.csv")
    .select(["id", "val", "flag"])
    .filter((pl.col("val") > -5) & (pl.col("flag") == True))
    .with_columns((pl.col("val").cast(pl.Float64) * 2.0).alias("doubled"))
    .sort(["doubled"], descending=[True])
)

excel_pipe = (
    pl.read_excel("data/book.xlsx", sheet_name="Sales").lazy()
    .select(["id", "amount"])
)
"""
    ir1 = parse_polars(polars_source, source_name="pipes.py")
    assert isinstance(ir1.pipelines[0].steps[0], SourceStep)
    assert ir1.pipelines[0].steps[0].format == "csv"
    assert isinstance(ir1.pipelines[1].steps[0], SourceStep)
    assert ir1.pipelines[1].steps[0].format == "excel"
    assert ir1.pipelines[1].steps[0].sheet == "Sales"

    m_code = emit_m(ir1)
    ir2 = parse_m(m_code, source_name="pipes.m")
    assert ir2 == ir1

    polars_code2 = emit_polars(ir2)
    ast.parse(polars_code2)
    ir3 = parse_polars(polars_code2, source_name="pipes2.py")
    assert ir3 == ir1


def test_emitted_polars_executes_against_parquet(tmp_path: Path) -> None:
    products_path = tmp_path / "products.parquet"
    sales_path = tmp_path / "sales.parquet"

    pl.DataFrame(
        {
            "product_id": [1, 2],
            "category": ["Books", "Games"],
            "unused": ["x", "y"],
        }
    ).write_parquet(products_path)
    pl.DataFrame(
        {
            "order_id": [10, 11, 12],
            "product_id": [1, 1, 2],
            "region": ["East", "West", None],
            "amount": [120.0, 80.0, 50.0],
        }
    ).write_parquet(sales_path)

    m_source = f"""
section Section1;

shared products = let
    Source = Parquet.Document(File.Contents("{products_path}")),
    Selected = Table.SelectColumns(Source, {{"product_id", "category"}})
in
    Selected;

shared summary = let
    Source = Parquet.Document(File.Contents("{sales_path}")),
    Filtered = Table.SelectRows(Source, each [region] <> null),
    Joined = Table.NestedJoin(Filtered, {{"product_id"}}, products, {{"product_id"}}, "prod", JoinKind.Inner),
    Expanded = Table.ExpandTableColumn(Joined, "prod", {{"category"}}, {{"category"}}),
    Grouped = Table.Group(Expanded, {{"category"}}, {{{{"total", each List.Sum([amount])}}}}),
    Sorted = Table.Sort(Grouped, {{{{"category", Order.Ascending}}}})
in
    Sorted;
"""
    ir = parse_m(m_source)
    join_step = next(s for s in ir.pipelines[1].steps if isinstance(s, JoinStep))
    assert join_step.right_columns == ("category",)

    polars_code = emit_polars(ir)
    ast.parse(polars_code)

    namespace: dict[str, object] = {}
    exec(compile(polars_code, "<emitted>", "exec"), namespace)
    lazy_summary = namespace["summary"]
    assert isinstance(lazy_summary, pl.LazyFrame)
    df = lazy_summary.collect()
    assert df.to_dict(as_series=False) == {"category": ["Books"], "total": [200.0]}


def test_etl_unsupported_constructs_report_span() -> None:
    bad_m = """
let
    Source = Parquet.Document(File.Contents("a.parquet")),
    Bad = Table.Pivot(Source, {}, "a", "b")
in
    Bad
"""
    with pytest.raises(UnsupportedSemanticsError) as m_exc:
        parse_m(bad_m, source_name="bad.m")
    assert m_exc.value.diagnostic.span is not None
    assert m_exc.value.diagnostic.span.line == 4
    assert m_exc.value.diagnostic.span.column == 11

    bad_polars = """import polars as pl
df = pl.scan_parquet("a.parquet").map_batches(lambda x: x)
"""
    with pytest.raises(UnsupportedSemanticsError) as pl_exc:
        parse_polars(bad_polars, source_name="bad.py")
    assert pl_exc.value.diagnostic.span is not None
    assert pl_exc.value.diagnostic.span.line == 2

    with pytest.raises(ParseError) as syn_exc:
        parse_polars("df = pl.scan_parquet(", source_name="syn.py")
    assert syn_exc.value.diagnostic.span is not None
    assert syn_exc.value.diagnostic.span.line == 1


def test_roundtrip_etl_expanded_ops_funcs_and_idempotency(tmp_path: Path) -> None:
    import datetime as dt

    a_pq = tmp_path / "a.parquet"
    b_pq = tmp_path / "b.parquet"
    pl.DataFrame(
        {
            "id": [1, 1, 2],
            "name": [" alice ", " alice ", "bob"],
            "score": [10, 10, None],
            "dt_col": [dt.date(2026, 1, 15), dt.date(2026, 1, 15), dt.date(2026, 2, 20)],
            "extra": ["x", "x", "y"],
        }
    ).write_parquet(a_pq)
    pl.DataFrame(
        {
            "id": [3],
            "name": ["Carol"],
            "score": [30],
            "dt_col": [dt.date(2026, 3, 5)],
            "extra": ["z"],
        }
    ).write_parquet(b_pq)

    m_source = f"""
section Section1;

shared part_a = let
    Source = Parquet.Document(File.Contents("{a_pq}"))
in
    Source;

shared part_b = let
    Source = Parquet.Document(File.Contents("{b_pq}"))
in
    Source;

shared merged = let
    Combined = Table.Combine({{part_a, part_b}}),
    Dropped = Table.RemoveColumns(Combined, {{"extra"}}),
    Deduped = Table.Distinct(Dropped, {{"id", "name"}}),
    Filled = Table.ReplaceValue(Deduped, null, 0, Replacer.ReplaceValue, {{"score"}}),
    Renamed = Table.RenameColumns(Filled, {{{{"name", "raw_name"}}}}),
    Uppered = Table.AddColumn(Renamed, "upper_name", each Text.Upper(Text.Trim([raw_name]))),
    Lowered = Table.AddColumn(Uppered, "lower_name", each Text.Lower([upper_name])),
    JoinedTxt = Table.AddColumn(Lowered, "label", each Text.Combine({{[lower_name], "_ok"}})),
    YearCol = Table.AddColumn(JoinedTxt, "yr", each Date.Year([dt_col])),
    MonthCol = Table.AddColumn(YearCol, "mo", each Date.Month([dt_col])),
    DayCol = Table.AddColumn(MonthCol, "dy", each Date.Day([dt_col])),
    Sorted = Table.Sort(DayCol, {{{{"id", Order.Ascending}}}})
in
    Sorted;
"""
    ir1 = parse_m(m_source, source_name="expanded.m")
    polars_code = emit_polars(ir1)
    ast.parse(polars_code)

    ir2 = parse_polars(polars_code, source_name="expanded.py")
    assert ir2 == ir1

    # Text idempotency on both emitters: emit(parse(emit(ir))) == emit(ir)
    polars_code2 = emit_polars(ir2)
    assert polars_code2 == polars_code

    m_code1 = emit_m(ir2)
    ir3 = parse_m(m_code1, source_name="expanded2.m")
    assert ir3 == ir1
    assert emit_m(ir3) == m_code1

    # Verify emitted Polars code actually executes and computes expected values.
    ns: dict[str, object] = {}
    exec(compile(polars_code, "<expanded>", "exec"), ns)
    lazy_merged = ns["merged"]
    assert isinstance(lazy_merged, pl.LazyFrame)
    df = lazy_merged.collect()
    assert df.columns == [
        "id",
        "raw_name",
        "score",
        "dt_col",
        "upper_name",
        "lower_name",
        "label",
        "yr",
        "mo",
        "dy",
    ]
    assert df["id"].to_list() == [1, 2, 3]
    assert df["score"].to_list() == [10, 0, 30]
    assert df["upper_name"].to_list() == ["ALICE", "BOB", "CAROL"]
    assert df["label"].to_list() == ["alice_ok", "bob_ok", "carol_ok"]
    assert df["yr"].to_list() == [2026, 2026, 2026]
    assert df["mo"].to_list() == [1, 2, 3]
    assert df["dy"].to_list() == [15, 20, 5]


def test_m_string_escape_sequences_roundtrip() -> None:
    m_source = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("data/a.parquet")),\n'
        '    Added = Table.AddColumn(Source, "note", each "line1#(lf)line2#(cr)#(tab)#(#)(lf)end"),\n'
        '    Filled = Table.ReplaceValue(Added, null, "x#(lf)y", Replacer.ReplaceValue, {"note"})\n'
        "in\n"
        "    Filled\n"
    )
    ir1 = parse_m(m_source, source_name="esc.m")
    added = ir1.pipelines[0].steps[1]
    assert isinstance(added, AddColumnStep)
    assert isinstance(added.expr, LiteralExpr)
    assert added.expr.value == "line1\nline2\r\t#(lf)end"

    m_code1 = emit_m(ir1)
    assert "#(lf)" in m_code1
    assert "#(cr)" in m_code1
    assert "#(tab)" in m_code1
    assert "#(#)(lf)" in m_code1  # literal "#(lf)" text is re-escaped
    ir2 = parse_m(m_code1, source_name="esc2.m")
    assert ir2 == ir1
    assert emit_m(ir2) == m_code1  # text idempotency

    # Polars roundtrip preserves the decoded control characters.
    polars_code = emit_polars(ir1)
    ast.parse(polars_code)
    ir3 = parse_polars(polars_code, source_name="esc.py")
    assert ir3 == ir1

    # Unknown escape sequences are rejected with a precise diagnostic.
    bad_m = 'let\n    Source = Parquet.Document(File.Contents("a#(xx)b.parquet"))\nin\n    Source\n'
    with pytest.raises(ParseError) as exc:
        parse_m(bad_m, source_name="bad.m")
    assert exc.value.diagnostic.code == "M_UNKNOWN_ESCAPE"


def test_m_source_navigation_and_promote_headers_reference_roundtrip() -> None:
    m_source = (
        "let\n"
        '    Source = Excel.Workbook(File.Contents("C:\\data\\Backorders2.xlsx"), null, true),\n'
        '    #"bank-full2_Sheet" = Source{[Item="Backorders",Kind="Sheet"]}[Data],\n'
        '    #"Promoted Headers" = Table.PromoteHeaders(#"bank-full2_Sheet", [PromoteAllScalars=true]),\n'
        '    #"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers",{{"Col", type number}, {"Name", type text}}),\n'
        '    #"Removed Columns" = Table.RemoveColumns(#"Changed Type",{"Col"}),\n'
        '    #"Filtered Rows" = Table.SelectRows(#"Removed Columns", each true)\n'
        "in\n"
        '    #"Filtered Rows"\n'
    )
    ir1 = parse_m(m_source, source_name="nav.m")
    steps = ir1.pipelines[0].steps
    assert len(steps) == 4
    source = steps[0]
    assert isinstance(source, SourceStep)
    assert source.format == "excel"
    assert source.sheet == "Backorders"
    assert isinstance(steps[1], CastColumnsStep)
    assert isinstance(steps[2], DropColumnsStep)
    filter_step = steps[3]
    assert isinstance(filter_step, FilterRowsStep)
    assert isinstance(filter_step.predicate, LiteralExpr)
    assert filter_step.predicate.value is True

    # M text roundtrip + idempotency.
    m_code1 = emit_m(ir1)
    ir2 = parse_m(m_code1, source_name="nav2.m")
    assert ir2 == ir1
    assert emit_m(ir2) == m_code1

    # Polars roundtrip.
    polars_code = emit_polars(ir1)
    ast.parse(polars_code)
    ir3 = parse_polars(polars_code, source_name="nav.py")
    assert ir3 == ir1


def test_m_source_navigation_unsupported_forms() -> None:
    # Navigation on a non-source binding.
    bad1 = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    Nav = Source{[Item="X",Kind="Sheet"]}[Data]\n'
        "in\n"
        "    Nav\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(bad1, source_name="bad1.m")
    assert exc.value.diagnostic.code == "M_UNSUPPORTED_NAVIGATION"

    # Index-form navigation.
    bad2 = (
        "let\n"
        '    Source = Excel.Workbook(File.Contents("a.xlsx"), null, true),\n'
        "    Nav = Source{0}[Data]\n"
        "in\n"
        "    Nav\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(bad2, source_name="bad2.m")
    assert exc.value.diagnostic.code == "M_UNSUPPORTED_NAVIGATION"

    # PromoteHeaders on a non-source reference.
    bad3 = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    Sel = Table.SelectColumns(Source, {"a"}),\n'
        "    Promoted = Table.PromoteHeaders(Sel, [PromoteAllScalars=true])\n"
        "in\n"
        "    Promoted\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(bad3, source_name="bad3.m")
    assert exc.value.diagnostic.code == "M_UNSUPPORTED_PROMOTE_HEADERS"


def test_m_cloud_source_dedicated_diagnostic() -> None:
    # Cloud source nested inside Excel.Workbook (real-world Risk table pattern).
    cloud_m = (
        "let\n"
        '    Source = Excel.Workbook(AzureStorage.BlobContents("https://example.blob.core.windows.net/demo.xlsx"), null, true),\n'
        '    Sheet1_Sheet = Source{[Item="Sheet1",Kind="Sheet"]}[Data]\n'
        "in\n"
        "    Sheet1_Sheet\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(cloud_m, source_name="cloud.m")
    assert exc.value.diagnostic.code == "M_UNSUPPORTED_CLOUD_SOURCE"
    assert "download the data manually" in exc.value.diagnostic.message
    assert exc.value.diagnostic.span is not None
    assert exc.value.diagnostic.span.line == 2

    # Cloud source as a direct binding RHS.
    direct_m = 'let\n    Source = Web.Contents("https://example.com/data")\nin\n    Source\n'
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(direct_m, source_name="cloud2.m")
    assert exc.value.diagnostic.code == "M_UNSUPPORTED_CLOUD_SOURCE"

    # Unknown (non-cloud) source functions keep the generic syntax error.
    unknown_m = 'let\n    Source = Excel.Workbook(Foo.Contents("x"), null, true)\nin\n    Source\n'
    with pytest.raises(ParseError) as exc_parse:
        parse_m(unknown_m, source_name="unknown.m")
    assert exc_parse.value.diagnostic.code == "M_SYNTAX_ERROR"


def _make_embedded_blob(payload: object) -> str:
    """Build a Power BI embedded-table blob: raw-deflate(json) then base64."""
    raw = json.dumps(payload).encode("utf-8")
    compressor = zlib.compressobj(wbits=-15)
    compressed = compressor.compress(raw) + compressor.flush()
    return base64.b64encode(compressed).decode("ascii")


def test_m_table_from_rows_literal_form_roundtrip() -> None:
    m_source = (
        "let\n"
        '    Source = Table.FromRows({{1, "a", true}, {2, "b", false}, {-5, "c#(lf)d", null}}, '
        '{"id", "name", "flag"}, type table [id = Int64.Type, name = type text, flag = type logical]),\n'
        '    #"Changed Type" = Table.TransformColumnTypes(Source,{{"id", Int64.Type}})\n'
        "in\n"
        '    #"Changed Type"\n'
    )
    ir1 = parse_m(m_source, source_name="lit.m")
    steps = ir1.pipelines[0].steps
    assert len(steps) == 2
    literal = steps[0]
    assert isinstance(literal, LiteralTableStep)
    assert literal.columns == ("id", "name", "flag")
    assert literal.rows == ((1, "a", True), (2, "b", False), (-5, "c\nd", None))

    # M text roundtrip + idempotency (canonical literal form).
    m_code1 = emit_m(ir1)
    assert 'Table.FromRows({{1, "a", true}, {2, "b", false}, {-5, "c#(lf)d", null}}' in m_code1
    ir2 = parse_m(m_code1, source_name="lit2.m")
    assert ir2 == ir1
    assert emit_m(ir2) == m_code1

    # Polars roundtrip + execution.
    polars_code = emit_polars(ir1)
    ast.parse(polars_code)
    assert "pl.LazyFrame(" in polars_code
    ir3 = parse_polars(polars_code, source_name="lit.py")
    assert ir3 == ir1
    ns: dict[str, object] = {}
    exec(compile(polars_code, "<lit>", "exec"), ns)
    df = cast(pl.LazyFrame, ns["main"]).collect()
    assert df.to_dict(as_series=False) == {
        "id": [1, 2, -5],
        "name": ["a", "b", "c\nd"],
        "flag": [True, False, None],
    }


def test_m_table_from_rows_embedded_form_roundtrip() -> None:
    blob = _make_embedded_blob([["7", "January"], ["8", "February"], ["9", "June\nJune"]])
    m_source = (
        "let\n"
        f'    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("{blob}", BinaryEncoding.Base64), Compression.Deflate)), let _t = ((type text) meta [Serialized.Text = true]) in type table [ID = _t, Month = _t]),\n'
        '    #"Changed Type" = Table.TransformColumnTypes(Source,{{"ID", Int64.Type}, {"Month", type text}})\n'
        "in\n"
        '    #"Changed Type"\n'
    )
    ir1 = parse_m(m_source, source_name="emb.m")
    steps = ir1.pipelines[0].steps
    assert len(steps) == 2
    literal = steps[0]
    assert isinstance(literal, LiteralTableStep)
    assert literal.columns == ("ID", "Month")
    assert literal.rows == (("7", "January"), ("8", "February"), ("9", "June\nJune"))

    # M text roundtrip + idempotency (emitted as canonical literal form).
    m_code1 = emit_m(ir1)
    assert "Binary.FromText" not in m_code1
    assert "Table.FromRows(" in m_code1
    ir2 = parse_m(m_code1, source_name="emb2.m")
    assert ir2 == ir1
    assert emit_m(ir2) == m_code1

    # Polars roundtrip.
    polars_code = emit_polars(ir1)
    ast.parse(polars_code)
    ir3 = parse_polars(polars_code, source_name="emb.py")
    assert ir3 == ir1
    assert emit_polars(ir3) == polars_code


def test_m_table_from_rows_embedded_record_form() -> None:
    # JSON records (objects) are read in declared column order.
    blob = _make_embedded_blob([{"b": 2, "a": 1}, {"b": 4, "a": 3}])
    m_source = (
        "let\n"
        f'    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("{blob}", BinaryEncoding.Base64), Compression.Deflate)), type table [a = _t, b = _t])\n'
        "in\n"
        "    Source\n"
    )
    ir1 = parse_m(m_source, source_name="rec.m")
    literal = ir1.pipelines[0].steps[0]
    assert isinstance(literal, LiteralTableStep)
    assert literal.columns == ("a", "b")
    assert literal.rows == ((1, 2), (3, 4))


def test_m_table_from_rows_unsupported_forms() -> None:
    # FromRows must be the first step of the pipeline.
    not_first = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    T = Table.FromRows({{1}}, {"id"})\n'
        "in\n"
        "    T\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(not_first, source_name="nf.m")
    assert exc.value.diagnostic.code == "M_UNSUPPORTED_FROM_ROWS"

    # Row wider than the declared columns.
    wide = 'let\n    Source = Table.FromRows({{1, 2}}, {"id"})\nin\n    Source\n'
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(wide, source_name="wide.m")
    assert exc.value.diagnostic.code == "M_UNSUPPORTED_FROM_ROWS"

    # Invalid base64 payload.
    bad_b64 = (
        "let\n"
        '    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("!!!", BinaryEncoding.Base64), Compression.Deflate)), type table [a = _t])\n'
        "in\n"
        "    Source\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(bad_b64, source_name="b64.m")
    assert exc.value.diagnostic.code == "M_INVALID_EMBEDDED_TABLE"

    # Valid base64/deflate but non-scalar JSON values.
    bad_json = _make_embedded_blob([[["nested"]]])
    nested = (
        "let\n"
        f'    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("{bad_json}", BinaryEncoding.Base64), Compression.Deflate)), type table [a = _t])\n'
        "in\n"
        "    Source\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(nested, source_name="nested.m")
    assert exc.value.diagnostic.code == "M_INVALID_EMBEDDED_TABLE"


def test_m_replace_text_roundtrip() -> None:
    m_source = (
        "let\n"
        '    Source = Table.FromRows({{"7", "January"}, {"12", "June#(lf)June"}}, {"ID", "Month"}),\n'
        '    #"Changed Type" = Table.TransformColumnTypes(Source,{{"ID", Int64.Type}, {"Month", type text}}),\n'
        '    #"Replaced Value" = Table.ReplaceValue(#"Changed Type","June#(lf)June","June",Replacer.ReplaceText,{"Month"})\n'
        "in\n"
        '    #"Replaced Value"\n'
    )
    ir1 = parse_m(m_source, source_name="rt.m")
    steps = ir1.pipelines[0].steps
    assert len(steps) == 3
    replace = steps[2]
    assert isinstance(replace, ReplaceTextStep)
    assert replace.columns == ("Month",)
    assert replace.old == "June\nJune"
    assert replace.new == "June"

    # M text roundtrip + idempotency.
    m_code1 = emit_m(ir1)
    assert "Replacer.ReplaceText" in m_code1
    assert '"June#(lf)June"' in m_code1
    ir2 = parse_m(m_code1, source_name="rt2.m")
    assert ir2 == ir1
    assert emit_m(ir2) == m_code1

    # Polars roundtrip + execution.
    polars_code = emit_polars(ir1)
    ast.parse(polars_code)
    assert ".str.replace_all(" in polars_code
    assert "literal=True" in polars_code
    ir3 = parse_polars(polars_code, source_name="rt.py")
    assert ir3 == ir1
    assert emit_polars(ir3) == polars_code
    ns: dict[str, object] = {}
    exec(compile(polars_code, "<rt>", "exec"), ns)
    df = cast(pl.LazyFrame, ns["main"]).collect()
    assert df["Month"].to_list() == ["January", "June"]
    assert df["ID"].to_list() == [7, 12]


def test_m_replace_text_multi_column_and_errors() -> None:
    multi = (
        "let\n"
        '    Source = Table.FromRows({{"a#b", "c#d"}}, {"x", "y"}),\n'
        '    R = Table.ReplaceValue(Source, "#", "", Replacer.ReplaceText, {"x", "y"})\n'
        "in\n"
        "    R\n"
    )
    ir1 = parse_m(multi, source_name="multi.m")
    replace = ir1.pipelines[0].steps[1]
    assert isinstance(replace, ReplaceTextStep)
    assert replace.columns == ("x", "y")
    polars_code = emit_polars(ir1)
    ir2 = parse_polars(polars_code, source_name="multi.py")
    assert ir2 == ir1

    # ReplaceText with a non-string old value is rejected.
    bad_old = (
        "let\n"
        '    Source = Table.FromRows({{1}}, {"id"}),\n'
        '    R = Table.ReplaceValue(Source, 1, 2, Replacer.ReplaceText, {"id"})\n'
        "in\n"
        "    R\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(bad_old, source_name="badold.m")
    assert exc.value.diagnostic.code == "M_UNSUPPORTED_REPLACE_VALUE"

    # Unknown replacer keeps the dedicated diagnostic.
    bad_replacer = (
        "let\n"
        '    Source = Table.FromRows({{1}}, {"id"}),\n'
        '    R = Table.ReplaceValue(Source, null, 0, Replacer.ReplaceAnything, {"id"})\n'
        "in\n"
        "    R\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc:
        parse_m(bad_replacer, source_name="badrep.m")
    assert exc.value.diagnostic.code == "M_UNSUPPORTED_REPLACER"


def test_polars_emit_sanitized_pipeline_names_roundtrip() -> None:
    """Pipeline names that are invalid Python identifiers must roundtrip via the registry."""
    ir = EtlIR(
        pipelines=(
            EtlPipeline(
                name="Supply Analytics",
                steps=(SourceStep(op="source", format="parquet", path="data/a.parquet"),),
            ),
            EtlPipeline(
                name="Supply_Analytics",
                steps=(SourceStep(op="source", format="parquet", path="data/b.parquet"),),
            ),
            EtlPipeline(
                name="2024 Sales",
                steps=(SourceStep(op="source", format="csv", path="data/c.csv"),),
            ),
            EtlPipeline(
                name="class",
                steps=(SourceStep(op="source", format="csv", path="data/d.csv"),),
            ),
            EtlPipeline(
                name="combined",
                steps=(
                    ConcatStep(op="concat", pipelines=("Supply Analytics", "2024 Sales")),
                    JoinStep(
                        op="join",
                        right_pipeline="class",
                        left_on=("id",),
                        right_on=("id",),
                        how="left",
                        right_columns=("value",),
                    ),
                ),
            ),
        )
    )
    code = emit_polars(ir)
    # Emitted code must be valid, executable Python.
    tree = ast.parse(code)
    assert "_rosettabular_pipeline_names" in code
    assert "Supply Analytics = (" not in code

    # Structural roundtrip through the parser restores the original names.
    ir2 = parse_polars(code, source_name="sanitized.py")
    assert ir2 == ir
    assert [p.name for p in ir2.pipelines] == [
        "Supply Analytics",
        "Supply_Analytics",
        "2024 Sales",
        "class",
        "combined",
    ]
    join_step = ir2.pipelines[-1].steps[1]
    assert isinstance(join_step, JoinStep)
    assert join_step.right_pipeline == "class"
    concat_step = ir2.pipelines[-1].steps[0]
    assert isinstance(concat_step, ConcatStep)
    assert concat_step.pipelines == ("Supply Analytics", "2024 Sales")

    # Text idempotency: emit(parse(emit(ir))) == emit(ir).
    assert emit_polars(ir2) == code

    # The sanitized identifiers are distinct even for colliding names.
    idents = {
        stmt.targets[0].id
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id != "_rosettabular_pipeline_names"
    }
    assert len(idents) == 5

    # Executing the emitted script yields one LazyFrame per pipeline.
    ns: dict[str, object] = {}
    exec(compile(code, "<sanitized>", "exec"), ns)
    frames = {k: v for k, v in ns.items() if isinstance(v, pl.LazyFrame)}
    assert len(frames) == 5


def test_polars_emit_clean_names_keep_legacy_output() -> None:
    """Valid-identifier names must produce byte-identical output without a registry."""
    ir = EtlIR(
        pipelines=(
            EtlPipeline(
                name="main",
                steps=(SourceStep(op="source", format="parquet", path="data/a.parquet"),),
            ),
        )
    )
    code = emit_polars(ir)
    assert "_rosettabular_pipeline_names" not in code
    assert code == "import polars as pl\n\nmain = (\n    pl.scan_parquet('data/a.parquet')\n)\n"
    assert parse_polars(code, source_name="clean.py") == ir


def test_polars_parse_invalid_registry_diagnostics() -> None:
    """Malformed pipeline-name registries must raise precise diagnostics."""
    non_dict = (
        "import polars as pl\n\n"
        "_rosettabular_pipeline_names = 42\n\n"
        "main = (\n    pl.scan_parquet('data/a.parquet')\n)\n"
    )
    with pytest.raises(ParseError) as exc:
        parse_polars(non_dict, source_name="bad1.py")
    assert exc.value.diagnostic.code == "POLARS_INVALID_REGISTRY"

    non_str = (
        "import polars as pl\n\n"
        "_rosettabular_pipeline_names = {'main': 42}\n\n"
        "main = (\n    pl.scan_parquet('data/a.parquet')\n)\n"
    )
    with pytest.raises(ParseError) as exc:
        parse_polars(non_str, source_name="bad2.py")
    assert exc.value.diagnostic.code == "POLARS_INVALID_REGISTRY"

    duplicate = (
        "import polars as pl\n\n"
        "_rosettabular_pipeline_names = {'a': 'A'}\n"
        "_rosettabular_pipeline_names = {'b': 'B'}\n\n"
        "a = (\n    pl.scan_parquet('data/a.parquet')\n)\n"
    )
    with pytest.raises(ParseError) as exc:
        parse_polars(duplicate, source_name="bad3.py")
    assert exc.value.diagnostic.code == "POLARS_DUPLICATE_REGISTRY"

    duplicate_empty = (
        "import polars as pl\n\n"
        "_rosettabular_pipeline_names = {}\n"
        "_rosettabular_pipeline_names = {}\n\n"
        "a = (\n    pl.scan_parquet('data/a.parquet')\n)\n"
    )
    with pytest.raises(ParseError) as exc_empty:
        parse_polars(duplicate_empty, source_name="bad4.py")
    assert exc_empty.value.diagnostic.code == "POLARS_DUPLICATE_REGISTRY"


def test_m_transform_column_types_three_arg_culture() -> None:
    m_source = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("data/a.parquet")),\n'
        '    Typed = Table.TransformColumnTypes(Source, {{"id", Int64.Type}, {"amount", type number}}, "en-US")\n'
        "in\n"
        "    Typed\n"
    )
    ir = parse_m(m_source, source_name="culture.m")
    cast_step = ir.pipelines[0].steps[1]
    assert isinstance(cast_step, CastColumnsStep)
    assert cast_step.casts == (
        ColumnCast(column="id", data_type="int64"),
        ColumnCast(column="amount", data_type="float64"),
    )


def test_m_let_dataflow_wiring_and_rejection() -> None:
    # Duplicate binding in let block.
    dup = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    Source = Table.SelectColumns(Source, {"a"})\n'
        "in\n"
        "    Source\n"
    )
    with pytest.raises(ParseError) as exc_dup:
        parse_m(dup, source_name="dup.m")
    assert exc_dup.value.diagnostic.code == "M_DUPLICATE_STEP"

    # Dead / unused binding (in references earlier step).
    dead = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    Unused = Table.SelectColumns(Source, {"a"})\n'
        "in\n"
        "    Source\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_dead:
        parse_m(dead, source_name="dead.m")
    assert exc_dead.value.diagnostic.code == "M_NON_LINEAR_PIPELINE"

    # Branching (same step referenced twice).
    branch = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    Left = Table.SelectColumns(Source, {"a"}),\n'
        '    Right = Table.SelectColumns(Source, {"b"})\n'
        "in\n"
        "    Right\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_branch:
        parse_m(branch, source_name="branch.m")
    assert exc_branch.value.diagnostic.code == "M_NON_LINEAR_PIPELINE"

    # Undefined / external input table in non-head step.
    undef = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    Sel = Table.SelectColumns(ExternalTable, {"a"})\n'
        "in\n"
        "    Sel\n"
    )
    with pytest.raises(ParseError) as exc_undef:
        parse_m(undef, source_name="undef.m")
    assert exc_undef.value.diagnostic.code == "M_UNKNOWN_STEP"

    # Non-adjacent Table.ExpandTableColumn.
    non_adj = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    Joined = Table.NestedJoin(Source, {"id"}, dim, {"id"}, "j", JoinKind.LeftOuter),\n'
        "    Filtered = Table.SelectRows(Joined, each [id] > 0),\n"
        '    Expanded = Table.ExpandTableColumn(Joined, "j", {"name"}, {"name"})\n'
        "in\n"
        "    Expanded\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_orphan:
        parse_m(non_adj, source_name="orphan.m")
    assert exc_orphan.value.diagnostic.code == "M_ORPHAN_EXPAND"

    # Out-of-order head step.
    out_of_order = (
        "let\n"
        '    Sel = Table.SelectColumns(Source, {"a"}),\n'
        '    Source = Parquet.Document(File.Contents("a.parquet"))\n'
        "in\n"
        "    Sel\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_order:
        parse_m(out_of_order, source_name="order.m")
    assert exc_order.value.diagnostic.code == "M_NON_LINEAR_PIPELINE"

    # Duplicate shared pipeline names in section document.
    dup_pipe = (
        "section Section1;\n"
        'shared a = let\n    S = Parquet.Document(File.Contents("a.parquet"))\nin\n    S;\n'
        'shared a = let\n    S = Parquet.Document(File.Contents("b.parquet"))\nin\n    S;\n'
    )
    with pytest.raises(ParseError) as exc_dp:
        parse_m(dup_pipe, source_name="dup_pipe.m")
    assert exc_dp.value.diagnostic.code == "M_DUPLICATE_PIPELINE"

    # Double PromoteHeaders is rejected.
    double_promote = (
        "let\n"
        '    Source = Excel.Workbook(File.Contents("a.xlsx"), null, true),\n'
        '    Sheet = Source{[Item="S1",Kind="Sheet"]}[Data],\n'
        "    P1 = Table.PromoteHeaders(Sheet, [PromoteAllScalars=true]),\n"
        "    P2 = Table.PromoteHeaders(P1, [PromoteAllScalars=true])\n"
        "in\n"
        "    P2\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_p2:
        parse_m(double_promote, source_name="p2.m")
    assert exc_p2.value.diagnostic.code == "M_UNSUPPORTED_PROMOTE_HEADERS"

    # Inline Excel navigation enforces Kind="Sheet" and [Data].
    bad_inline_kind = (
        "let\n"
        '    Source = Excel.Workbook(File.Contents("a.xlsx"), null, true){[Item="Tbl",Kind="Table"]}[Data]\n'
        "in\n"
        "    Source\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_ik:
        parse_m(bad_inline_kind, source_name="ik.m")
    assert exc_ik.value.diagnostic.code == "M_UNSUPPORTED_NAVIGATION"

    bad_inline_no_data = (
        "let\n"
        '    Source = Excel.Workbook(File.Contents("a.xlsx"), null, true){[Item="S1",Kind="Sheet"]}\n'
        "in\n"
        "    Source\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_ind:
        parse_m(bad_inline_no_data, source_name="ind.m")
    assert exc_ind.value.diagnostic.code == "M_UNSUPPORTED_NAVIGATION"

    # Non-default Csv.Document options are rejected.
    bad_csv_delim = (
        "let\n"
        '    Source = Csv.Document(File.Contents("a.csv"), [Delimiter=";", Encoding=65001])\n'
        "in\n"
        "    Source\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_csv:
        parse_m(bad_csv_delim, source_name="csv.m")
    assert exc_csv.value.diagnostic.code == "M_UNSUPPORTED_CSV_OPTION"

    # Default Csv.Document options (null / Delimiter=",") are accepted.
    ok_csv = (
        'let\n    Source = Csv.Document(File.Contents("a.csv"), [Delimiter=","])\nin\n    Source\n'
    )
    assert isinstance(parse_m(ok_csv).pipelines[0].steps[0], SourceStep)


def test_m_not_operator_precedence() -> None:
    m_source = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        "    F1 = Table.SelectRows(Source, each not [a] = null),\n"
        "    F2 = Table.SelectRows(F1, each [a] = not [b]),\n"
        '    F3 = Table.SelectRows(F2, each (not ([region] = "Test")))\n'
        "in\n"
        "    F3\n"
    )
    ir = parse_m(m_source, source_name="not_prec.m")
    steps = ir.pipelines[0].steps
    f1 = steps[1]
    assert isinstance(f1, FilterRowsStep)
    assert f1.predicate == IsNullExpr(
        expr=UnaryExpr(op="not", operand=ColumnRefExpr(name="a")), negated=False
    )
    f2 = steps[2]
    assert isinstance(f2, FilterRowsStep)
    assert f2.predicate == BinaryExpr(
        op="eq",
        left=ColumnRefExpr(name="a"),
        right=UnaryExpr(op="not", operand=ColumnRefExpr(name="b")),
    )
    f3 = steps[3]
    assert isinstance(f3, FilterRowsStep)
    assert f3.predicate == UnaryExpr(
        op="not",
        operand=BinaryExpr(
            op="eq", left=ColumnRefExpr(name="region"), right=LiteralExpr(value="Test")
        ),
    )


def test_polars_default_join_how_is_inner() -> None:
    polars_source = (
        "import polars as pl\n\n"
        'dim = pl.scan_parquet("dim.parquet")\n'
        'fact = pl.scan_parquet("fact.parquet").join(dim, on="id")\n'
    )
    ir = parse_polars(polars_source, source_name="join_default.py")
    join_step = ir.pipelines[1].steps[1]
    assert isinstance(join_step, JoinStep)
    assert join_step.how == "inner"
    assert join_step.right_columns is None


@pytest.mark.parametrize(
    "snippet",
    [
        'df = pl.scan_parquet("a.parquet", n_rows=10)',
        'df = pl.scan_csv("a.csv", separator=";")',
        'df = pl.read_excel("a.xlsx").lazy()',
        'df = pl.read_excel("a.xlsx", sheet_name="S1", engine="calamine").lazy()',
        'df = pl.scan_parquet("a.parquet").select(["a"], extra=1)',
        'df = pl.scan_parquet("a.parquet").filter(pl.col("a") > 1, pl.col("b") > 2)',
        'df = pl.scan_parquet("a.parquet").group_by(["a"], maintain_order=True).agg([pl.len().alias("n")])',
        'df = pl.scan_parquet("a.parquet").sort(["a"], nulls_last=True)',
        'df = pl.scan_parquet("a.parquet").sort(["a"], maintain_order=True)',
        'df = pl.scan_parquet("a.parquet").unique(subset=["a"], keep="first")',
        'df = pl.scan_parquet("a.parquet").unique(maintain_order=True)',
        'a = pl.scan_parquet("a.parquet")\nb = pl.concat([a], how="horizontal")',
        'df = pl.scan_parquet("a.parquet").with_columns(pl.concat_str([pl.col("a")], ignore_nulls=False).alias("x"))',
        'df = pl.scan_parquet("a.parquet").with_columns(pl.concat_str([pl.col("a")], separator="-").alias("x"))',
        'df = pl.scan_parquet("a.parquet").with_columns(pl.col("a").str.strip_chars("x").alias("x"))',
        'df = pl.scan_parquet("a.parquet").with_columns(pl.col("a").cast(pl.Int64, strict=False).alias("a"))',
        'df = pl.scan_parquet("a.parquet").cast({"a": pl.Decimal(10, 2)})',
        'df = pl.scan_parquet("a.parquet").cast({"a": pl.Datetime("ms")})',
        'df = pl.scan_parquet("a.parquet").filter(pl.col("a") == None)',
        'df = pl.scan_parquet("a.parquet").filter(pl.col("a") != None)',
        'df = pl.scan_parquet("a.parquet").with_columns(pl.lit(1, dtype=pl.Int64).alias("x"))',
    ],
)
def test_polars_dropped_kwargs_and_null_comparison_rejected(snippet: str) -> None:
    src = f"import polars as pl\n{snippet}\n"
    with pytest.raises(UnsupportedSemanticsError):
        parse_polars(src, source_name="bad_args.py")


def test_polars_parallel_with_columns_conflict_rejected() -> None:
    ref_earlier = (
        "import polars as pl\n"
        'df = pl.scan_parquet("a.parquet").with_columns([\n'
        '    (pl.col("a") + 1).alias("x"),\n'
        '    (pl.col("x") * 2).alias("y"),\n'
        "])\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc1:
        parse_polars(ref_earlier, source_name="par1.py")
    assert exc1.value.diagnostic.code == "POLARS_PARALLEL_WITH_COLUMNS"

    dup_target = (
        "import polars as pl\n"
        'df = pl.scan_parquet("a.parquet").with_columns([\n'
        '    (pl.col("a") + 1).alias("x"),\n'
        '    (pl.col("b") + 2).alias("x"),\n'
        "])\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc2:
        parse_polars(dup_target, source_name="par2.py")
    assert exc2.value.diagnostic.code == "POLARS_PARALLEL_WITH_COLUMNS"

    # Independent multi-expression with_columns remains accepted.
    independent = (
        "import polars as pl\n"
        'df = pl.scan_parquet("a.parquet").with_columns([\n'
        '    (pl.col("a") + 1).alias("x"),\n'
        '    (pl.col("b") + 2).alias("y"),\n'
        "])\n"
    )
    ir = parse_polars(independent, source_name="par_ok.py")
    assert len(ir.pipelines[0].steps) == 3


def test_negative_fill_null_roundtrip() -> None:
    m_source = (
        "let\n"
        '    Source = Table.FromRows({{null, null}, {5, 1.5}}, {"i", "f"}),\n'
        '    F1 = Table.ReplaceValue(Source, null, -1, Replacer.ReplaceValue, {"i"}),\n'
        '    F2 = Table.ReplaceValue(F1, null, -2.5, Replacer.ReplaceValue, {"f"})\n'
        "in\n"
        "    F2\n"
    )
    ir1 = parse_m(m_source, source_name="neg_fill.m")
    assert ir1.pipelines[0].steps[1] == FillNullStep(op="fill_null", columns=("i",), value=-1)
    assert ir1.pipelines[0].steps[2] == FillNullStep(op="fill_null", columns=("f",), value=-2.5)

    polars_code = emit_polars(ir1)
    ir2 = parse_polars(polars_code, source_name="neg_fill.py")
    assert ir2 == ir1
    m_code = emit_m(ir2)
    assert parse_m(m_code, source_name="neg_fill2.m") == ir1

    ns: dict[str, object] = {}
    exec(compile(polars_code, "<neg_fill>", "exec"), ns)
    df = cast(pl.LazyFrame, ns["main"]).collect()
    assert df["i"].to_list() == [-1, 5]
    assert df["f"].to_list() == [-2.5, 1.5]

    # fill_null(None) is rejected in both parsers.
    bad_m = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    F = Table.ReplaceValue(Source, null, null, Replacer.ReplaceValue, {"i"})\n'
        "in\n"
        "    F\n"
    )
    with pytest.raises(UnsupportedSemanticsError):
        parse_m(bad_m)
    bad_py = 'import polars as pl\ndf = pl.scan_parquet("a.parquet").with_columns(pl.col("i").fill_null(None))\n'
    with pytest.raises(UnsupportedSemanticsError):
        parse_polars(bad_py)


def test_polars2_safe_casts_execute_and_roundtrip(tmp_path: Path) -> None:
    pq_path = tmp_path / "casts.parquet"
    pl.DataFrame(
        {
            "d_str": ["2026-01-15", None],
            "dt_str": ["2026-01-15 10:30:00", None],
            "b_str": ["true", "False"],
            "b_int": [1, 0],
            "d_from_dt": [dt.datetime(2026, 5, 20, 8, 0, 0), None],
            "d_native": [dt.date(2026, 2, 1), None],
            "dt_native": [dt.datetime(2026, 2, 1, 12, 0, 0), None],
            "b_native": [True, False],
            "n_str": ["10", "20"],
        }
    ).write_parquet(pq_path)

    m_source = (
        "let\n"
        f'    Source = Parquet.Document(File.Contents("{pq_path}")),\n'
        "    Typed = Table.TransformColumnTypes(Source, {\n"
        '        {"d_str", type date},\n'
        '        {"dt_str", type datetime},\n'
        '        {"b_str", type logical},\n'
        '        {"b_int", type logical},\n'
        '        {"d_from_dt", type date},\n'
        '        {"d_native", type date},\n'
        '        {"dt_native", type datetime},\n'
        '        {"b_native", type logical},\n'
        '        {"n_str", Int64.Type}\n'
        "    }),\n"
        '    Added = Table.AddColumn(Typed, "expr_bool", each Logical.From([b_int]))\n'
        "in\n"
        "    Added\n"
    )
    ir1 = parse_m(m_source, source_name="casts.m")
    polars_code = emit_polars(ir1)
    ast.parse(polars_code)
    assert parse_polars(polars_code, source_name="casts.py") == ir1
    assert emit_polars(parse_polars(polars_code)) == polars_code

    ns: dict[str, object] = {}
    exec(compile(polars_code, "<casts>", "exec"), ns)
    df = cast(pl.LazyFrame, ns["main"]).collect()
    assert df["d_str"].to_list() == [dt.date(2026, 1, 15), None]
    assert df["dt_str"].to_list() == [dt.datetime(2026, 1, 15, 10, 30, 0), None]
    assert df["b_str"].to_list() == [True, False]
    assert df["b_int"].to_list() == [True, False]
    assert df["d_from_dt"].to_list() == [dt.date(2026, 5, 20), None]
    assert df["d_native"].to_list() == [dt.date(2026, 2, 1), None]
    assert df["dt_native"].to_list() == [dt.datetime(2026, 2, 1, 12, 0, 0), None]
    assert df["b_native"].to_list() == [True, False]
    assert df["n_str"].to_list() == [10, 20]
    assert df["expr_bool"].to_list() == [True, False]


def test_date_part_arithmetic_no_int8_overflow(tmp_path: Path) -> None:
    pq_path = tmp_path / "dates.parquet"
    pl.DataFrame({"d": [dt.date(2026, 12, 31)]}).write_parquet(pq_path)

    m_source = (
        "let\n"
        f'    Source = Parquet.Document(File.Contents("{pq_path}")),\n'
        '    Added = Table.AddColumn(Source, "prod", each Date.Month([d]) * Date.Day([d]))\n'
        "in\n"
        "    Added\n"
    )
    ir1 = parse_m(m_source, source_name="date_mul.m")
    polars_code = emit_polars(ir1)
    assert parse_polars(polars_code, source_name="date_mul.py") == ir1

    ns: dict[str, object] = {}
    exec(compile(polars_code, "<date_mul>", "exec"), ns)
    df = cast(pl.LazyFrame, ns["main"]).collect()
    assert df["prod"].to_list() == [372]
    assert df["prod"].dtype == pl.Int64


def test_text_combine_null_handling_in_polars(tmp_path: Path) -> None:
    pq_path = tmp_path / "txt.parquet"
    pl.DataFrame({"a": ["hi", None], "b": ["!", "ok"]}).write_parquet(pq_path)
    m_source = (
        "let\n"
        f'    Source = Parquet.Document(File.Contents("{pq_path}")),\n'
        '    Added = Table.AddColumn(Source, "c", each Text.Combine({[a], [b]}))\n'
        "in\n"
        "    Added\n"
    )
    ir = parse_m(m_source)
    polars_code = emit_polars(ir)
    assert "ignore_nulls=True" in polars_code
    assert parse_polars(polars_code) == ir
    ns: dict[str, object] = {}
    exec(compile(polars_code, "<txt>", "exec"), ns)
    df = cast(pl.LazyFrame, ns["main"]).collect()
    assert df["c"].to_list() == ["hi!", "ok"]


def test_scientific_notation_nonfinite_huge_int_and_depth_guards() -> None:
    m_sci = (
        "let\n"
        '    Source = Table.FromRows({{1e-05, 2.5E+3}}, {"small", "big"}),\n'
        '    Added = Table.AddColumn(Source, "eps", each [small] + 0.00001)\n'
        "in\n"
        "    Added\n"
    )
    ir1 = parse_m(m_sci, source_name="sci.m")
    m_rt = emit_m(ir1)
    assert parse_m(m_rt, source_name="sci2.m") == ir1
    py_rt = emit_polars(ir1)
    assert parse_polars(py_rt, source_name="sci.py") == ir1

    # Overflow to inf in scientific notation -> M_INVALID_NUMBER.
    m_inf = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        '    Added = Table.AddColumn(Source, "x", each 1e400)\n'
        "in\n"
        "    Added\n"
    )
    with pytest.raises(ParseError) as exc_inf:
        parse_m(m_inf, source_name="inf.m")
    assert exc_inf.value.diagnostic.code == "M_INVALID_NUMBER"

    # Huge integer (>4300 digits) -> M_INVALID_NUMBER.
    huge = "9" * 5000
    m_huge = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        f'    Added = Table.AddColumn(Source, "x", each {huge})\n'
        "in\n"
        "    Added\n"
    )
    with pytest.raises(ParseError) as exc_huge:
        parse_m(m_huge, source_name="huge.m")
    assert exc_huge.value.diagnostic.code == "M_INVALID_NUMBER"

    # Embedded JSON NaN / Infinity rejected.
    raw_nan = b"[[NaN]]"
    comp = zlib.compressobj(wbits=-15)
    b64_nan = base64.b64encode(comp.compress(raw_nan) + comp.flush()).decode("ascii")
    m_nan_emb = (
        "let\n"
        f'    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("{b64_nan}", BinaryEncoding.Base64), Compression.Deflate)), type table [a = _t])\n'
        "in\n"
        "    Source\n"
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_emb:
        parse_m(m_nan_emb, source_name="nan_emb.m")
    assert exc_emb.value.diagnostic.code == "M_INVALID_EMBEDDED_TABLE"

    # Polars non-finite float rejected.
    py_inf = 'import polars as pl\ndf = pl.scan_parquet("a.parquet").with_columns(pl.lit(1e400).alias("x"))\n'
    with pytest.raises(ParseError) as exc_py_inf:
        parse_polars(py_inf, source_name="inf.py")
    assert exc_py_inf.value.diagnostic.code == "POLARS_INVALID_NUMBER"

    # Excessive expression depth raises ParseError (not RecursionError).
    deep_m = (
        "let\n"
        '    Source = Parquet.Document(File.Contents("a.parquet")),\n'
        f'    Added = Table.AddColumn(Source, "x", each {"(" * 250}1{")" * 250})\n'
        "in\n"
        "    Added\n"
    )
    with pytest.raises(ParseError) as exc_dm:
        parse_m(deep_m, source_name="deep.m")
    assert exc_dm.value.diagnostic.code == "M_EXPRESSION_TOO_DEEP"

    deep_py = (
        "import polars as pl\n"
        f'df = pl.scan_parquet("a.parquet").with_columns(({"-" * 250}pl.col("a")).alias("x"))\n'
    )
    with pytest.raises(ParseError) as exc_dp:
        parse_polars(deep_py, source_name="deep.py")
    assert exc_dp.value.diagnostic.code == "POLARS_EXPRESSION_TOO_DEEP"


def test_m_keyword_and_escape_identifier_quoting_roundtrip() -> None:
    ir = EtlIR(
        pipelines=(
            EtlPipeline(
                name="in",
                steps=(
                    SourceStep(op="source", format="parquet", path="a.parquet"),
                    AddColumnStep(
                        op="add_column",
                        name='col#(lf)\nwith\t"quotes"',
                        expr=ColumnRefExpr(name="let"),
                    ),
                ),
            ),
            EtlPipeline(
                name="ref#(lf)\tname",
                steps=(ConcatStep(op="concat", pipelines=("in",)),),
            ),
        )
    )
    m_code = emit_m(ir)
    assert 'shared #"in" =' in m_code
    assert 'shared #"ref#(#)(lf)#(tab)name" =' in m_code
    assert '[#"let"]' in m_code
    ir2 = parse_m(m_code, source_name="kw.m")
    assert ir2 == ir
    assert emit_m(ir2) == m_code


def test_m_step_prefix_avoids_shadowing_shared_pipeline() -> None:
    ir = EtlIR(
        pipelines=(
            EtlPipeline(
                name="Step1",
                steps=(SourceStep(op="source", format="parquet", path="dim.parquet"),),
            ),
            EtlPipeline(
                name="fact",
                steps=(
                    SourceStep(op="source", format="parquet", path="fact.parquet"),
                    JoinStep(
                        op="join",
                        right_pipeline="Step1",
                        left_on=("id",),
                        right_on=("id",),
                        how="left",
                        right_columns=("val",),
                    ),
                ),
            ),
        )
    )
    m_code = emit_m(ir)
    assert "    _Step1 = " in m_code
    assert "    _Step2_Join = " in m_code
    assert "    Step1 = " not in m_code
    ir2 = parse_m(m_code, source_name="shadow.m")
    assert ir2 == ir
    assert emit_m(ir2) == m_code


def test_polars_external_pipeline_sanitization_and_collision_avoidance() -> None:
    ir = EtlIR(
        pipelines=(
            EtlPipeline(
                name="Supply Analytics",
                steps=(
                    SourceStep(op="source", format="parquet", path="fact.parquet"),
                    JoinStep(
                        op="join",
                        right_pipeline="Supply_Analytics",
                        left_on=("id",),
                        right_on=("id",),
                        how="left",
                        right_columns=("val",),
                    ),
                ),
            ),
            EtlPipeline(
                name="merged",
                steps=(
                    ConcatStep(
                        op="concat", pipelines=("Supply Analytics", "2024 External", "class")
                    ),
                ),
            ),
        )
    )
    code = emit_polars(ir)
    ast.parse(code)
    assert "_rosettabular_pipeline_names" in code
    ir2 = parse_polars(code, source_name="ext.py")
    assert ir2 == ir
    assert emit_polars(ir2) == code


def test_join_overlapping_and_empty_right_columns_roundtrip(tmp_path: Path) -> None:
    left_pq = tmp_path / "left.parquet"
    right_pq = tmp_path / "right.parquet"
    pl.DataFrame({"id": [1, 2], "lval": [10, 20]}).write_parquet(left_pq)
    pl.DataFrame({"id": [1, 2], "rval": ["a", "b"], "extra": [100, 200]}).write_parquet(right_pq)

    # Overlapping right_columns includes key column "id".
    ir_overlap = EtlIR(
        pipelines=(
            EtlPipeline(
                name="right_tbl",
                steps=(SourceStep(op="source", format="parquet", path=str(right_pq)),),
            ),
            EtlPipeline(
                name="joined",
                steps=(
                    SourceStep(op="source", format="parquet", path=str(left_pq)),
                    JoinStep(
                        op="join",
                        right_pipeline="right_tbl",
                        left_on=("id",),
                        right_on=("id",),
                        how="inner",
                        right_columns=("id", "rval"),
                    ),
                ),
            ),
        )
    )
    py_overlap = emit_polars(ir_overlap)
    ns: dict[str, object] = {}
    exec(compile(py_overlap, "<overlap>", "exec"), ns)
    df_overlap = cast(pl.LazyFrame, ns["joined"]).collect()
    assert df_overlap.columns == ["id", "lval", "rval"]

    # Empty right_columns=() is distinct from right_columns=None in both M and Polars.
    ir_empty = EtlIR(
        pipelines=(
            EtlPipeline(
                name="right_tbl",
                steps=(SourceStep(op="source", format="parquet", path=str(right_pq)),),
            ),
            EtlPipeline(
                name="joined_empty",
                steps=(
                    SourceStep(op="source", format="parquet", path=str(left_pq)),
                    JoinStep(
                        op="join",
                        right_pipeline="right_tbl",
                        left_on=("id",),
                        right_on=("id",),
                        how="inner",
                        right_columns=(),
                    ),
                ),
            ),
            EtlPipeline(
                name="joined_none",
                steps=(
                    SourceStep(op="source", format="parquet", path=str(left_pq)),
                    JoinStep(
                        op="join",
                        right_pipeline="right_tbl",
                        left_on=("id",),
                        right_on=("id",),
                        how="inner",
                        right_columns=None,
                    ),
                ),
            ),
        )
    )
    m_code = emit_m(ir_empty)
    assert 'Table.ExpandTableColumn(Step2_Join, "joined", {}, {})' in m_code
    assert parse_m(m_code) == ir_empty

    py_code = emit_polars(ir_empty)
    assert parse_polars(py_code) == ir_empty
    ns2: dict[str, object] = {}
    exec(compile(py_code, "<empty_join>", "exec"), ns2)
    df_empty = cast(pl.LazyFrame, ns2["joined_empty"]).collect()
    assert df_empty.columns == ["id", "lval"]


def test_ir_validators_and_boundary_rejections() -> None:
    # Pydantic IR model validations.
    with pytest.raises(ValidationError):
        LiteralExpr(value=float("nan"))
    with pytest.raises(ValidationError):
        LiteralExpr(value=float("inf"))
    with pytest.raises(ValidationError):
        FillNullStep(columns=("a",), value=float("nan"))
    with pytest.raises(ValidationError):
        FillNullStep(columns=(), value=0)
    with pytest.raises(ValidationError):
        FillNullStep(columns=("a",), value=None)
    with pytest.raises(ValidationError):
        LiteralTableStep(columns=("a", "a"), rows=((1, 2),))
    with pytest.raises(ValidationError):
        LiteralTableStep(columns=(), rows=((),))
    with pytest.raises(ValidationError):
        LiteralTableStep(columns=("a",), rows=((float("inf"),),))
    with pytest.raises(ValidationError):
        CastColumnsStep(
            casts=(
                ColumnCast(column="a", data_type="int64"),
                ColumnCast(column="a", data_type="string"),
            )
        )
    with pytest.raises(ValidationError):
        RenameColumnsStep(
            mapping=(
                ColumnRename(old_name="a", new_name="b"),
                ColumnRename(old_name="a", new_name="c"),
            )
        )
    with pytest.raises(ValidationError):
        ConcatStep(pipelines=())
    with pytest.raises(ValidationError):
        DistinctStep(columns=())
    with pytest.raises(ValidationError):
        ReplaceTextStep(columns=(), old="a", new="b")
    with pytest.raises(ValidationError):
        FuncCallExpr(func="concat", args=())
    with pytest.raises(ValidationError):
        EtlIR(
            pipelines=(
                EtlPipeline(name="p", steps=(SourceStep(format="parquet", path="a.parquet"),)),
                EtlPipeline(name="p", steps=(SourceStep(format="parquet", path="b.parquet"),)),
            )
        )

    # Parser boundaries raise RosettabularError (not ValidationError).
    m_invalid_cases = [
        "let S = Table.Combine({}) in S",
        'let S = Parquet.Document(File.Contents("a.parquet")), D = Table.Distinct(S, {}) in D',
        'let S = Parquet.Document(File.Contents("a.parquet")), R = Table.ReplaceValue(S, null, 0, Replacer.ReplaceValue, {}) in R',
        'let S = Parquet.Document(File.Contents("a.parquet")), R = Table.ReplaceValue(S, "a", "b", Replacer.ReplaceText, {}) in R',
        'let S = Parquet.Document(File.Contents("a.parquet")), A = Table.AddColumn(S, "c", each Text.Combine({})) in A',
        'let S = Table.FromRows({{1, 2}}, {"a", "a"}) in S',
        'let S = Parquet.Document(File.Contents("a.parquet")), T = Table.TransformColumnTypes(S, {{"a", Int64.Type}, {"a", type text}}) in T',
        'let S = Parquet.Document(File.Contents("a.parquet")), R = Table.RenameColumns(S, {{"a", "b"}, {"a", "c"}}) in R',
    ]
    for m_bad in m_invalid_cases:
        with pytest.raises((ParseError, UnsupportedSemanticsError)):
            parse_m(m_bad)

    py_invalid_cases = [
        "import polars as pl\na = pl.concat([])\n",
        'import polars as pl\na = pl.scan_parquet("a.parquet").unique(subset=[])\n',
        'import polars as pl\na = pl.scan_parquet("a.parquet").with_columns([])\n',
        'import polars as pl\na = pl.scan_parquet("a.parquet").with_columns(pl.concat_str([]).alias("c"))\n',
        'import polars as pl\na = pl.LazyFrame({"x": [1], "x": [2]})\n',
        'import polars as pl\na = pl.scan_parquet("a.parquet").cast({"x": pl.Int64, "x": pl.String})\n',
        'import polars as pl\na = pl.scan_parquet("a.parquet").rename({"x": "y", "x": "z"})\n',
        'import polars as pl\na = pl.scan_parquet("a.parquet")\na = pl.scan_parquet("b.parquet")\n',
    ]
    for py_bad in py_invalid_cases:
        with pytest.raises((ParseError, UnsupportedSemanticsError)):
            parse_polars(py_bad)

    # Emitter boundaries raise EmitError even for model_construct-built invalid IR.
    no_sheet_ir = EtlIR(
        pipelines=(
            EtlPipeline(
                name="excel_no_sheet",
                steps=(SourceStep(op="source", format="excel", path="a.xlsx", sheet=None),),
            ),
        )
    )
    with pytest.raises(EmitError) as exc_me:
        emit_m(no_sheet_ir)
    assert exc_me.value.diagnostic.code == "M_EMIT_EXCEL_SHEET_REQUIRED"
    with pytest.raises(EmitError) as exc_pe:
        emit_polars(no_sheet_ir)
    assert exc_pe.value.diagnostic.code == "POLARS_EMIT_EXCEL_SHEET_REQUIRED"

    bad_ir_cases = [
        EtlIR.model_construct(
            pipelines=(
                EtlPipeline(name="p", steps=(SourceStep(format="parquet", path="a.parquet"),)),
                EtlPipeline(name="p", steps=(SourceStep(format="parquet", path="b.parquet"),)),
            )
        ),
        EtlIR(pipelines=(EtlPipeline(name="empty", steps=()),)),
        EtlIR(pipelines=(EtlPipeline(name="no_head", steps=(SelectColumnsStep(columns=("a",)),)),)),
        EtlIR.model_construct(
            pipelines=(
                EtlPipeline.model_construct(
                    name="nan_lit",
                    steps=(
                        SourceStep(format="parquet", path="a.parquet"),
                        AddColumnStep.model_construct(
                            op="add_column",
                            name="x",
                            expr=LiteralExpr.model_construct(kind="literal", value=math.nan),
                        ),
                    ),
                ),
            )
        ),
        EtlIR.model_construct(
            pipelines=(
                EtlPipeline.model_construct(
                    name="empty_concat",
                    steps=(ConcatStep.model_construct(op="concat", pipelines=()),),
                ),
            )
        ),
        EtlIR.model_construct(
            pipelines=(
                EtlPipeline.model_construct(
                    name="empty_distinct",
                    steps=(
                        SourceStep(format="parquet", path="a.parquet"),
                        DistinctStep.model_construct(op="distinct", columns=()),
                    ),
                ),
            )
        ),
        EtlIR.model_construct(
            pipelines=(
                EtlPipeline.model_construct(
                    name="empty_fill",
                    steps=(
                        SourceStep(format="parquet", path="a.parquet"),
                        FillNullStep.model_construct(op="fill_null", columns=(), value=0),
                    ),
                ),
            )
        ),
        EtlIR.model_construct(
            pipelines=(
                EtlPipeline.model_construct(
                    name="empty_replace",
                    steps=(
                        SourceStep(format="parquet", path="a.parquet"),
                        ReplaceTextStep.model_construct(
                            op="replace_text", columns=(), old="a", new="b"
                        ),
                    ),
                ),
            )
        ),
        EtlIR.model_construct(
            pipelines=(
                EtlPipeline.model_construct(
                    name="empty_concat_str",
                    steps=(
                        SourceStep(format="parquet", path="a.parquet"),
                        AddColumnStep.model_construct(
                            op="add_column",
                            name="c",
                            expr=FuncCallExpr.model_construct(
                                kind="func_call", func="concat", args=()
                            ),
                        ),
                    ),
                ),
            )
        ),
    ]
    for bad_ir in bad_ir_cases:
        with pytest.raises(EmitError):
            emit_m(bad_ir)
        with pytest.raises(EmitError):
            emit_polars(bad_ir)


def test_m_hash_table_literal_and_type_forms() -> None:
    list_src = 'let\n    Source = #table({"a", "b"}, {{1, "x"}, {2, null}})\nin\n    Source\n'
    ir1 = parse_m(list_src, source_name="ht1.m")
    step1 = ir1.pipelines[0].steps[0]
    assert isinstance(step1, LiteralTableStep)
    assert step1.columns == ("a", "b")
    assert step1.rows == ((1, "x"), (2, None))

    empty_typed_src = (
        "let\n"
        "    Source = #table(type table [id = Int64.Type, x = Number.Type], {})\n"
        "in\n"
        "    Source\n"
    )
    ir2 = parse_m(empty_typed_src, source_name="ht2.m")
    step2 = ir2.pipelines[0].steps[0]
    assert isinstance(step2, LiteralTableStep)
    assert step2.columns == ("id", "x")
    assert step2.rows == ()

    quoted_col_src = (
        "let\n"
        '    Source = #table(type table [#"Unit Price" = type number], {{12.5}})\n'
        "in\n"
        "    Source\n"
    )
    ir3 = parse_m(quoted_col_src, source_name="ht3.m")
    step3 = ir3.pipelines[0].steps[0]
    assert isinstance(step3, LiteralTableStep)
    assert step3.columns == ("Unit Price",)
    assert step3.rows == ((12.5,),)

    with pytest.raises(UnsupportedSemanticsError) as exc_bad_cols:
        parse_m("let\n    Source = #table(bad_cols, {{1}})\nin\n    Source\n")
    assert exc_bad_cols.value.diagnostic.code == "M_UNSUPPORTED_HASH_TABLE"

    with pytest.raises(UnsupportedSemanticsError) as exc_bad_rows:
        parse_m('let\n    Source = #table({"a"}, bad_rows)\nin\n    Source\n')
    assert exc_bad_rows.value.diagnostic.code == "M_UNSUPPORTED_HASH_TABLE"

    with pytest.raises(ParseError) as exc_dup:
        parse_m('let\n    Source = #table({"a", "a"}, {{1, 2}})\nin\n    Source\n')
    assert exc_dup.value.diagnostic.code == "M_DUPLICATE_COLUMN"

    with pytest.raises(UnsupportedSemanticsError) as exc_wide:
        parse_m('let\n    Source = #table({"a"}, {{1, 2}})\nin\n    Source\n')
    assert exc_wide.value.diagnostic.code == "M_UNSUPPORTED_FROM_ROWS"
