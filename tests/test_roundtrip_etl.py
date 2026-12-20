"""Phase 2 roundtrip tests for ETL track: M <=> EtlIR <=> Polars."""

from __future__ import annotations

import ast
import base64
import json
import zlib
from pathlib import Path
from typing import cast

import polars as pl
import pytest

from rosettabular.emitters.m_emitter import emit_m
from rosettabular.emitters.polars_emitter import emit_polars
from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError
from rosettabular.ir.etl_ir import (
    AddColumnStep,
    CastColumnsStep,
    ConcatStep,
    DropColumnsStep,
    EtlIR,
    EtlPipeline,
    FilterRowsStep,
    JoinStep,
    LiteralExpr,
    LiteralTableStep,
    ReplaceTextStep,
    SourceStep,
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
