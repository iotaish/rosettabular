"""Phase 2 roundtrip tests for ETL track: M <=> EtlIR <=> Polars."""

from __future__ import annotations

import ast
from pathlib import Path

import polars as pl
import pytest

from rosettabular.emitters.m_emitter import emit_m
from rosettabular.emitters.polars_emitter import emit_polars
from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError
from rosettabular.ir.etl_ir import (
    AddColumnStep,
    CastColumnsStep,
    DropColumnsStep,
    FilterRowsStep,
    JoinStep,
    LiteralExpr,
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
    with pytest.raises(ParseError) as exc:
        parse_m(unknown_m, source_name="unknown.m")
    assert exc.value.diagnostic.code == "M_SYNTAX_ERROR"
