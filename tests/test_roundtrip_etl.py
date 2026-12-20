"""Phase 2 roundtrip tests for ETL track: M <=> EtlIR <=> Polars."""

from __future__ import annotations

import ast
from pathlib import Path

import polars as pl
import pytest

from rosettabular.emitters.m_emitter import emit_m
from rosettabular.emitters.polars_emitter import emit_polars
from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError
from rosettabular.ir.etl_ir import JoinStep, SourceStep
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
