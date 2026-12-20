"""Phase 3 roundtrip tests for Semantic track: TMDL/DAX <=> SemanticIR <=> Malloy."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from rosettabular.emitters.malloy_emitter import compile_malloy, emit_malloy
from rosettabular.emitters.tmdl_emitter import emit_tmdl
from rosettabular.ir.diagnostics import UnsupportedSemanticsError
from rosettabular.parsers.dax_parser import parse_dax
from rosettabular.parsers.malloy_parser import parse_malloy
from rosettabular.parsers.tmdl_parser import parse_tmdl


def _build_parquet_fixtures(base_dir: Path) -> tuple[Path, Path]:
    products_path = base_dir / "products.parquet"
    sales_path = base_dir / "sales.parquet"
    pl.DataFrame(
        {
            "product_id": [1, 2],
            "product_name": ["Atlas", "Chess"],
            "category": ["Books", "Games"],
            "unit_cost": [20.0, 15.0],
        }
    ).write_parquet(products_path)
    pl.DataFrame(
        {
            "order_id": [1, 2, None, 4],
            "product_id": [1, 1, 2, 2],
            "region": ["East", "West", "East", "East"],
            "quantity": [2, 1, 3, 0],
            "amount": [100.0, 50.0, 150.0, 0.0],
        }
    ).write_parquet(sales_path)
    return products_path, sales_path


def test_roundtrip_tmdl_to_malloy_to_tmdl_all_constructs(tmp_path: Path) -> None:
    products_path, sales_path = _build_parquet_fixtures(tmp_path)

    tmdl_source = f"""
table sales
\tcolumn order_id
\t\tdataType: int64
\tcolumn product_id
\t\tdataType: int64
\tcolumn region
\t\tdataType: string
\tcolumn quantity
\t\tdataType: int64
\tcolumn amount
\t\tdataType: double
\tcolumn tier = IF(sales[amount] > 100, "High", "Low")
\tmeasure total_amount = SUM(sales[amount])
\tmeasure avg_amount = AVERAGE(sales[amount])
\tmeasure min_amount = MIN(sales[amount])
\tmeasure max_amount = MAX(sales[amount])
\tmeasure order_count = COUNT(sales[order_id])
\tmeasure distinct_products = DISTINCTCOUNT(sales[product_id])
\tmeasure unit_revenue = DIVIDE(SUM(sales[amount]), SUM(sales[quantity]))
\tmeasure unit_revenue_zero = DIVIDE(SUM(sales[amount]), SUM(sales[quantity]), 0)
\tmeasure east_sales = CALCULATE(SUM(sales[amount]), KEEPFILTERS(sales[region] = "East"))
\tmeasure east_books_sales = CALCULATE(SUM(sales[amount]), KEEPFILTERS(sales[region] = "East"), KEEPFILTERS(products[category] = "Books"))
\tmeasure east_order_count = CALCULATE(COUNT(sales[order_id]), KEEPFILTERS(sales[region] = "East"))
\tmeasure scaled_total = ([total_amount] * 1.1) + 5 - 5
\tpartition sales_part = m
\t\tmode: import
\t\tsource =
\t\t\tlet
\t\t\t\tSource = Parquet.Document(File.Contents("{sales_path}"))
\t\t\tin
\t\t\t\tSource

table products
\tcolumn product_id
\t\tdataType: int64
\t\tisKey
\tcolumn product_name
\t\tdataType: string
\tcolumn category
\t\tdataType: string
\tcolumn unit_cost
\t\tdataType: double
\tpartition products_part = m
\t\tmode: import
\t\tsource =
\t\t\tlet
\t\t\t\tSource = Parquet.Document(File.Contents("{products_path}"))
\t\t\tin
\t\t\t\tSource

relationship sales_to_products
\tfromColumn: sales.product_id
\ttoColumn: products.product_id
\tcrossFilteringBehavior: oneDirection
"""
    ir1 = parse_tmdl(tmdl_source, source_name="model.tmdl")
    malloy_code = emit_malloy(ir1)

    # Verify malloy-cli compiles both the model and a full query without error.
    sql = compile_malloy(
        malloy_code,
        query=(
            "sales -> { group_by: products.category, tier "
            "aggregate: total_amount avg_amount min_amount max_amount order_count "
            "distinct_products unit_revenue unit_revenue_zero east_sales "
            "east_books_sales east_order_count scaled_total }"
        ),
    )
    assert "SELECT" in sql.upper()

    ir2 = parse_malloy(malloy_code, source_name="model.malloy")
    assert ir2 == ir1

    tmdl2 = emit_tmdl(ir2)
    ir3 = parse_tmdl(tmdl2, source_name="roundtrip.tmdl")
    assert ir3 == ir1


def test_roundtrip_malloy_to_tmdl_to_malloy(tmp_path: Path) -> None:
    products_path, sales_path = _build_parquet_fixtures(tmp_path)
    malloy_source = f"""-- @column product_id: int64
-- @column category: string
source: products is duckdb.table('{products_path}') extend {{
  primary_key: product_id
}}

-- @column order_id: int64
-- @column product_id: int64
-- @column region: string
-- @column amount: float64
source: sales is duckdb.table('{sales_path}') extend {{
  join_one: products on product_id = products.product_id

  dimension:
    is_large is amount >= 100

  measure:
    total_sales is sum(amount)
    east_total is total_sales {{ where: region = 'East' }}
    non_null_orders is count() {{ where: order_id != null }}
}}
"""
    ir1 = parse_malloy(malloy_source, source_name="input.malloy")
    tmdl_code = emit_tmdl(ir1)
    ir2 = parse_tmdl(tmdl_code, source_name="mid.tmdl")
    assert ir2 == ir1

    malloy_code2 = emit_malloy(ir2)
    compile_malloy(malloy_code2)
    ir3 = parse_malloy(malloy_code2, source_name="out.malloy")
    assert ir3 == ir1


@pytest.mark.parametrize(
    ("expr", "expected_code"),
    [
        ('CALCULATE(SUM(sales[amount]), sales[region] = "East")', "DAX_FILTER_OVERRIDE"),
        ("CALCULATE(SUM(sales[amount]), ALL(sales))", "DAX_UNSUPPORTED_ALL"),
        (
            "CALCULATE(SUM(sales[amount]), ALLEXCEPT(sales, sales[region]))",
            "DAX_UNSUPPORTED_ALLEXCEPT",
        ),
        ("SUMX(sales, CALCULATE(SUM(sales[amount])))", "DAX_UNSUPPORTED_SUMX"),
        ("ALL(products)", "DAX_UNSUPPORTED_ALL"),
        ("ALLEXCEPT(sales, sales[region])", "DAX_UNSUPPORTED_ALLEXCEPT"),
    ],
)
def test_dax_forbidden_semantics_raise_with_span(expr: str, expected_code: str) -> None:
    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        parse_dax(expr, table_name="sales", source_name="bad.dax")
    diag = exc_info.value.diagnostic
    assert diag.code == expected_code
    assert diag.span is not None
    assert diag.span.line == 1
    assert diag.span.column >= 1


def test_tmdl_bidirectional_and_malloy_join_many_rejected() -> None:
    bad_tmdl = """
table sales
\tcolumn product_id
\t\tdataType: int64
table products
\tcolumn product_id
\t\tdataType: int64
relationship bad_rel
\tfromColumn: sales.product_id
\ttoColumn: products.product_id
\tcrossFilteringBehavior: bothDirections
"""
    with pytest.raises(UnsupportedSemanticsError) as tmdl_exc:
        parse_tmdl(bad_tmdl, source_name="bad.tmdl")
    assert tmdl_exc.value.diagnostic.code == "TMDL_UNSUPPORTED_CROSS_FILTER"
    assert tmdl_exc.value.diagnostic.span is not None
    assert tmdl_exc.value.diagnostic.span.line == 11

    bad_malloy = """source: a is duckdb.table('a.parquet') extend {
  join_many: b on id = b.a_id
}
"""
    with pytest.raises(UnsupportedSemanticsError) as malloy_exc:
        parse_malloy(bad_malloy, source_name="bad.malloy")
    assert malloy_exc.value.diagnostic.code == "MALLOY_UNSUPPORTED_CLAUSE"
    assert malloy_exc.value.diagnostic.span is not None
    assert malloy_exc.value.diagnostic.span.line == 2


def test_roundtrip_semantic_expanded_syntax_is_not_null_and_idempotency(tmp_path: Path) -> None:
    import datetime as dt

    sales_path = tmp_path / "sales_ext.parquet"
    pl.DataFrame(
        {
            "order_id": [1, None, 3],
            "region": [" East ", "west", "North"],
            "order_date": [dt.date(2026, 1, 5), dt.date(2026, 6, 15), dt.date(2026, 12, 25)],
            "amount": [150.0, 60.0, 10.0],
        }
    ).write_parquet(sales_path)

    tmdl_source = f"""
table sales
\tcolumn order_id
\t\tdataType: int64
\tcolumn region
\t\tdataType: string
\tcolumn order_date
\t\tdataType: date
\tcolumn amount
\t\tdataType: double
\tcolumn bucket = SWITCH(TRUE(), sales[amount] >= 100, "High", sales[amount] >= 50, "Mid", "Low")
\tcolumn is_missing_order = ISBLANK(sales[order_id])
\tcolumn has_order = NOT(ISBLANK(sales[order_id]))
\tcolumn reg_upper = UPPER(TRIM(sales[region]))
\tcolumn reg_lower = LOWER(sales[region])
\tcolumn reg_tag = CONCATENATE(sales[region], "_x")
\tcolumn yr = YEAR(sales[order_date])
\tcolumn mo = MONTH(sales[order_date])
\tcolumn dy = DAY(sales[order_date])
\tmeasure order_count = COUNT(sales[order_id])
\tmeasure active_orders = CALCULATE(COUNT(sales[order_id]), KEEPFILTERS(NOT(ISBLANK(sales[order_id]))))
\tpartition sales_part = m
\t\tmode: import
\t\tsource =
\t\t\tlet
\t\t\t\tSource = Parquet.Document(File.Contents("{sales_path}"))
\t\t\tin
\t\t\t\tSource
"""
    ir1 = parse_tmdl(tmdl_source, source_name="ext.tmdl")
    malloy_code = emit_malloy(ir1)
    assert "is not null" in malloy_code
    assert "!= null" not in malloy_code

    sql = compile_malloy(
        malloy_code,
        query=(
            "sales -> { group_by: bucket is_missing_order has_order "
            "reg_upper reg_lower reg_tag yr mo dy "
            "aggregate: order_count active_orders }"
        ),
        workdir=tmp_path,
    )
    assert "SELECT" in sql.upper()

    ir2 = parse_malloy(malloy_code, source_name="ext.malloy")
    assert ir2 == ir1
    assert emit_malloy(ir2) == malloy_code

    tmdl_code = emit_tmdl(ir2)
    ir3 = parse_tmdl(tmdl_code, source_name="ext2.tmdl")
    assert ir3 == ir1
    assert emit_tmdl(ir3) == tmdl_code

    # Legacy `!= null` syntax still parses into identical canonical IR.
    legacy_malloy = malloy_code.replace("is not null", "!= null")
    assert parse_malloy(legacy_malloy, source_name="legacy.malloy") == ir1
