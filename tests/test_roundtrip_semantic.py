"""Phase 3 roundtrip tests for Semantic track: TMDL/DAX <=> SemanticIR <=> Malloy."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import duckdb
import polars as pl
import pytest
from pydantic import ValidationError

from rosettabular.emitters.dax_emitter import emit_dax
from rosettabular.emitters.malloy_emitter import compile_malloy, emit_malloy
from rosettabular.emitters.tmdl_emitter import emit_tmdl
from rosettabular.ir.diagnostics import EmitError, ParseError, UnsupportedSemanticsError
from rosettabular.ir.semantic_ir import (
    AggExpr,
    ColumnExpr,
    ColumnIR,
    DimensionIR,
    FilteredExpr,
    MeasureIR,
    RelationshipIR,
    SemanticBinaryExpr,
    SemanticFuncExpr,
    SemanticIR,
    SemanticLiteralExpr,
    SwitchExpr,
    TableIR,
)
from rosettabular.parsers.dax_parser import parse_dax
from rosettabular.parsers.malloy_parser import parse_malloy
from rosettabular.parsers.tmdl_parser import parse_tmdl, parse_tmdl_dir, parse_tmdl_partitions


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


def test_semantic_ir_validators_reject_invalid_structures() -> None:
    with pytest.raises(ValidationError):
        SemanticLiteralExpr(value=float("nan"))
    with pytest.raises(ValidationError):
        SemanticLiteralExpr(value=float("inf"))
    with pytest.raises(ValidationError):
        SemanticLiteralExpr(value=float("-inf"))
    with pytest.raises(ValidationError):
        FilteredExpr(
            expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
            filters=(),
        )
    with pytest.raises(ValidationError):
        SwitchExpr(cases=(), default=SemanticLiteralExpr(value="Other"))
    with pytest.raises(ValidationError):
        SemanticIR(
            tables=(
                TableIR(name="sales", source_path="a.parquet"),
                TableIR(name="sales", source_path="b.parquet"),
            )
        )


def test_precedence_divide_if_switch_nested_and_malloy_compile(tmp_path: Path) -> None:
    _, sales_path = _build_parquet_fixtures(tmp_path)
    tmdl = f"""
table sales
\tcolumn order_id
\t\tdataType: int64
\tcolumn region
\t\tdataType: string
\tcolumn quantity
\t\tdataType: int64
\tcolumn amount
\t\tdataType: double
\tcolumn nested_tier = IF(sales[amount] > 100, IF(sales[quantity] > 2, "VIP", "High"), "Low")
\tcolumn if_plus_ten = IF(sales[amount] > 100, 1, 0) + 10
\tcolumn is_blank_if = ISBLANK(IF(sales[amount] > 100, sales[order_id], BLANK()))
\tcolumn switch_plus_ten = SWITCH(TRUE(), sales[amount] >= 100, 2, sales[amount] >= 50, 1, 0) + 10
\tmeasure div_plus_ten = DIVIDE(SUM(sales[amount]), SUM(sales[quantity]), 0) + 10
\tmeasure sum_plus_calc = SUM(sales[amount]) + CALCULATE(SUM(sales[amount]), KEEPFILTERS(sales[region] = "East"))
\tmeasure count_over_sum = COUNT(sales[order_id]) / SUM(sales[amount])
\tmeasure div_by_count = DIVIDE(SUM(sales[amount]), COUNT(sales[order_id]), 0)
\tmeasure nested_calc = CALCULATE(CALCULATE(SUM(sales[amount]), KEEPFILTERS(sales[region] = "East")), KEEPFILTERS(sales[amount] > 50))
\tpartition sales_part = m
\t\tmode: import
\t\tsource =
\t\t\tlet
\t\t\t\tSource = Parquet.Document(File.Contents("{sales_path}"))
\t\t\tin
\t\t\t\tSource
"""
    ir1 = parse_tmdl(tmdl, source_name="prec.tmdl")
    malloy_code = emit_malloy(ir1)

    sql = compile_malloy(
        malloy_code,
        query=(
            "sales -> { group_by: nested_tier if_plus_ten is_blank_if switch_plus_ten "
            "aggregate: div_plus_ten sum_plus_calc count_over_sum div_by_count nested_calc }"
        ),
    )
    assert "SELECT" in sql.upper()

    ir2 = parse_malloy(malloy_code, source_name="prec.malloy")
    assert ir2 == ir1
    assert emit_malloy(ir2) == malloy_code

    tmdl2 = emit_tmdl(ir2)
    ir3 = parse_tmdl(tmdl2, source_name="prec2.tmdl")
    assert ir3 == ir1


def test_divide_blank_denominator_evaluates_to_alternate_in_duckdb(tmp_path: Path) -> None:
    pq_path = tmp_path / "blanks.parquet"
    pl.DataFrame(
        {
            "grp": ["A", "B"],
            "num": [10.0, 20.0],
            "den": pl.Series([None, 4.0], dtype=pl.Float64),
        }
    ).write_parquet(pq_path)

    tmdl = f"""
table items
\tcolumn grp
\t\tdataType: string
\tcolumn num
\t\tdataType: double
\tcolumn den
\t\tdataType: double
\tcolumn row_div = DIVIDE(10, items[den], 0)
\tmeasure safe_ratio = DIVIDE(SUM(items[num]), SUM(items[den]), 0)
\tpartition items_part = m
\t\tmode: import
\t\tsource =
\t\t\tlet
\t\t\t\tSource = Parquet.Document(File.Contents("{pq_path}"))
\t\t\tin
\t\t\t\tSource
"""
    ir = parse_tmdl(tmdl, source_name="blanks.tmdl")
    malloy_code = emit_malloy(ir)
    assert "is null" in malloy_code
    assert parse_malloy(malloy_code) == ir

    sql = compile_malloy(
        malloy_code,
        query="items -> { group_by: grp row_div aggregate: safe_ratio }",
    )
    con = duckdb.connect()
    try:
        rows = {row[0]: (row[1], row[2]) for row in con.execute(sql).fetchall()}
    finally:
        con.close()
    assert rows["A"][0] == pytest.approx(0.0)
    assert rows["A"][1] == pytest.approx(0.0)
    assert rows["B"][0] == pytest.approx(2.5)
    assert rows["B"][1] == pytest.approx(5.0)

    # Literal DIVIDE(10, BLANK(), 0) emits the `is null` guard and roundtrips cleanly.
    lit_tmdl = "table t\n\tcolumn x\n\t\tdataType: double\n\tcolumn c = DIVIDE(10, BLANK(), 0)\n"
    lit_ir = parse_tmdl(lit_tmdl, source_name="lit.tmdl")
    lit_malloy = emit_malloy(lit_ir)
    assert "(pick 0 when (null = 0 or null is null) else (10 / null))" in lit_malloy
    assert parse_malloy(lit_malloy) == lit_ir


@pytest.mark.parametrize(
    "bad_clause",
    [
        "where: region = 'East'",
        "where: region is not null",
        "rename: old_col is new_col",
        "declare: extra is 1",
        "accept: amount",
        "except: region",
        "join_many : products on product_id = products.product_id",
    ],
)
def test_malloy_unsupported_clauses_after_measure_rejected(bad_clause: str) -> None:
    bad_malloy = f"""source: sales is duckdb.table('sales.parquet') extend {{
  measure:
    total is sum(amount)
  {bad_clause}
}}
"""
    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        parse_malloy(bad_malloy, source_name="bad.malloy")
    assert exc_info.value.diagnostic.code == "MALLOY_UNSUPPORTED_CLAUSE"


def test_compile_malloy_preserves_existing_model_file_and_handles_missing_cli(
    tmp_path: Path,
) -> None:
    _, sales_path = _build_parquet_fixtures(tmp_path)
    sentinel = "-- existing user model.malloy must not be touched\n"
    existing = tmp_path / "model.malloy"
    existing.write_text(sentinel, encoding="utf-8")

    malloy_src = f"""source: sales is duckdb.table('{sales_path}') extend {{
  measure:
    total_amount is sum(amount)
}}
"""
    sql = compile_malloy(
        malloy_src,
        query="sales -> { aggregate: total_amount }",
        workdir=tmp_path,
    )
    assert "SELECT" in sql.upper()
    assert existing.read_text(encoding="utf-8") == sentinel
    # Temp file cleaned up
    assert list(tmp_path.glob(".rosettabular_tmp_*.malloy")) == []

    with patch("subprocess.run", side_effect=FileNotFoundError("no such binary")):
        with pytest.raises(EmitError) as exc_info:
            compile_malloy(malloy_src)
    assert exc_info.value.diagnostic.code == "MALLOY_CLI_NOT_FOUND"


def test_malloy_reserved_keyword_columns_roundtrip_and_backtick_rejected(tmp_path: Path) -> None:
    pq_path = tmp_path / "kw.parquet"
    pl.DataFrame(
        {
            "true": [1, 2],
            "false": [3, 4],
            "null": [5, 6],
            "where": ["East", "West"],
            "source": [10.0, 20.0],
            "date": [100, 200],
        }
    ).write_parquet(pq_path)

    ir = SemanticIR(
        tables=(
            TableIR(
                name="kw_table",
                source_path=str(pq_path),
                columns=(
                    ColumnIR(name="true", data_type="int64"),
                    ColumnIR(name="false", data_type="int64"),
                    ColumnIR(name="null", data_type="int64"),
                    ColumnIR(name="where", data_type="string"),
                    ColumnIR(name="source", data_type="float64"),
                    ColumnIR(name="date", data_type="int64"),
                ),
                measures=(
                    MeasureIR(
                        name="sum_source",
                        expr=AggExpr(func="sum", column=ColumnExpr(column="source")),
                    ),
                    MeasureIR(
                        name="sum_true_where",
                        expr=FilteredExpr(
                            expr=AggExpr(func="sum", column=ColumnExpr(column="true")),
                            filters=(
                                SemanticBinaryExpr(
                                    op="eq",
                                    left=ColumnExpr(column="where"),
                                    right=SemanticLiteralExpr(value="East"),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
    )
    malloy_code = emit_malloy(ir)
    assert "`source`" in malloy_code
    assert "`true`" in malloy_code
    assert "`where`" in malloy_code
    assert parse_malloy(malloy_code) == ir
    sql = compile_malloy(
        malloy_code,
        query="kw_table -> { group_by: `false` `null` `date` aggregate: sum_source sum_true_where }",
    )
    assert "SELECT" in sql.upper()

    bad_ir = SemanticIR(
        tables=(
            TableIR(
                name="bad`name",
                source_path=str(pq_path),
            ),
        )
    )
    with pytest.raises(EmitError) as exc_info:
        emit_malloy(bad_ir)
    assert exc_info.value.diagnostic.code == "MALLOY_INVALID_IDENT"


def test_malloy_column_annotations_colon_and_malformed() -> None:
    ir = SemanticIR(
        tables=(
            TableIR(
                name="metrics",
                source_path="metrics.parquet",
                columns=(ColumnIR(name="Ratio 1:2", data_type="float64"),),
            ),
        )
    )
    malloy_code = emit_malloy(ir)
    assert "-- @column Ratio 1:2: float64" in malloy_code
    assert parse_malloy(malloy_code) == ir

    for bad_line in ["-- @column missing_type", "-- @column : int64", "-- @column a: int64 extra"]:
        with pytest.raises(ParseError) as exc_info:
            parse_malloy(f"{bad_line}\nsource: t is duckdb.table('t.parquet')\n")
        assert exc_info.value.diagnostic.code == "MALLOY_INVALID_COLUMN_ANNOTATION"


def test_multiline_string_literal_roundtrip_tmdl_and_malloy(tmp_path: Path) -> None:
    _, sales_path = _build_parquet_fixtures(tmp_path)
    ir = SemanticIR(
        tables=(
            TableIR(
                name="sales",
                source_path=str(sales_path),
                columns=(ColumnIR(name="amount", data_type="float64"),),
                dimensions=(
                    DimensionIR(
                        name="note",
                        expr=SemanticLiteralExpr(value="line1\n  line2\tTabbed"),
                    ),
                ),
            ),
        )
    )
    tmdl_code = emit_tmdl(ir)
    assert "```" in tmdl_code
    assert parse_tmdl(tmdl_code) == ir

    malloy_code = emit_malloy(ir)
    assert "\\n" in malloy_code
    assert "\\t" in malloy_code
    assert parse_malloy(malloy_code) == ir
    sql = compile_malloy(malloy_code, query="sales -> { group_by: note }")
    assert "SELECT" in sql.upper()


def test_scientific_notation_non_finite_and_huge_ints() -> None:
    assert parse_dax("1.5e3 + 2E-1", table_name="sales") == SemanticBinaryExpr(
        op="add",
        left=SemanticLiteralExpr(value=1500.0),
        right=SemanticLiteralExpr(value=0.2),
    )
    with pytest.raises(ParseError) as exc_dax_inf:
        parse_dax("1e400", table_name="sales")
    assert exc_dax_inf.value.diagnostic.code == "DAX_NON_FINITE_NUMBER"

    with pytest.raises(ParseError) as exc_dax_big:
        parse_dax("9" * 5000, table_name="sales")
    assert exc_dax_big.value.diagnostic.code == "DAX_INVALID_NUMBER"

    malloy_sci = """source: s is duckdb.table('s.parquet') extend {
  dimension:
    x is 1.5e3 + 2E-1
}
"""
    parsed_m = parse_malloy(malloy_sci)
    assert parsed_m.tables[0].dimensions[0].expr == SemanticBinaryExpr(
        op="add",
        left=SemanticLiteralExpr(value=1500.0),
        right=SemanticLiteralExpr(value=0.2),
    )

    with pytest.raises(ParseError) as exc_m_inf:
        parse_malloy(
            "source: s is duckdb.table('s.parquet') extend {\n  dimension:\n    x is 1e400\n}\n"
        )
    assert exc_m_inf.value.diagnostic.code == "MALLOY_NON_FINITE_NUMBER"

    with pytest.raises(ParseError) as exc_m_big:
        parse_malloy(
            f"source: s is duckdb.table('s.parquet') extend {{\n  dimension:\n    x is {'9' * 5000}\n}}\n"
        )
    assert exc_m_big.value.diagnostic.code == "MALLOY_INVALID_NUMBER"

    # Defensive emitter checks with model_construct bypassing Pydantic validator
    nan_lit = SemanticLiteralExpr.model_construct(kind="literal", value=float("nan"))
    with pytest.raises(EmitError) as exc_dax_emit:
        emit_dax(nan_lit, table_name="sales")
    assert exc_dax_emit.value.diagnostic.code == "DAX_NON_FINITE_FLOAT"

    bad_table = TableIR.model_construct(
        name="s",
        source_path="s.parquet",
        columns=(),
        primary_key=None,
        dimensions=(DimensionIR.model_construct(name="x", expr=nan_lit),),
        measures=(),
    )
    bad_ir = SemanticIR.model_construct(tables=(bad_table,), relationships=())
    with pytest.raises(EmitError) as exc_m_emit:
        emit_malloy(bad_ir)
    assert exc_m_emit.value.diagnostic.code == "MALLOY_NON_FINITE_FLOAT"


def test_dax_and_malloy_soundness_edge_cases() -> None:
    # DAX -- comments
    expr = parse_dax("SUM(sales[amount]) -- total sales\n+ 1", table_name="sales")
    assert expr == SemanticBinaryExpr(
        op="add",
        left=AggExpr(func="sum", column=ColumnExpr(column="amount")),
        right=SemanticLiteralExpr(value=1),
    )

    # COUNTROWS cross-table
    with pytest.raises(UnsupportedSemanticsError) as exc_cr:
        parse_dax("COUNTROWS(products)", table_name="sales")
    assert exc_cr.value.diagnostic.code == "DAX_CROSS_TABLE_COUNTROWS"

    # Cross-table AggExpr in DAX
    with pytest.raises(UnsupportedSemanticsError) as exc_agg:
        parse_dax("SUM(products[unit_cost])", table_name="sales")
    assert exc_agg.value.diagnostic.code == "DAX_CROSS_TABLE_AGG"

    # 0-arg CALCULATE
    with pytest.raises(UnsupportedSemanticsError) as exc_ctx:
        parse_dax("CALCULATE(SUM(sales[amount]))", table_name="sales")
    assert exc_ctx.value.diagnostic.code == "DAX_CONTEXT_TRANSITION"

    # = BLANK() / <> BLANK()
    for bad_blank in ["sales[region] = BLANK()", "BLANK() <> sales[region]"]:
        with pytest.raises(UnsupportedSemanticsError) as exc_blk:
            parse_dax(bad_blank, table_name="sales")
        assert exc_blk.value.diagnostic.code == "DAX_BLANK_COMPARISON"
        assert exc_blk.value.diagnostic.hint is not None

    # DAX scalar arity
    with pytest.raises(ParseError) as exc_arity1:
        parse_dax("UPPER(sales[region], 1)", table_name="sales")
    assert exc_arity1.value.diagnostic.code == "DAX_INVALID_ARITY"
    with pytest.raises(ParseError) as exc_arity2:
        parse_dax('CONCATENATE(sales[region], "a", "b")', table_name="sales")
    assert exc_arity2.value.diagnostic.code == "DAX_INVALID_ARITY"

    # 3-arg concat -> nested CONCATENATE in DAX emitter
    concat3 = SemanticFuncExpr(
        func="concat",
        args=(
            ColumnExpr(column="a"),
            SemanticLiteralExpr(value="-"),
            ColumnExpr(column="b"),
        ),
    )
    dax_concat = emit_dax(concat3, table_name="sales")
    assert dax_concat == 'CONCATENATE(CONCATENATE(sales[a], "-"), sales[b])'
    assert parse_dax(dax_concat, table_name="sales") == SemanticFuncExpr(
        func="concat",
        args=(
            SemanticFuncExpr(
                func="concat",
                args=(ColumnExpr(column="a"), SemanticLiteralExpr(value="-")),
            ),
            ColumnExpr(column="b"),
        ),
    )

    # Multi-column FilteredExpr rejected by DAX emitter
    multi_col_filter = FilteredExpr(
        expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
        filters=(
            SemanticBinaryExpr(
                op="gt",
                left=ColumnExpr(column="amount"),
                right=ColumnExpr(column="cost"),
            ),
        ),
    )
    with pytest.raises(EmitError) as exc_mcf:
        emit_dax(multi_col_filter, table_name="sales")
    assert exc_mcf.value.diagnostic.code == "DAX_EMIT_MULTI_COL_FILTER"

    # Malloy cross-table AggExpr rejected
    with pytest.raises(UnsupportedSemanticsError) as exc_m_xagg:
        parse_malloy(
            "source: sales is duckdb.table('s.parquet') extend {\n"
            "  measure:\n"
            "    bad is sum(products.unit_cost)\n"
            "}\n"
        )
    assert exc_m_xagg.value.diagnostic.code == "MALLOY_CROSS_TABLE_AGG"

    # Malloy count() { where: products.category is not null } does NOT collapse to AggExpr
    m_xcount = parse_malloy(
        "source: sales is duckdb.table('s.parquet') extend {\n"
        "  measure:\n"
        "    c is count() { where: products.category is not null }\n"
        "}\n"
    )
    assert isinstance(m_xcount.tables[0].measures[0].expr, FilteredExpr)

    # Malloy unclosed extend, duplicate source, empty primary_key, scalar arity
    with pytest.raises(ParseError) as exc_unclosed:
        parse_malloy("source: s is duckdb.table('s.parquet') extend {\n  primary_key: id\n")
    assert exc_unclosed.value.diagnostic.code == "MALLOY_UNCLOSED_BLOCK"

    with pytest.raises(ParseError) as exc_dup_src:
        parse_malloy(
            "source: s is duckdb.table('a.parquet')\nsource: s is duckdb.table('b.parquet')\n"
        )
    assert exc_dup_src.value.diagnostic.code == "MALLOY_DUPLICATE_SOURCE"

    with pytest.raises(ParseError) as exc_pk:
        parse_malloy(
            "source: s is duckdb.table('a.parquet') extend {\n  primary_key: -- comment\n}\n"
        )
    assert exc_pk.value.diagnostic.code == "MALLOY_INVALID_PRIMARY_KEY"

    with pytest.raises(ParseError) as exc_m_arity:
        parse_malloy(
            "source: s is duckdb.table('a.parquet') extend {\n  dimension:\n    x is concat(a)\n}\n"
        )
    assert exc_m_arity.value.diagnostic.code == "MALLOY_INVALID_ARITY"

    # Malloy emitter dangling relationship & duplicate join_one
    dangling_ir = SemanticIR(
        tables=(TableIR(name="sales", source_path="s.parquet"),),
        relationships=(
            RelationshipIR(
                from_table="sales",
                from_column="pid",
                to_table="missing_products",
                to_column="pid",
            ),
        ),
    )
    with pytest.raises(EmitError) as exc_dang:
        emit_malloy(dangling_ir)
    assert exc_dang.value.diagnostic.code == "MALLOY_DANGLING_RELATIONSHIP"

    dup_join_ir = SemanticIR(
        tables=(
            TableIR(name="sales", source_path="s.parquet"),
            TableIR(name="products", source_path="p.parquet"),
        ),
        relationships=(
            RelationshipIR(
                from_table="sales", from_column="pid1", to_table="products", to_column="pid"
            ),
            RelationshipIR(
                from_table="sales", from_column="pid2", to_table="products", to_column="pid"
            ),
        ),
    )
    with pytest.raises(EmitError) as exc_dupj:
        emit_malloy(dup_join_ir)
    assert exc_dupj.value.diagnostic.code == "MALLOY_DUPLICATE_JOIN"


def test_tmdl_soundness_edge_cases(tmp_path: Path) -> None:
    # Inactive relationship rejected
    inactive_tmdl = """
table sales
\tcolumn pid
\t\tdataType: int64
table products
\tcolumn pid
\t\tdataType: int64
relationship r1
\tfromColumn: sales.pid
\ttoColumn: products.pid
\tisActive: false
"""
    with pytest.raises(UnsupportedSemanticsError) as exc_inact:
        parse_tmdl(inactive_tmdl)
    assert exc_inact.value.diagnostic.code == "TMDL_INACTIVE_RELATIONSHIP"

    # Multi-line DAX after non-empty initial_rhs, isAvailableInMdx flag, calc col referencing calc col,
    # fromColumn-before-fromTable & dotted column name
    complex_tmdl = """
table sales
\tcolumn amount
\t\tdataType: double
\t\tisAvailableInMdx
\tcolumn 'a.b'
\t\tdataType: int64
\tcolumn base_calc = sales[amount] * 2
\t\tisAvailableInMdx
\tcolumn derived_calc = [base_calc] + 1
\tmeasure total = SUM(sales[amount]) +
\t\t10
\t\tisAvailableInMdx
\t\tformatString: #,##0

table products
\tcolumn 'p.id'
\t\tdataType: int64
\t\tisKey

relationship r_dotted
\tfromColumn: 'a.b'
\tfromTable: sales
\ttoColumn: 'p.id'
\ttoTable: products
"""
    parsed = parse_tmdl(complex_tmdl)
    sales_t = next(t for t in parsed.tables if t.name == "sales")
    derived_dim = next(d for d in sales_t.dimensions if d.name == "derived_calc")
    assert derived_dim.expr == SemanticBinaryExpr(
        op="add",
        left=ColumnExpr(column="base_calc", table=None),
        right=SemanticLiteralExpr(value=1),
    )
    total_m = next(m for m in sales_t.measures if m.name == "total")
    assert total_m.expr == SemanticBinaryExpr(
        op="add",
        left=AggExpr(func="sum", column=ColumnExpr(column="amount")),
        right=SemanticLiteralExpr(value=10),
    )
    assert parsed.relationships == (
        RelationshipIR(
            from_table="sales",
            from_column="a.b",
            to_table="products",
            to_column="p.id",
        ),
    )

    # AggExpr / MeasureRefExpr / FilteredExpr inside DimensionIR rejected
    for bad_dim_expr in [
        "SUM(sales[amount])",
        "[total_sales]",
        "CALCULATE(SUM(sales[amount]), KEEPFILTERS(sales[amount] > 0))",
    ]:
        bad_dim_tmdl = (
            "table sales\n"
            "\tcolumn amount\n"
            "\t\tdataType: double\n"
            "\tmeasure total_sales = SUM(sales[amount])\n"
            f"\tcolumn bad_dim = {bad_dim_expr}\n"
        )
        with pytest.raises(UnsupportedSemanticsError) as exc_dim:
            parse_tmdl(bad_dim_tmdl)
        assert exc_dim.value.diagnostic.code == "TMDL_AGG_IN_DIMENSION"

    # Fenced M partition stopping before partition properties
    fenced_m_tmdl = """
table sales
\tcolumn amount
\t\tdataType: double
\tpartition sales_p = m
\t\tsource = ```
\t\t\tlet
\t\t\t\tSource = Parquet.Document(File.Contents("data/sales.parquet"))
\t\t\tin
\t\t\t\tSource
\t\t\t```
\t\tmode: import
\t\tqueryGroup: Core
"""
    etl = parse_tmdl_partitions(fenced_m_tmdl)
    assert len(etl.pipelines) == 1
    assert etl.pipelines[0].name == "sales"

    # Unfenced M partition stopping at partition property (lineageTag / mode / queryGroup)
    unfenced_m_tmdl = """
table sales
\tcolumn amount
\t\tdataType: double
\tpartition sales_p = m
\t\tsource =
\t\t\tlet
\t\t\t\tSource = Parquet.Document(File.Contents("data/sales.parquet"))
\t\t\tin
\t\t\t\tSource
\t\tmode: import
\t\tlineageTag: abcd-1234
"""
    etl2 = parse_tmdl_partitions(unfenced_m_tmdl)
    assert len(etl2.pipelines) == 1

    # Unclosed triple-backtick fence
    with pytest.raises(ParseError) as exc_fence:
        parse_tmdl("table sales\n\tmeasure m = ```\n\t\tSUM(sales[amount])\n")
    assert exc_fence.value.diagnostic.code == "TMDL_UNTERMINATED_FENCE"

    # Duplicate table in single file and across dir
    with pytest.raises(ParseError) as exc_dup:
        parse_tmdl("table sales\n\tcolumn a\n\t\tdataType: int64\ntable sales\n")
    assert exc_dup.value.diagnostic.code == "TMDL_DUPLICATE_TABLE"

    tdir = tmp_path / "tmdl_dup"
    tdir.mkdir()
    (tdir / "a.tmdl").write_text("table sales\n\tcolumn a\n\t\tdataType: int64\n", encoding="utf-8")
    (tdir / "b.tmdl").write_text("table sales\n\tcolumn b\n\t\tdataType: int64\n", encoding="utf-8")
    with pytest.raises(ParseError) as exc_dup_dir:
        parse_tmdl_dir(tdir)
    assert exc_dup_dir.value.diagnostic.code == "TMDL_DUPLICATE_TABLE"

    # calculationGroup, tablePermission, calculated partition rejected
    with pytest.raises(UnsupportedSemanticsError) as exc_cg:
        parse_tmdl("table cg\n\tcalculationGroup\n\t\tprecedence: 1\n")
    assert exc_cg.value.diagnostic.code == "TMDL_UNSUPPORTED_CALCULATION_GROUP"

    with pytest.raises(UnsupportedSemanticsError) as exc_tp:
        parse_tmdl("table sales\n\ttablePermission sales = true\n")
    assert exc_tp.value.diagnostic.code == "TMDL_UNSUPPORTED_TABLE_PERMISSION"

    with pytest.raises(UnsupportedSemanticsError) as exc_cp:
        parse_tmdl("table sales\n\tpartition p = calculated\n\t\tsource = sales\n")
    assert exc_cp.value.diagnostic.code == "TMDL_UNSUPPORTED_CALCULATED_PARTITION"


def test_emit_dax_self_table_in_row_context_omits_related() -> None:
    assert (
        emit_dax(
            ColumnExpr(table="sales", column="amount"),
            table_name="sales",
            in_row_context=True,
        )
        == "sales[amount]"
    )
    assert (
        emit_dax(
            ColumnExpr(table="products", column="category"),
            table_name="sales",
            in_row_context=True,
        )
        == "RELATED(products[category])"
    )
