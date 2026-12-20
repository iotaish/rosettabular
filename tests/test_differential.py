"""Phase 4 differential and CLI end-to-end tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import duckdb
import polars as pl
import pytest
from typer.testing import CliRunner

from rosettabular.cli import app
from rosettabular.emitters import compile_malloy, emit_malloy, emit_polars
from rosettabular.io import excel_to_parquet
from rosettabular.parsers import parse_m, parse_tmdl

FIXTURES_DIR = Path(__file__).parent / "fixtures"
runner = CliRunner()


def _prepare_parquets(tmp_path: Path) -> tuple[Path, Path]:
    products_pq = excel_to_parquet(
        FIXTURES_DIR / "products.xlsx",
        tmp_path / "products.parquet",
        sheet="Products",
        schema={
            "product_id": "int64",
            "product_name": "string",
            "category": "string",
            "unit_cost": "float64",
        },
    )
    sales_pq = excel_to_parquet(
        FIXTURES_DIR / "sales.xlsx",
        tmp_path / "sales.parquet",
        sheet="Sales",
        schema={
            "order_id": "int64",
            "product_id": "int64",
            "region": "string",
            "quantity": "int64",
            "unit_price": "float64",
            "amount": "float64",
        },
    )
    return products_pq, sales_pq


def _duckdb_rows(sql: str) -> list[dict[str, object]]:
    con = duckdb.connect()
    try:
        cur = con.execute(sql)
        assert cur.description is not None
        cols = [str(desc[0]) for desc in cur.description]
        raw_rows = cur.fetchall()
        return [dict(zip(cols, row, strict=True)) for row in raw_rows]
    finally:
        con.close()


def _assert_rows_match(
    actual: list[dict[str, object]],
    expected: list[dict[str, object]],
    key_cols: tuple[str, ...],
) -> None:
    assert len(actual) == len(expected)
    sort_key = lambda r: tuple(str(r[k]) for k in key_cols)  # noqa: E731
    actual_sorted = sorted(actual, key=sort_key)
    expected_sorted = sorted(expected, key=sort_key)
    for act_row, exp_row in zip(actual_sorted, expected_sorted, strict=True):
        assert set(act_row.keys()) == set(exp_row.keys())
        for col, exp_val in exp_row.items():
            act_val = act_row[col]
            if exp_val is None:
                assert act_val is None, f"Column '{col}': expected None, got {act_val!r}"
            elif isinstance(exp_val, float) or isinstance(act_val, float):
                assert isinstance(act_val, (int, float))
                assert isinstance(exp_val, (int, float))
                assert float(act_val) == pytest.approx(float(exp_val), abs=1e-9), (
                    f"Column '{col}' mismatch for key {[exp_row[k] for k in key_cols]}: "
                    f"actual={act_val!r}, expected={exp_val!r}"
                )
            else:
                assert act_val == exp_val, (
                    f"Column '{col}': actual={act_val!r}, expected={exp_val!r}"
                )


def test_differential_etl_m_to_polars_vs_duckdb(tmp_path: Path) -> None:
    products_pq, sales_pq = _prepare_parquets(tmp_path)
    m_source = (
        (FIXTURES_DIR / "etl_pipeline.m")
        .read_text(encoding="utf-8")
        .replace("tests/fixtures/products.parquet", str(products_pq))
        .replace("tests/fixtures/sales.parquet", str(sales_pq))
    )

    etl_ir = parse_m(m_source, source_name="etl_pipeline.m")
    polars_code = emit_polars(etl_ir)
    ast.parse(polars_code)

    ns: dict[str, object] = {}
    exec(compile(polars_code, "<etl_emitted>", "exec"), ns)
    lazy_result = ns["sales_summary"]
    assert isinstance(lazy_result, pl.LazyFrame)
    polars_df = lazy_result.collect()
    polars_rows: list[dict[str, object]] = polars_df.to_dicts()

    duck_sql = f"""
SELECT
    p.category,
    CASE WHEN s.amount >= 100 THEN 'High' ELSE 'Low' END AS tier,
    SUM(s.amount) AS total_amount,
    AVG(s.amount) AS avg_amount,
    COUNT(*) AS row_count,
    COUNT(s.order_id) AS non_null_orders,
    COUNT(DISTINCT s.product_id) AS distinct_products
FROM '{sales_pq}' AS s
INNER JOIN '{products_pq}' AS p
    ON s.product_id = p.product_id
WHERE s.quantity > 0 AND s.region IS NOT NULL
GROUP BY p.category, tier
ORDER BY p.category ASC, tier ASC
"""
    duck_rows = _duckdb_rows(duck_sql)
    assert polars_df.columns == list(duck_rows[0].keys())
    _assert_rows_match(polars_rows, duck_rows, ("category", "tier"))


def test_differential_semantic_malloy_duckdb_vs_polars(tmp_path: Path) -> None:
    products_pq, sales_pq = _prepare_parquets(tmp_path)
    tmdl_source = (
        (FIXTURES_DIR / "semantic_model.tmdl")
        .read_text(encoding="utf-8")
        .replace("tests/fixtures/products.parquet", str(products_pq))
        .replace("tests/fixtures/sales.parquet", str(sales_pq))
    )

    sem_ir = parse_tmdl(tmdl_source, source_name="semantic_model.tmdl")
    malloy_code = emit_malloy(sem_ir)

    query = (
        "sales -> { "
        "group_by: products.category, tier "
        "aggregate: "
        "total_amount avg_amount min_amount max_amount order_count "
        "distinct_products avg_unit_revenue avg_unit_revenue_zero "
        "east_sales east_books_sales east_order_count net_plus_tax "
        "}"
    )
    compiled_sql = compile_malloy(malloy_code, query=query, workdir=tmp_path)
    malloy_rows = _duckdb_rows(compiled_sql)

    sales_df = pl.read_parquet(sales_pq)
    products_df = pl.read_parquet(products_pq)
    joined = sales_df.join(products_df, on="product_id", how="left").with_columns(
        pl.when(pl.col("amount") >= 100).then(pl.lit("High")).otherwise(pl.lit("Low")).alias("tier")
    )

    polars_df = (
        joined.group_by(["category", "tier"])
        .agg(
            [
                pl.col("amount").sum().alias("total_amount"),
                pl.col("amount").mean().alias("avg_amount"),
                pl.col("amount").min().alias("min_amount"),
                pl.col("amount").max().alias("max_amount"),
                pl.col("order_id").count().alias("order_count"),
                pl.col("product_id").n_unique().alias("distinct_products"),
                pl.col("quantity").sum().alias("_sum_qty"),
                pl.col("amount").filter(pl.col("region") == "East").sum().alias("east_sales"),
                pl.col("amount")
                .filter((pl.col("region") == "East") & (pl.col("category") == "Books"))
                .sum()
                .alias("east_books_sales"),
                pl.col("order_id")
                .filter(pl.col("region") == "East")
                .count()
                .alias("east_order_count"),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("_sum_qty") == 0)
                .then(pl.lit(None))
                .otherwise(pl.col("total_amount") / pl.col("_sum_qty"))
                .alias("avg_unit_revenue"),
                pl.when(pl.col("_sum_qty") == 0)
                .then(pl.lit(0.0))
                .otherwise(pl.col("total_amount") / pl.col("_sum_qty"))
                .alias("avg_unit_revenue_zero"),
                (pl.col("total_amount") * 1.1).alias("net_plus_tax"),
            ]
        )
        .drop("_sum_qty")
    )
    polars_rows: list[dict[str, object]] = polars_df.to_dicts()

    _assert_rows_match(malloy_rows, polars_rows, ("category", "tier"))


def test_cli_end_to_end(tmp_path: Path) -> None:
    # excel-to-parquet
    products_pq = tmp_path / "products.parquet"
    sales_pq = tmp_path / "sales.parquet"
    r_p = runner.invoke(
        app,
        [
            "excel-to-parquet",
            str(FIXTURES_DIR / "products.xlsx"),
            str(products_pq),
            "--sheet",
            "Products",
            "--schema",
            "product_id:int64,unit_cost:float64",
        ],
    )
    assert r_p.exit_code == 0, r_p.output
    assert products_pq.exists()

    r_s = runner.invoke(
        app,
        [
            "excel-to-parquet",
            str(FIXTURES_DIR / "sales.xlsx"),
            str(sales_pq),
            "--sheet",
            "Sales",
        ],
    )
    assert r_s.exit_code == 0, r_s.output
    assert sales_pq.exists()

    # transpile m -> polars + validate polars
    polars_out = tmp_path / "pipeline.py"
    r_etl = runner.invoke(
        app,
        [
            "transpile",
            "--from",
            "m",
            "--to",
            "polars",
            "--input",
            str(FIXTURES_DIR / "etl_pipeline.m"),
            "--output",
            str(polars_out),
        ],
    )
    assert r_etl.exit_code == 0, r_etl.output
    r_val_pl = runner.invoke(
        app,
        ["validate", "--format", "polars", "--input", str(polars_out)],
    )
    assert r_val_pl.exit_code == 0, r_val_pl.output

    # transpile tmdl -> malloy + validate malloy
    tmdl_in = tmp_path / "model.tmdl"
    tmdl_in.write_text(
        (FIXTURES_DIR / "semantic_model.tmdl")
        .read_text(encoding="utf-8")
        .replace("tests/fixtures/products.parquet", str(products_pq))
        .replace("tests/fixtures/sales.parquet", str(sales_pq)),
        encoding="utf-8",
    )
    malloy_out = tmp_path / "model.malloy"
    r_sem = runner.invoke(
        app,
        [
            "transpile",
            "--from",
            "tmdl",
            "--to",
            "malloy",
            "--input",
            str(tmdl_in),
            "--output",
            str(malloy_out),
        ],
    )
    assert r_sem.exit_code == 0, r_sem.output
    r_val_ml = runner.invoke(
        app,
        ["validate", "--format", "malloy", "--input", str(malloy_out)],
    )
    assert r_val_ml.exit_code == 0, r_val_ml.output

    # inspect-ir returns valid ProjectIR JSON
    r_ir = runner.invoke(
        app,
        ["inspect-ir", "--from", "tmdl", "--input", str(tmdl_in)],
    )
    assert r_ir.exit_code == 0, r_ir.output
    payload = json.loads(r_ir.output)
    assert "etl" in payload and "semantic" in payload
    assert len(payload["semantic"]["tables"]) == 2

    # cross-track error exits non-zero
    r_cross = runner.invoke(
        app,
        [
            "transpile",
            "--from",
            "m",
            "--to",
            "malloy",
            "--input",
            str(FIXTURES_DIR / "etl_pipeline.m"),
        ],
    )
    assert r_cross.exit_code != 0

    # forbidden DAX exits non-zero with diagnostic code
    bad_tmdl = tmp_path / "bad.tmdl"
    bad_tmdl.write_text(
        "table sales\n\tcolumn amount\n\t\tdataType: double\n\tmeasure x = CALCULATE(SUM(sales[amount]), ALL(sales))\n",
        encoding="utf-8",
    )
    r_bad = runner.invoke(
        app,
        ["transpile", "--from", "tmdl", "--to", "malloy", "--input", str(bad_tmdl)],
    )
    assert r_bad.exit_code != 0
    assert "DAX_UNSUPPORTED_ALL" in r_bad.output


def test_differential_semantic_switch_isblank_string_date(tmp_path: Path) -> None:
    import datetime as dt

    sales_pq = tmp_path / "sales_v3.parquet"
    sales_df = pl.DataFrame(
        {
            "order_id": [1, None, 3, 4],
            "region": [" east ", "west", "EAST", "West"],
            "order_date": [
                dt.date(2025, 11, 1),
                dt.date(2026, 2, 10),
                dt.date(2026, 3, 5),
                dt.date(2025, 12, 20),
            ],
            "amount": [150.0, 60.0, 20.0, 120.0],
        }
    )
    sales_df.write_parquet(sales_pq)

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
\tcolumn is_missing = ISBLANK(sales[order_id])
\tcolumn reg_norm = UPPER(TRIM(sales[region]))
\tcolumn yr = YEAR(sales[order_date])
\tmeasure total_amount = SUM(sales[amount])
\tmeasure order_count = COUNT(sales[order_id])
\tpartition sales_part = m
\t\tmode: import
\t\tsource =
\t\t\tlet
\t\t\t\tSource = Parquet.Document(File.Contents("{sales_pq}"))
\t\t\tin
\t\t\t\tSource
"""
    sem_ir = parse_tmdl(tmdl_source, source_name="v3.tmdl")
    malloy_code = emit_malloy(sem_ir)
    sql = compile_malloy(
        malloy_code,
        query="sales -> { group_by: bucket is_missing reg_norm yr aggregate: total_amount order_count }",
        workdir=tmp_path,
    )
    malloy_rows = _duckdb_rows(sql)

    polars_df = (
        sales_df.with_columns(
            [
                pl.when(pl.col("amount") >= 100)
                .then(pl.lit("High"))
                .when(pl.col("amount") >= 50)
                .then(pl.lit("Mid"))
                .otherwise(pl.lit("Low"))
                .alias("bucket"),
                pl.col("order_id").is_null().alias("is_missing"),
                pl.col("region").str.strip_chars().str.to_uppercase().alias("reg_norm"),
                pl.col("order_date").dt.year().cast(pl.Int64).alias("yr"),
            ]
        )
        .group_by(["bucket", "is_missing", "reg_norm", "yr"])
        .agg(
            [
                pl.col("amount").sum().alias("total_amount"),
                pl.col("order_id").count().alias("order_count"),
            ]
        )
    )
    _assert_rows_match(
        malloy_rows, polars_df.to_dicts(), ("bucket", "is_missing", "reg_norm", "yr")
    )
