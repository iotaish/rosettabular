"""Phase 1 tests: Canonical IR models, diagnostics, and excel_to_parquet."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import openpyxl
import polars as pl
import pytest

from rosettabular.io import excel_to_parquet
from rosettabular.ir import (
    AddColumnStep,
    AggExpr,
    BinaryExpr,
    ColumnExpr,
    ColumnIR,
    DimensionIR,
    DivideExpr,
    EtlIR,
    EtlPipeline,
    FilteredExpr,
    LiteralExpr,
    MeasureIR,
    ProjectIR,
    RelationshipIR,
    RosettabularError,
    SemanticIR,
    SemanticLiteralExpr,
    SourceStep,
    TableIR,
    make_diagnostic,
)


def test_literal_bool_vs_int_distinction() -> None:
    int_lit = LiteralExpr(value=1)
    bool_lit = LiteralExpr(value=True)
    assert type(int_lit.value) is int
    assert type(bool_lit.value) is bool
    assert int_lit != bool_lit

    sem_int = SemanticLiteralExpr(value=0)
    sem_bool = SemanticLiteralExpr(value=False)
    assert type(sem_int.value) is int
    assert type(sem_bool.value) is bool
    assert sem_int != sem_bool


def test_project_ir_json_roundtrip_and_normalization() -> None:
    etl = EtlIR(
        pipelines=(
            EtlPipeline(
                name="sales",
                steps=(
                    SourceStep(op="source", format="parquet", path="sales.parquet"),
                    AddColumnStep(
                        op="add_column",
                        name="total",
                        expr=BinaryExpr(
                            op="mul",
                            left=LiteralExpr(value=2),
                            right=LiteralExpr(value=3.5),
                        ),
                    ),
                ),
            ),
        )
    )
    sales_table = TableIR(
        name="sales",
        source_path="sales.parquet",
        columns=(ColumnIR(name="amount", data_type="float64"),),
        dimensions=(DimensionIR(name="flag", expr=SemanticLiteralExpr(value=True)),),
        measures=(
            MeasureIR(
                name="filtered_sales",
                expr=FilteredExpr(
                    expr=DivideExpr(
                        numerator=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                        denominator=SemanticLiteralExpr(value=1),
                    ),
                    filters=(SemanticLiteralExpr(value=True),),
                ),
            ),
        ),
    )
    products_table = TableIR(
        name="products",
        source_path="products.parquet",
        columns=(ColumnIR(name="product_id", data_type="int64"),),
        primary_key="product_id",
    )
    sem_a = SemanticIR(
        tables=(sales_table, products_table),
        relationships=(
            RelationshipIR(
                from_table="sales",
                from_column="product_id",
                to_table="products",
                to_column="product_id",
            ),
        ),
    )
    sem_b = SemanticIR(
        tables=(products_table, sales_table),
        relationships=(
            RelationshipIR(
                from_table="sales",
                from_column="product_id",
                to_table="products",
                to_column="product_id",
            ),
        ),
    )
    assert sem_a == sem_b
    assert [t.name for t in sem_a.tables] == ["products", "sales"]

    project = ProjectIR(
        name="demo",
        etl=etl,
        semantic=sem_a,
        diagnostics=(make_diagnostic("INFO_TEST", "ok", severity="info", line=1, column=2),),
    )
    raw = project.model_dump_json()
    restored = ProjectIR.model_validate_json(raw)
    assert restored == project


def test_excel_to_parquet_inference_and_explicit_schema(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "sample.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Orders"
    ws.append(["order_id", "amount", "paid", "order_date", "note"])
    ws.append([1, 10.5, True, dt.date(2026, 1, 10), "ok"])
    ws.append([2, 20.0, False, dt.date(2026, 1, 11), None])
    wb.save(xlsx_path)

    inferred_pq = excel_to_parquet(xlsx_path, tmp_path / "out" / "inferred.parquet", sheet="Orders")
    df_inf = pl.read_parquet(inferred_pq)
    assert dict(df_inf.schema) == {
        "order_id": pl.Int64,
        "amount": pl.Float64,
        "paid": pl.Boolean,
        # openpyxl reads Excel date cells back as midnight datetime objects.
        "order_date": pl.Datetime,
        "note": pl.String,
    }
    assert df_inf.height == 2
    assert df_inf["order_id"].to_list() == [1, 2]

    explicit_pq = excel_to_parquet(
        xlsx_path,
        tmp_path / "out" / "explicit.parquet",
        sheet=0,
        schema={
            "order_id": "string",
            "amount": "decimal",
            "paid": "bool",
            "order_date": "date",
            "note": "string",
        },
    )
    df_exp = pl.read_parquet(explicit_pq)
    assert df_exp.schema["order_id"] == pl.String
    assert df_exp.schema["amount"] == pl.Decimal(18, 4)
    assert df_exp.schema["paid"] == pl.Boolean
    assert df_exp.schema["order_date"] == pl.Date
    assert df_exp["order_id"].to_list() == ["1", "2"]


def test_excel_to_parquet_diagnostics(tmp_path: Path) -> None:
    with pytest.raises(RosettabularError) as missing_exc:
        excel_to_parquet(tmp_path / "nope.xlsx", tmp_path / "out.parquet")
    assert missing_exc.value.diagnostic.code == "IO_FILE_NOT_FOUND"
    assert missing_exc.value.diagnostic.span is not None

    xlsx_path = tmp_path / "bad.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Data"
    ws.append(["id", "id"])
    ws.append([1, 2])
    wb.save(xlsx_path)

    with pytest.raises(RosettabularError) as dup_exc:
        excel_to_parquet(xlsx_path, tmp_path / "dup.parquet")
    assert dup_exc.value.diagnostic.code == "IO_DUPLICATE_HEADER"
    assert dup_exc.value.diagnostic.span is not None
    assert dup_exc.value.diagnostic.span.line == 1
    assert dup_exc.value.diagnostic.span.column == 2

    with pytest.raises(RosettabularError) as sheet_exc:
        excel_to_parquet(xlsx_path, tmp_path / "sheet.parquet", sheet="Unknown")
    assert sheet_exc.value.diagnostic.code == "IO_SHEET_NOT_FOUND"

    conv_path = tmp_path / "conv.xlsx"
    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    assert ws2 is not None
    ws2.append(["num"])
    ws2.append(["not_an_int"])
    wb2.save(conv_path)

    with pytest.raises(RosettabularError) as conv_exc:
        excel_to_parquet(conv_path, tmp_path / "conv.parquet", schema={"num": "int64"})
    assert conv_exc.value.diagnostic.code == "IO_TYPE_CONVERSION_ERROR"
    assert conv_exc.value.diagnostic.span is not None
    assert conv_exc.value.diagnostic.span.line == 2
    assert conv_exc.value.diagnostic.span.column == 1


def test_excel_to_parquet_mixed_date_datetime_and_numeric_sheet_name(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "dates_and_numeric_sheet.xlsx"
    wb = openpyxl.Workbook()
    ws0 = wb.active
    assert ws0 is not None
    ws0.title = "First"
    ws0.append(["id"])
    ws0.append([99])

    ws_num = wb.create_sheet(title="2024")
    ws_num.append(["id", "ts"])
    ws_num.append([1, dt.date(2024, 5, 1)])
    ws_num.append([2, dt.datetime(2024, 5, 2, 14, 30, 15)])
    wb.save(xlsx_path)
    wb.close()

    # Numeric sheet name "2024" must be resolved by name, not treated as index 2024.
    pq_2024 = excel_to_parquet(xlsx_path, tmp_path / "out_2024.parquet", sheet="2024")
    df_2024 = pl.read_parquet(pq_2024)
    assert df_2024.schema["ts"] == pl.Datetime
    assert df_2024["ts"].to_list() == [
        dt.datetime(2024, 5, 1, 0, 0, 0),
        dt.datetime(2024, 5, 2, 14, 30, 15),
    ]

    # Numeric string "0" still falls back to index 0 when no sheet is named "0".
    pq_first = excel_to_parquet(xlsx_path, tmp_path / "out_first.parquet", sheet="0")
    df_first = pl.read_parquet(pq_first)
    assert df_first["id"].to_list() == [99]

    # Corrupt workbook raises ParseError("EXCEL_READ_ERROR").
    bad_xlsx = tmp_path / "corrupt.xlsx"
    bad_xlsx.write_bytes(b"not a zip archive")
    with pytest.raises(RosettabularError) as bad_exc:
        excel_to_parquet(bad_xlsx, tmp_path / "bad.parquet")
    assert bad_exc.value.diagnostic.code == "EXCEL_READ_ERROR"
