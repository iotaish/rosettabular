"""Unit tests for the Excel structured-reference formula parser and emitter (v0.5)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import openpyxl
import polars as pl
import pytest
from openpyxl.worksheet.table import Table, TableStyleInfo

from rosettabular.emitters.excel_formula_emitter import (
    emit_excel_aggregate_formula,
    emit_excel_row_formula,
)
from rosettabular.ir import (
    AddColumnStep,
    AggExpr,
    BinaryExpr,
    BinaryOp,
    ColumnExpr,
    ColumnIR,
    ColumnRefExpr,
    DataType,
    Diagnostic,
    DivideExpr,
    EtlIR,
    EtlPipeline,
    FilteredExpr,
    IfExpr,
    LiteralExpr,
    MeasureIR,
    MeasureRefExpr,
    ParseError,
    ProjectIR,
    SemanticBinaryExpr,
    SemanticIfExpr,
    SemanticIR,
    SemanticLiteralExpr,
    SemanticUnaryExpr,
    SourceStep,
    TableIR,
    UnsupportedSemanticsError,
)
from rosettabular.parsers.dax_parser import parse_dax
from rosettabular.parsers.excel_formula_parser import (
    parse_excel_aggregate_formula,
    parse_excel_row_formula,
)
from rosettabular.projects import (
    ProjectBundle,
    read_excel_project,
    write_excel_project,
)


def test_parse_aggregate_simple_aggs() -> None:
    expr = parse_excel_aggregate_formula("=SUM(sales[amount])", table_name="sales")
    assert expr == AggExpr(func="sum", column=ColumnExpr(column="amount"))

    expr = parse_excel_aggregate_formula("=AVERAGE(sales[amount])", table_name="sales")
    assert expr == AggExpr(func="avg", column=ColumnExpr(column="amount"))

    # COUNT and COUNTA share the IR non-null count representation.
    assert parse_excel_aggregate_formula("=COUNT(sales[order_id])", table_name="sales") == (
        AggExpr(func="count", column=ColumnExpr(column="order_id"))
    )
    assert parse_excel_aggregate_formula("=COUNTA(sales[region])", table_name="sales") == (
        AggExpr(func="count", column=ColumnExpr(column="region"))
    )

    # Cross-table references keep the table qualifier.
    expr = parse_excel_aggregate_formula("=SUM(products[unit_cost])", table_name="sales")
    assert expr == AggExpr(func="sum", column=ColumnExpr(column="unit_cost", table="products"))


def test_parse_aggregate_sumifs_countifs() -> None:
    expr = parse_excel_aggregate_formula(
        '=SUMIFS(sales[amount], sales[region], "East")', table_name="sales"
    )
    assert expr == FilteredExpr(
        expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
        filters=(
            SemanticBinaryExpr(
                op="eq",
                left=ColumnExpr(column="region"),
                right=SemanticLiteralExpr(value="East"),
            ),
        ),
    )

    expr = parse_excel_aggregate_formula(
        '=COUNTIFS(sales[region], "East", sales[amount], ">=100")', table_name="sales"
    )
    assert expr == FilteredExpr(
        expr=AggExpr(func="count", column=None),
        filters=(
            SemanticBinaryExpr(
                op="eq",
                left=ColumnExpr(column="region"),
                right=SemanticLiteralExpr(value="East"),
            ),
            SemanticBinaryExpr(
                op="ge",
                left=ColumnExpr(column="amount"),
                right=SemanticLiteralExpr(value=100),
            ),
        ),
    )


def test_parse_aggregate_if_and_arithmetic() -> None:
    expr = parse_excel_aggregate_formula(
        '=IF(SUM(sales[amount])>=100, "High", "Low")', table_name="sales"
    )
    assert expr == SemanticIfExpr(
        condition=SemanticBinaryExpr(
            op="ge",
            left=AggExpr(func="sum", column=ColumnExpr(column="amount")),
            right=SemanticLiteralExpr(value=100),
        ),
        then_expr=SemanticLiteralExpr(value="High"),
        else_expr=SemanticLiteralExpr(value="Low"),
    )

    expr = parse_excel_aggregate_formula(
        "=SUM(sales[amount])/SUM(sales[quantity])", table_name="sales"
    )
    assert expr == SemanticBinaryExpr(
        op="div",
        left=AggExpr(func="sum", column=ColumnExpr(column="amount")),
        right=AggExpr(func="sum", column=ColumnExpr(column="quantity")),
    )

    # IF without an else branch defaults to FALSE (Excel semantics).
    expr = parse_excel_aggregate_formula("=IF(SUM(sales[amount])>0, 1)", table_name="sales")
    assert isinstance(expr, SemanticIfExpr)
    assert expr.else_expr == SemanticLiteralExpr(value=False)


def test_parse_row_formula_this_row_forms() -> None:
    expected = IfExpr(
        condition=BinaryExpr(
            op="ge",
            left=ColumnRefExpr(name="amount"),
            right=LiteralExpr(value=100),
        ),
        then_expr=LiteralExpr(value="High"),
        else_expr=LiteralExpr(value="Low"),
    )
    assert (
        parse_excel_row_formula(
            '=IF([@amount]>=100,"High","Low")',
            table_name="sales",
            known_columns={"amount"},
        )
        == expected
    )
    assert (
        parse_excel_row_formula(
            '=IF(sales[@amount]>=100,"High","Low")',
            table_name="sales",
            known_columns={"amount"},
        )
        == expected
    )
    assert (
        parse_excel_row_formula(
            '=IF(sales[[#This Row],[amount]]>=100,"High","Low")',
            table_name="sales",
            known_columns={"amount"},
        )
        == expected
    )


def test_parse_row_formula_arithmetic() -> None:
    expr = parse_excel_row_formula("=[@amount]*1.1+5", table_name="sales", known_columns={"amount"})
    assert expr == BinaryExpr(
        op="add",
        left=BinaryExpr(op="mul", left=ColumnRefExpr(name="amount"), right=LiteralExpr(value=1.1)),
        right=LiteralExpr(value=5),
    )


def test_parse_errors_carry_cell_address() -> None:
    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        parse_excel_aggregate_formula(
            "=VLOOKUP(C2, sales, 2)", table_name="sales", source_name="Summary!C2"
        )
    assert exc_info.value.diagnostic.code == "EXCEL_FORMULA_UNSUPPORTED_FUNCTION"
    assert exc_info.value.diagnostic.span is not None
    assert exc_info.value.diagnostic.span.source == "Summary!C2"

    # A1-style references are outside the safe subset.
    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        parse_excel_row_formula("=A2*2", table_name="sales", source_name="sales!F2")
    assert exc_info.value.diagnostic.code == "EXCEL_FORMULA_UNSUPPORTED_IDENT"
    assert exc_info.value.diagnostic.span is not None
    assert exc_info.value.diagnostic.span.source == "sales!F2"

    # This-row references are invalid in aggregate context.
    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        parse_excel_aggregate_formula("=SUM(sales[@amount])", table_name="sales")
    assert exc_info.value.diagnostic.code == "EXCEL_FORMULA_THIS_ROW_OUT_OF_CONTEXT"

    # Whole-column references are invalid in row context.
    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        parse_excel_row_formula("=SUM(sales[amount])", table_name="sales")
    assert exc_info.value.diagnostic.code == "EXCEL_FORMULA_UNSUPPORTED_FUNCTION"

    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        parse_excel_row_formula("=[@amount]+sales[amount]", table_name="sales")
    assert exc_info.value.diagnostic.code == "EXCEL_FORMULA_FULL_COLUMN_IN_ROW"

    # Bare column references in scalar aggregate context (implicit intersection).
    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        parse_excel_aggregate_formula("=sales[amount]*2", table_name="sales")
    assert exc_info.value.diagnostic.code == "EXCEL_FORMULA_IMPLICIT_INTERSECTION"

    # Unsupported item specifiers.
    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        parse_excel_row_formula("=sales[[#All],[amount]]", table_name="sales")
    assert exc_info.value.diagnostic.code == "EXCEL_FORMULA_UNSUPPORTED_ITEM"


def test_emit_aggregate_exact_strings() -> None:
    assert (
        emit_excel_aggregate_formula(
            AggExpr(func="sum", column=ColumnExpr(column="amount")), table_name="sales"
        )
        == "=SUM(sales[amount])"
    )

    # COUNT for numeric-typed columns, COUNTA otherwise.
    assert (
        emit_excel_aggregate_formula(
            AggExpr(func="count", column=ColumnExpr(column="order_id")),
            table_name="sales",
            column_types={"order_id": "int64"},
        )
        == "=COUNT(sales[order_id])"
    )
    assert (
        emit_excel_aggregate_formula(
            AggExpr(func="count", column=ColumnExpr(column="region")),
            table_name="sales",
            column_types={"region": "string"},
        )
        == "=COUNTA(sales[region])"
    )

    assert (
        emit_excel_aggregate_formula(
            FilteredExpr(
                expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                filters=(
                    SemanticBinaryExpr(
                        op="eq",
                        left=ColumnExpr(column="region"),
                        right=SemanticLiteralExpr(value="East"),
                    ),
                ),
            ),
            table_name="sales",
        )
        == '=SUMIFS(sales[amount], sales[region], "East")'
    )

    assert (
        emit_excel_aggregate_formula(
            FilteredExpr(
                expr=AggExpr(func="count", column=None),
                filters=(
                    SemanticBinaryExpr(
                        op="ge",
                        left=ColumnExpr(column="amount"),
                        right=SemanticLiteralExpr(value=100),
                    ),
                ),
            ),
            table_name="sales",
        )
        == '=COUNTIFS(sales[amount], ">=100")'
    )


def test_emit_row_exact_strings() -> None:
    expr = IfExpr(
        condition=BinaryExpr(
            op="ge", left=ColumnRefExpr(name="amount"), right=LiteralExpr(value=100)
        ),
        then_expr=LiteralExpr(value="High"),
        else_expr=LiteralExpr(value="Low"),
    )
    assert (
        emit_excel_row_formula(expr, table_name="sales")
        == '=IF((sales[[#This Row],[amount]] >= 100), "High", "Low")'
    )


def test_emit_unsupported_expressions_raise() -> None:
    with pytest.raises(UnsupportedSemanticsError):
        emit_excel_aggregate_formula(
            DivideExpr(
                numerator=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                denominator=AggExpr(func="sum", column=ColumnExpr(column="quantity")),
            ),
            table_name="sales",
        )
    with pytest.raises(UnsupportedSemanticsError):
        emit_excel_aggregate_formula(MeasureRefExpr(name="other"), table_name="sales")
    with pytest.raises(UnsupportedSemanticsError):
        emit_excel_aggregate_formula(
            AggExpr(func="distinct_count", column=ColumnExpr(column="product_id")),
            table_name="sales",
        )
    with pytest.raises(UnsupportedSemanticsError):
        emit_excel_aggregate_formula(AggExpr(func="count", column=None), table_name="sales")
    with pytest.raises(UnsupportedSemanticsError):
        emit_excel_row_formula(LiteralExpr(value=None), table_name="sales")


_AGGREGATE_CASES = [
    "=SUM(sales[amount])",
    "=AVERAGE(sales[amount])",
    "=MIN(sales[amount])",
    "=MAX(sales[amount])",
    "=COUNT(sales[order_id])",
    "=COUNTA(sales[region])",
    '=SUMIFS(sales[amount], sales[region], "East")',
    '=SUMIFS(sales[amount], sales[region], "East", sales[amount], ">=100")',
    '=COUNTIFS(sales[region], "East")',
    '=IF(SUM(sales[amount])>=100, "High", "Low")',
    "=SUM(sales[amount])/SUM(sales[quantity])",
    "=(SUM(sales[amount])+5)*2",
    "=-SUM(sales[amount])",
    "=SUM(products[unit_cost])",
]

_ROW_CASES = [
    '=IF([@amount]>=100,"High","Low")',
    "=[@amount]*1.1",
    "=[@quantity]+[@amount]",
    "=([@amount]-5)/2",
    "=-([@amount])",
    '=IF([@region]="East",1,0)',
    "=[@amount]",
]


@pytest.mark.parametrize("formula", _AGGREGATE_CASES)
def test_aggregate_formula_text_idempotency(formula: str) -> None:
    column_types: dict[str, DataType] = {
        "order_id": "int64",
        "region": "string",
        "amount": "float64",
    }
    expr = parse_excel_aggregate_formula(formula, table_name="sales")
    emitted = emit_excel_aggregate_formula(
        expr, table_name="sales", column_types=column_types, valid_tables={"sales", "products"}
    )
    reparsed = parse_excel_aggregate_formula(emitted, table_name="sales")
    assert reparsed == expr
    assert (
        emit_excel_aggregate_formula(
            reparsed,
            table_name="sales",
            column_types=column_types,
            valid_tables={"sales", "products"},
        )
        == emitted
    )


@pytest.mark.parametrize("formula", _ROW_CASES)
def test_row_formula_text_idempotency(formula: str) -> None:
    known = {"amount", "quantity", "region"}
    expr = parse_excel_row_formula(formula, table_name="sales", known_columns=known)
    emitted = emit_excel_row_formula(expr, table_name="sales")
    reparsed = parse_excel_row_formula(emitted, table_name="sales", known_columns=known)
    assert reparsed == expr
    assert emit_excel_row_formula(reparsed, table_name="sales") == emitted


# ---------------------------------------------------------------------------
# Project-level integration tests (xlsx <-> ProjectBundle with live formulas)
# ---------------------------------------------------------------------------


def _formula_bundle(name: str = "formula_demo") -> ProjectBundle:
    """Bundle whose measures/columns all map onto the formula safe subset."""
    products_df = pl.DataFrame(
        {
            "product_id": [1, 2, 3],
            "category": ["Books", "Games", "Toys"],
        }
    )
    sales_df = pl.DataFrame(
        {
            "order_id": [101, 102, None, 104],
            "region": ["East", "West", "East", "East"],
            "quantity": [2, 1, 3, 1],
            "amount": [120.5, 50.25, 180.75, 0.5],
        }
    )
    tier_expr = IfExpr(
        condition=BinaryExpr(
            op="ge", left=ColumnRefExpr(name="amount"), right=LiteralExpr(value=100)
        ),
        then_expr=LiteralExpr(value="High"),
        else_expr=LiteralExpr(value="Low"),
    )
    etl_ir = EtlIR(
        pipelines=(
            EtlPipeline(
                name="products",
                steps=(SourceStep(op="source", format="parquet", path="data/products.parquet"),),
            ),
            EtlPipeline(
                name="sales",
                steps=(
                    SourceStep(op="source", format="parquet", path="data/sales.parquet"),
                    AddColumnStep(op="add_column", name="tier", expr=tier_expr),
                ),
            ),
        )
    )
    semantic_ir = SemanticIR(
        tables=(
            TableIR(
                name="products",
                source_path="data/products.parquet",
                columns=(
                    ColumnIR(name="product_id", data_type="int64"),
                    ColumnIR(name="category", data_type="string"),
                ),
            ),
            TableIR(
                name="sales",
                source_path="data/sales.parquet",
                columns=(
                    ColumnIR(name="order_id", data_type="int64"),
                    ColumnIR(name="region", data_type="string"),
                    ColumnIR(name="quantity", data_type="int64"),
                    ColumnIR(name="amount", data_type="float64"),
                ),
                measures=(
                    MeasureIR(
                        name="total_amount",
                        expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                    ),
                    MeasureIR(
                        name="order_count",
                        expr=AggExpr(func="count", column=ColumnExpr(column="order_id")),
                    ),
                    MeasureIR(
                        name="region_count",
                        expr=AggExpr(func="count", column=ColumnExpr(column="region")),
                    ),
                    MeasureIR(
                        name="avg_amount",
                        expr=AggExpr(func="avg", column=ColumnExpr(column="amount")),
                    ),
                    MeasureIR(
                        name="east_sales",
                        expr=FilteredExpr(
                            expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                            filters=(
                                SemanticBinaryExpr(
                                    op="eq",
                                    left=ColumnExpr(column="region"),
                                    right=SemanticLiteralExpr(value="East"),
                                ),
                            ),
                        ),
                    ),
                    MeasureIR(
                        name="big_orders",
                        expr=FilteredExpr(
                            expr=AggExpr(func="count", column=None),
                            filters=(
                                SemanticBinaryExpr(
                                    op="ge",
                                    left=ColumnExpr(column="amount"),
                                    right=SemanticLiteralExpr(value=100),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
    )
    return ProjectBundle(
        ir=ProjectIR(name=name, etl=etl_ir, semantic=semantic_ir),
        data_tables={"products": products_df, "sales": sales_df},
    )


def test_written_summary_formula_strings_exact(tmp_path: Path) -> None:
    bundle = _formula_bundle()
    xlsx_path = tmp_path / "report.xlsx"
    notes: list[Diagnostic] = []
    write_excel_project(bundle, xlsx_path, diagnostics=notes)
    assert notes == []

    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    try:
        assert set(wb["products"].tables.keys()) == {"products"}
        assert set(wb["sales"].tables.keys()) == {"sales"}
        assert wb["sales"].tables["sales"].ref == "A1:E5"
        summary = {
            (row[0], row[1]): row[2] for row in wb["Summary"].iter_rows(min_row=2, values_only=True)
        }
        tier_cell = wb["sales"]["E2"].value
    finally:
        wb.close()

    assert summary[("sales", "total_amount")] == "=SUM(sales[amount])"
    assert summary[("sales", "order_count")] == "=COUNT(sales[order_id])"
    assert summary[("sales", "region_count")] == "=COUNTA(sales[region])"
    assert summary[("sales", "avg_amount")] == "=AVERAGE(sales[amount])"
    assert summary[("sales", "east_sales")] == '=SUMIFS(sales[amount], sales[region], "East")'
    assert summary[("sales", "big_orders")] == '=COUNTIFS(sales[amount], ">=100")'
    assert tier_cell == '=IF((sales[[#This Row],[amount]] >= 100), "High", "Low")'


def test_excel_formula_project_roundtrip_structural(tmp_path: Path) -> None:
    bundle = _formula_bundle()
    xlsx_path = tmp_path / "report.xlsx"
    write_excel_project(bundle, xlsx_path)

    b1 = read_excel_project(xlsx_path)
    # All measures are formula-able, so the first read recovers the full semantic IR.
    assert b1.ir.semantic == bundle.ir.semantic
    assert {p.name: p for p in b1.ir.etl.pipelines} == {p.name: p for p in bundle.ir.etl.pipelines}
    # The calculated column is represented in the ETL IR, not as static data.
    assert list(b1.data_tables["sales"].columns) == [
        "order_id",
        "region",
        "quantity",
        "amount",
    ]
    for name, df in bundle.data_tables.items():
        assert b1.data_tables[name].equals(df)

    # Fixed point: write -> read again must be structurally identical.
    out2 = tmp_path / "report2.xlsx"
    write_excel_project(b1, out2)
    b2 = read_excel_project(out2)
    assert b2.ir.semantic == b1.ir.semantic
    assert b2.ir.etl == b1.ir.etl
    for name, df in b1.data_tables.items():
        assert b2.data_tables[name].equals(df)


def test_computed_column_roundtrip(tmp_path: Path) -> None:
    bundle = _formula_bundle()
    xlsx_path = tmp_path / "report.xlsx"
    write_excel_project(bundle, xlsx_path)

    loaded = read_excel_project(xlsx_path)
    sales_pipe = next(p for p in loaded.ir.etl.pipelines if p.name == "sales")
    add_steps = [s for s in sales_pipe.steps if isinstance(s, AddColumnStep)]
    assert len(add_steps) == 1
    assert add_steps[0].name == "tier"
    assert add_steps[0].expr == IfExpr(
        condition=BinaryExpr(
            op="ge", left=ColumnRefExpr(name="amount"), right=LiteralExpr(value=100)
        ),
        then_expr=LiteralExpr(value="High"),
        else_expr=LiteralExpr(value="Low"),
    )


def _build_foreign_workbook(path: Path) -> None:
    """Hand-built workbook with real tables and live formulas (no DataMashup)."""
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "sales"
    ws.append(["order_id", "region", "amount"])
    for row in [(1, "East", 120.5), (2, "West", 50.25), (3, "East", 180.75)]:
        ws.append(list(row))
    ws["D1"] = "tier"
    for r in (2, 3, 4):
        ws.cell(row=r, column=4, value='=IF([@amount]>=100,"High","Low")')
    table = Table(displayName="sales", ref="A1:D4")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
    ws.add_table(table)

    summary = wb.create_sheet("Summary")
    summary.append(["table", "measure", "value"])
    summary.append(["sales", "total_amount", "=SUM(sales[amount])"])
    summary.append(["sales", "east_sales", '=SUMIFS(sales[amount], sales[region], "East")'])
    summary.append(["sales", "big_orders", '=COUNTIFS(sales[amount], ">=100")'])
    wb.save(path)
    wb.close()


def test_foreign_workbook_formula_import_and_fixed_point(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign.xlsx"
    _build_foreign_workbook(foreign)

    b1 = read_excel_project(foreign)
    assert list(b1.data_tables["sales"].columns) == ["order_id", "region", "amount"]
    # Calculated column synthesized into a new ETL pipeline.
    assert [p.name for p in b1.ir.etl.pipelines] == ["sales"]
    sales_pipe = b1.ir.etl.pipelines[0]
    assert isinstance(sales_pipe.steps[0], SourceStep)
    assert isinstance(sales_pipe.steps[1], AddColumnStep)
    assert sales_pipe.steps[1].name == "tier"
    # Summary formulas imported as measures.
    sales_table = next(t for t in b1.ir.semantic.tables if t.name == "sales")
    assert [m.name for m in sales_table.measures] == [
        "total_amount",
        "east_sales",
        "big_orders",
    ]
    assert b1.ir.diagnostics == ()

    out = tmp_path / "out.xlsx"
    notes: list[Diagnostic] = []
    write_excel_project(b1, out, diagnostics=notes)
    assert notes == []
    b2 = read_excel_project(out)
    assert b2.ir.semantic == b1.ir.semantic
    assert b2.ir.etl == b1.ir.etl


def test_unsupported_formula_diagnostics_do_not_crash_read(tmp_path: Path) -> None:
    path = tmp_path / "bad.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "sales"
    ws.append(["order_id", "amount", "double_amount", "lookup"])
    ws.append([1, 10.5, None, None])
    ws.append([2, 20.25, None, None])
    # A1-style references (differing per row): outside the safe subset.
    ws["C2"] = "=B2*2"
    ws["C3"] = "=B3*2"
    # Row-invariant but unsupported function inside a table column.
    ws["D2"] = "=VLOOKUP([@order_id],sales,2)"
    ws["D3"] = "=VLOOKUP([@order_id],sales,2)"
    table = Table(displayName="sales", ref="A1:D3")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
    ws.add_table(table)

    summary = wb.create_sheet("Summary")
    summary.append(["table", "measure", "value"])
    summary.append(["sales", "total_amount", "=SUM(sales[amount])"])
    summary.append(["sales", "lookup", "=VLOOKUP(C2, sales, 2)"])
    summary.append(["ghost", "phantom", "=SUM(ghost[amount])"])
    # Stray formula outside any table and outside the Summary value column.
    summary["E2"] = "=B2+1"
    wb.save(path)
    wb.close()

    bundle = read_excel_project(path)
    # The readable parts still load; unparseable formula columns stay static.
    assert list(bundle.data_tables["sales"].columns) == [
        "order_id",
        "amount",
        "double_amount",
        "lookup",
    ]
    sales_table = next(t for t in bundle.ir.semantic.tables if t.name == "sales")
    assert [m.name for m in sales_table.measures] == ["total_amount"]

    codes = [d.code for d in bundle.ir.diagnostics]
    assert "EXCEL_FORMULA_MIXED_COLUMN" in codes  # A1-style column (texts differ per row)
    assert "EXCEL_FORMULA_UNSUPPORTED_FUNCTION" in codes  # VLOOKUP (column + Summary)
    assert "EXCEL_FORMULA_UNKNOWN_TABLE" in codes  # ghost table
    assert "EXCEL_FORMULA_NOT_IMPORTED" in codes  # stray Summary!E2 formula
    for diag in bundle.ir.diagnostics:
        assert diag.severity == "warning"
    # Diagnostics carry the offending cell address.
    unsupported = [
        d for d in bundle.ir.diagnostics if d.code == "EXCEL_FORMULA_UNSUPPORTED_FUNCTION"
    ]
    sources = {d.span.source for d in unsupported if d.span is not None}
    assert "Summary!C3" in sources
    assert "sales!D2" in sources


def test_static_fallback_diagnostic_for_unsupported_measure(tmp_path: Path) -> None:
    bundle = _formula_bundle()
    sales_table = next(t for t in bundle.ir.semantic.tables if t.name == "sales")
    revised_table = TableIR(
        name=sales_table.name,
        source_path=sales_table.source_path,
        columns=sales_table.columns,
        measures=(
            *sales_table.measures,
            MeasureIR(
                name="avg_unit_revenue",
                expr=DivideExpr(
                    numerator=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                    denominator=AggExpr(func="sum", column=ColumnExpr(column="quantity")),
                ),
            ),
        ),
    )
    revised_semantic = SemanticIR(
        tables=tuple(revised_table if t.name == "sales" else t for t in bundle.ir.semantic.tables)
    )
    revised = ProjectBundle(
        ir=ProjectIR(name=bundle.ir.name, etl=bundle.ir.etl, semantic=revised_semantic),
        data_tables=bundle.data_tables,
    )

    xlsx_path = tmp_path / "report.xlsx"
    notes: list[Diagnostic] = []
    write_excel_project(revised, xlsx_path, diagnostics=notes)
    fallback = [d for d in notes if d.code == "EXCEL_MEASURE_STATIC_FALLBACK"]
    assert len(fallback) == 1
    assert "avg_unit_revenue" in fallback[0].message

    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    try:
        summary = {
            (row[0], row[1]): row[2] for row in wb["Summary"].iter_rows(min_row=2, values_only=True)
        }
    finally:
        wb.close()
    # DivideExpr falls back to a static precomputed value.
    assert summary[("sales", "avg_unit_revenue")] == pytest.approx(
        (120.5 + 50.25 + 180.75 + 0.5) / 7
    )
    assert summary[("sales", "total_amount")] == "=SUM(sales[amount])"

    # Static fallback values are intentionally not re-imported as measures.
    loaded = read_excel_project(xlsx_path)
    loaded_sales = next(t for t in loaded.ir.semantic.tables if t.name == "sales")
    assert "avg_unit_revenue" not in {m.name for m in loaded_sales.measures}


@pytest.mark.skipif(shutil.which("soffice") is None, reason="LibreOffice not available")
def test_libreoffice_recalculates_written_formulas(tmp_path: Path) -> None:
    """Prove the written live formulas actually evaluate in a real spreadsheet app."""
    bundle = _formula_bundle()
    xlsx_path = tmp_path / "report.xlsx"
    write_excel_project(bundle, xlsx_path)

    out_dir = tmp_path / "recalc"
    out_dir.mkdir()
    proc = subprocess.run(
        [
            "soffice",
            "--headless",
            "--norestore",
            "--convert-to",
            "xlsx",
            "--outdir",
            str(out_dir),
            str(xlsx_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    recalced = out_dir / "report.xlsx"
    assert recalced.exists()

    wb = openpyxl.load_workbook(recalced, data_only=True)
    try:
        summary = {
            (row[0], row[1]): row[2] for row in wb["Summary"].iter_rows(min_row=2, values_only=True)
        }
        tiers = [wb["sales"].cell(row=r, column=5).value for r in range(2, 6)]
    finally:
        wb.close()

    total = 120.5 + 50.25 + 180.75 + 0.5
    assert summary[("sales", "total_amount")] == pytest.approx(total)
    assert summary[("sales", "order_count")] == 3
    assert summary[("sales", "region_count")] == 4
    assert summary[("sales", "avg_amount")] == pytest.approx(total / 4)
    assert summary[("sales", "east_sales")] == pytest.approx(120.5 + 180.75 + 0.5)
    assert summary[("sales", "big_orders")] == 2
    assert tiers == ["High", "Low", "High", "Low"]


def test_excel_cross_table_sumifs_countifs_rejected_parser_and_emitter() -> None:
    with pytest.raises(UnsupportedSemanticsError) as exc_p1:
        parse_excel_aggregate_formula(
            '=SUMIFS(sales[amount], products[category], "Books")',
            table_name="sales",
        )
    assert exc_p1.value.diagnostic.code == "EXCEL_FORMULA_CROSS_TABLE_FILTER"

    with pytest.raises(UnsupportedSemanticsError) as exc_p2:
        parse_excel_aggregate_formula(
            '=COUNTIFS(sales[region], "East", products[category], "Books")',
            table_name="sales",
        )
    assert exc_p2.value.diagnostic.code == "EXCEL_FORMULA_CROSS_TABLE_FILTER"

    with pytest.raises(UnsupportedSemanticsError) as exc_p3:
        parse_excel_aggregate_formula(
            '=SUMIFS(products[unit_cost], products[category], "Books")',
            table_name="sales",
        )
    assert exc_p3.value.diagnostic.code == "EXCEL_FORMULA_CROSS_TABLE_FILTER"

    with pytest.raises(UnsupportedSemanticsError) as exc_p4:
        parse_excel_aggregate_formula(
            '=SUMIFS(sales[amount], products[category], "Books")',
            table_name=None,
        )
    assert exc_p4.value.diagnostic.code == "EXCEL_FORMULA_CROSS_TABLE_FILTER"

    # Emitter rejects cross-table criteria and cross-table sum range
    cross_crit = FilteredExpr(
        expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
        filters=(
            SemanticBinaryExpr(
                op="eq",
                left=ColumnExpr(column="category", table="products"),
                right=SemanticLiteralExpr(value="Books"),
            ),
        ),
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_e1:
        emit_excel_aggregate_formula(cross_crit, table_name="sales")
    assert exc_e1.value.diagnostic.code == "EXCEL_EMIT_CROSS_TABLE_FILTER"

    cross_sum = FilteredExpr(
        expr=AggExpr(func="sum", column=ColumnExpr(column="unit_cost", table="products")),
        filters=(
            SemanticBinaryExpr(
                op="eq",
                left=ColumnExpr(column="region"),
                right=SemanticLiteralExpr(value="East"),
            ),
        ),
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_e2:
        emit_excel_aggregate_formula(cross_sum, table_name="sales")
    assert exc_e2.value.diagnostic.code == "EXCEL_EMIT_CROSS_TABLE_FILTER"


def test_excel_spaced_this_row_bracket_unwrapping() -> None:
    expected = ColumnRefExpr(name="unit price")
    assert (
        parse_excel_row_formula(
            "=[@[unit price]]",
            table_name="sales",
            known_columns={"unit price"},
        )
        == expected
    )
    assert (
        parse_excel_row_formula(
            "=sales[@[unit price]]",
            table_name="sales",
            known_columns={"unit price"},
        )
        == expected
    )


def test_excel_negative_criteria_parser_and_emitter() -> None:
    expr_neg = parse_excel_aggregate_formula(
        "=SUMIFS(sales[amount], sales[delta], -5)",
        table_name="sales",
    )
    assert expr_neg == FilteredExpr(
        expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
        filters=(
            SemanticBinaryExpr(
                op="eq",
                left=ColumnExpr(column="delta"),
                right=SemanticLiteralExpr(value=-5),
            ),
        ),
    )
    assert emit_excel_aggregate_formula(expr_neg, table_name="sales") == (
        "=SUMIFS(sales[amount], sales[delta], -5)"
    )

    expr_eq_neg = parse_excel_aggregate_formula(
        '=SUMIFS(sales[amount], sales[delta], "=-5")',
        table_name="sales",
    )
    assert expr_eq_neg == expr_neg

    # DAX `>= -5` produces SemanticUnaryExpr("neg", SemanticLiteralExpr(5)); emitter unwraps it
    dax_neg = parse_dax(
        "CALCULATE(SUM(sales[amount]), KEEPFILTERS(sales[delta] >= -5))",
        table_name="sales",
    )
    assert isinstance(dax_neg, FilteredExpr)
    assert isinstance(dax_neg.filters[0], SemanticBinaryExpr)
    assert isinstance(dax_neg.filters[0].right, SemanticUnaryExpr)
    emitted = emit_excel_aggregate_formula(dax_neg, table_name="sales")
    assert emitted == '=SUMIFS(sales[amount], sales[delta], ">=-5")'
    reparsed = parse_excel_aggregate_formula(emitted, table_name="sales")
    assert emit_excel_aggregate_formula(reparsed, table_name="sales") == emitted


def test_excel_criteria_wildcards_empty_ambiguous_and_huge_int() -> None:
    # Wildcards rejected in parser
    for bad in ['"East*"', '"E?st"', '"~*"', '"<>East*"']:
        with pytest.raises(UnsupportedSemanticsError) as exc_pw:
            parse_excel_aggregate_formula(
                f"=COUNTIFS(sales[region], {bad})",
                table_name="sales",
            )
        assert exc_pw.value.diagnostic.code == "EXCEL_FORMULA_UNSUPPORTED_CRITERION"

    # Empty string criteria rejected in parser
    for empty_crit in ['""', '"<>"']:
        with pytest.raises(UnsupportedSemanticsError) as exc_pe:
            parse_excel_aggregate_formula(
                f"=COUNTIFS(sales[region], {empty_crit})",
                table_name="sales",
            )
        assert exc_pe.value.diagnostic.code == "EXCEL_FORMULA_UNSUPPORTED_CRITERION"

    # Strict numeric regex: "=INF", "=NaN", "=1_000" stay strings (do not become inf/nan/1000)
    for raw_text in ["INF", "NaN", "1_000"]:
        parsed = parse_excel_aggregate_formula(
            f'=COUNTIFS(sales[code], "={raw_text}")',
            table_name="sales",
        )
        assert isinstance(parsed, FilteredExpr)
        assert isinstance(parsed.filters[0], SemanticBinaryExpr)
        assert parsed.filters[0].right == SemanticLiteralExpr(value=raw_text)

    # Wildcards, empty string (including <>""), and ambiguous string criteria rejected in emitter
    bad_emit_cases: list[tuple[BinaryOp, str]] = [
        ("eq", "East*"),
        ("ne", "E?st"),
        ("eq", "~a"),
        ("eq", ""),
        ("ne", ""),
        ("gt", ""),
        ("eq", "00123"),
        ("eq", "100"),
        ("eq", "1_000"),
        ("eq", "TRUE"),
        ("ne", "FALSE"),
        ("eq", "INF"),
        ("ne", "NaN"),
    ]
    for op, val in bad_emit_cases:
        flt_expr = FilteredExpr(
            expr=AggExpr(func="count", column=None),
            filters=(
                SemanticBinaryExpr(
                    op=op,
                    left=ColumnExpr(column="code"),
                    right=SemanticLiteralExpr(value=val),
                ),
            ),
        )
        with pytest.raises(UnsupportedSemanticsError) as exc_em:
            emit_excel_aggregate_formula(flt_expr, table_name="sales")
        assert exc_em.value.diagnostic.code == "EXCEL_EMIT_UNSUPPORTED_CRITERION"

    # >4300-digit integer raises ParseError instead of uncaught ValueError
    with pytest.raises(ParseError) as exc_big1:
        parse_excel_aggregate_formula(f"={'9' * 5000}", table_name="sales")
    assert exc_big1.value.diagnostic.code == "EXCEL_FORMULA_INVALID_NUMBER"

    with pytest.raises(ParseError) as exc_big2:
        parse_excel_aggregate_formula(
            f'=COUNTIFS(sales[amount], ">={"9" * 5000}")',
            table_name="sales",
        )
    assert exc_big2.value.diagnostic.code == "EXCEL_FORMULA_INVALID_NUMBER"


def test_excel_cross_table_count_defaults_to_counta() -> None:
    # Even if owning table 'sales' has numeric 'id', cross-table COUNT(products[id]) must use COUNTA
    emitted = emit_excel_aggregate_formula(
        AggExpr(func="count", column=ColumnExpr(column="id", table="products")),
        table_name="sales",
        column_types={"id": "int64"},
        valid_tables={"sales", "products"},
    )
    assert emitted == "=COUNTA(products[id])"


_EXPANDED_AGGREGATE_CASES = [
    '=AVERAGEIFS(sales[amount], sales[region], "East")',
    '=AVERAGEIFS(sales[amount], sales[region], "East", sales[amount], ">=100")',
    "=AVERAGEIFS(sales[amount], sales[delta], -5)",
    '=IF(AND(SUM(sales[amount])>=100, COUNT(sales[order_id])>0, MIN(sales[amount])>=0), "OK", "NO")',
    '=IF(OR(SUM(sales[amount])>500, MAX(sales[amount])>200, NOT(SUM(sales[amount])=0)), "BIG", "STD")',
    "=IF(ISBLANK(SUM(sales[amount])), 0, SUM(sales[amount]))",
    "=IF(NOT(ISBLANK(SUM(sales[amount]))), SUM(sales[amount]), 0)",
]

_EXPANDED_ROW_CASES = [
    '=IF(AND([@amount]>=100, [@quantity]>1, [@region]="East"), "VIP", "STD")',
    '=IF(OR([@amount]>200, [@quantity]>5, NOT([@region]="West")), "A", "B")',
    '=IF(ISBLANK([@order_id]), "MISSING", "OK")',
    '=IF(NOT(ISBLANK([@order_id])), "PRESENT", "NONE")',
    "=UPPER(TRIM([@region]))",
    "=LOWER(TRIM([@region]))",
    '=CONCATENATE(UPPER(TRIM([@region])), "-", "ITEM")',
    "=YEAR([@order_date])",
    "=MONTH([@order_date])",
    "=DAY([@order_date])",
]


@pytest.mark.parametrize("formula", _EXPANDED_AGGREGATE_CASES)
def test_expanded_aggregate_formula_idempotency(formula: str) -> None:
    column_types: dict[str, DataType] = {
        "order_id": "int64",
        "region": "string",
        "amount": "float64",
        "delta": "int64",
    }
    expr = parse_excel_aggregate_formula(formula, table_name="sales")
    emitted = emit_excel_aggregate_formula(
        expr, table_name="sales", column_types=column_types, valid_tables={"sales"}
    )
    reparsed = parse_excel_aggregate_formula(emitted, table_name="sales")
    assert reparsed == expr
    assert (
        emit_excel_aggregate_formula(
            reparsed, table_name="sales", column_types=column_types, valid_tables={"sales"}
        )
        == emitted
    )


@pytest.mark.parametrize("formula", _EXPANDED_ROW_CASES)
def test_expanded_row_formula_idempotency(formula: str) -> None:
    known = {"order_id", "region", "quantity", "amount", "order_date"}
    expr = parse_excel_row_formula(formula, table_name="sales", known_columns=known)
    emitted = emit_excel_row_formula(expr, table_name="sales")
    reparsed = parse_excel_row_formula(emitted, table_name="sales", known_columns=known)
    assert reparsed == expr
    assert emit_excel_row_formula(reparsed, table_name="sales") == emitted


def test_expanded_formula_guards_arity_cross_table_and_depth() -> None:
    from rosettabular.ir import FuncCallExpr, IsNullExpr, SemanticIsNullExpr

    # NOT(ISBLANK(...)) collapses into negated IsNullExpr / SemanticIsNullExpr.
    agg_not_blank = parse_excel_aggregate_formula(
        "=NOT(ISBLANK(SUM(sales[amount])))", table_name="sales"
    )
    assert isinstance(agg_not_blank, SemanticIsNullExpr)
    assert agg_not_blank.negated is True

    row_not_blank = parse_excel_row_formula(
        "=NOT(ISBLANK([@order_id]))", table_name="sales", known_columns={"order_id"}
    )
    assert isinstance(row_not_blank, IsNullExpr)
    assert row_not_blank.negated is True

    # AVERAGEIFS rejects cross-table filters and ranges on both parser and emitter.
    with pytest.raises(UnsupportedSemanticsError) as exc_avg_p:
        parse_excel_aggregate_formula(
            '=AVERAGEIFS(sales[amount], products[category], "Books")', table_name="sales"
        )
    assert exc_avg_p.value.diagnostic.code == "EXCEL_FORMULA_CROSS_TABLE_FILTER"

    with pytest.raises(UnsupportedSemanticsError) as exc_avg_p2:
        parse_excel_aggregate_formula(
            '=AVERAGEIFS(products[unit_cost], products[category], "Books")', table_name="sales"
        )
    assert exc_avg_p2.value.diagnostic.code == "EXCEL_FORMULA_CROSS_TABLE_FILTER"

    cross_avg = FilteredExpr(
        expr=AggExpr(func="avg", column=ColumnExpr(column="unit_cost", table="products")),
        filters=(
            SemanticBinaryExpr(
                op="eq",
                left=ColumnExpr(column="region"),
                right=SemanticLiteralExpr(value="East"),
            ),
        ),
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_avg_e:
        emit_excel_aggregate_formula(cross_avg, table_name="sales")
    assert exc_avg_e.value.diagnostic.code == "EXCEL_EMIT_CROSS_TABLE_FILTER"

    # Arity errors on parser.
    for bad_agg in [
        "=IF(TRUE)",
        "=IF(TRUE, 1, 2, 3)",
        "=AND(TRUE)",
        "=OR()",
        "=NOT()",
        "=NOT(TRUE, FALSE)",
        "=ISBLANK()",
    ]:
        with pytest.raises(ParseError) as exc_arity:
            parse_excel_aggregate_formula(bad_agg, table_name="sales")
        assert exc_arity.value.diagnostic.code == "EXCEL_FORMULA_INVALID_ARITY"

    for bad_row in [
        "=UPPER()",
        "=LOWER([@region], [@region])",
        "=CONCATENATE()",
        "=YEAR([@order_date], 1)",
    ]:
        with pytest.raises(ParseError) as exc_row_arity:
            parse_excel_row_formula(
                bad_row, table_name="sales", known_columns={"region", "order_date"}
            )
        assert exc_row_arity.value.diagnostic.code == "EXCEL_FORMULA_INVALID_ARITY"

    # Arity errors on emitter.
    with pytest.raises(UnsupportedSemanticsError) as exc_emit_concat:
        emit_excel_row_formula(
            FuncCallExpr.model_construct(kind="func_call", func="concat", args=()),
            table_name="sales",
        )
    assert exc_emit_concat.value.diagnostic.code == "EXCEL_EMIT_INVALID_ARITY"

    with pytest.raises(UnsupportedSemanticsError) as exc_emit_upper:
        emit_excel_row_formula(
            FuncCallExpr(
                func="upper",
                args=(ColumnRefExpr(name="region"), ColumnRefExpr(name="region")),
            ),
            table_name="sales",
        )
    assert exc_emit_upper.value.diagnostic.code == "EXCEL_EMIT_INVALID_ARITY"

    # Depth guard rejects excessively nested formulas.
    deep = "(" * 90 + "1" + ")" * 90
    with pytest.raises(ParseError) as exc_deep_agg:
        parse_excel_aggregate_formula(f"={deep}", table_name="sales")
    assert exc_deep_agg.value.diagnostic.code == "EXCEL_FORMULA_EXPRESSION_TOO_DEEP"

    with pytest.raises(ParseError) as exc_deep_row:
        parse_excel_row_formula(f"={deep}", table_name="sales")
    assert exc_deep_row.value.diagnostic.code == "EXCEL_FORMULA_EXPRESSION_TOO_DEEP"


@pytest.mark.skipif(shutil.which("soffice") is None, reason="LibreOffice not available")
def test_libreoffice_recalculates_expanded_formulas(tmp_path: Path) -> None:
    """Roundtrip and recalculate AVERAGEIFS, logic, ISBLANK, string, and date formulas in Calc."""
    import datetime as dt

    from rosettabular.ir import FuncCallExpr, IsNullExpr

    sales_df = pl.DataFrame(
        {
            "order_id": pl.Series([101, None, 103, 104], dtype=pl.Int64),
            "region": [" east ", "West", "EAST", "East"],
            "order_date": [
                dt.date(2025, 3, 15),
                dt.date(2026, 7, 22),
                dt.date(2026, 11, 5),
                dt.date(2025, 1, 9),
            ],
            "amount": [120.0, 50.0, 180.0, 60.0],
        }
    )
    etl_ir = EtlIR(
        pipelines=(
            EtlPipeline(
                name="sales",
                steps=(
                    SourceStep(op="source", format="parquet", path="data/sales.parquet"),
                    AddColumnStep(
                        op="add_column",
                        name="flag_vip",
                        expr=IfExpr(
                            condition=BinaryExpr(
                                op="and",
                                left=BinaryExpr(
                                    op="ge",
                                    left=ColumnRefExpr(name="amount"),
                                    right=LiteralExpr(value=100),
                                ),
                                right=IsNullExpr(
                                    expr=ColumnRefExpr(name="order_id"),
                                    negated=True,
                                ),
                            ),
                            then_expr=LiteralExpr(value="VIP"),
                            else_expr=LiteralExpr(value="STD"),
                        ),
                    ),
                    AddColumnStep(
                        op="add_column",
                        name="reg_tag",
                        expr=FuncCallExpr(
                            func="concat",
                            args=(
                                FuncCallExpr(
                                    func="upper",
                                    args=(
                                        FuncCallExpr(
                                            func="trim", args=(ColumnRefExpr(name="region"),)
                                        ),
                                    ),
                                ),
                                LiteralExpr(value="_"),
                                FuncCallExpr(
                                    func="lower",
                                    args=(
                                        FuncCallExpr(
                                            func="trim", args=(ColumnRefExpr(name="region"),)
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    AddColumnStep(
                        op="add_column",
                        name="is_missing",
                        expr=IsNullExpr(expr=ColumnRefExpr(name="order_id")),
                    ),
                    AddColumnStep(
                        op="add_column",
                        name="yr",
                        expr=FuncCallExpr(func="year", args=(ColumnRefExpr(name="order_date"),)),
                    ),
                    AddColumnStep(
                        op="add_column",
                        name="mo",
                        expr=FuncCallExpr(func="month", args=(ColumnRefExpr(name="order_date"),)),
                    ),
                    AddColumnStep(
                        op="add_column",
                        name="dy",
                        expr=FuncCallExpr(func="day", args=(ColumnRefExpr(name="order_date"),)),
                    ),
                    AddColumnStep(
                        op="add_column",
                        name="either_big",
                        expr=BinaryExpr(
                            op="or",
                            left=BinaryExpr(
                                op="ge",
                                left=ColumnRefExpr(name="amount"),
                                right=LiteralExpr(value=150),
                            ),
                            right=IsNullExpr(expr=ColumnRefExpr(name="order_id")),
                        ),
                    ),
                ),
            ),
        )
    )
    semantic_ir = SemanticIR(
        tables=(
            TableIR(
                name="sales",
                source_path="data/sales.parquet",
                columns=(
                    ColumnIR(name="order_id", data_type="int64"),
                    ColumnIR(name="region", data_type="string"),
                    ColumnIR(name="order_date", data_type="date"),
                    ColumnIR(name="amount", data_type="float64"),
                ),
                measures=(
                    MeasureIR(
                        name="east_avg",
                        expr=FilteredExpr(
                            expr=AggExpr(func="avg", column=ColumnExpr(column="amount")),
                            filters=(
                                SemanticBinaryExpr(
                                    op="eq",
                                    left=ColumnExpr(column="region"),
                                    right=SemanticLiteralExpr(value="East"),
                                ),
                            ),
                        ),
                    ),
                    MeasureIR(
                        name="check_range",
                        expr=SemanticIfExpr(
                            condition=SemanticBinaryExpr(
                                op="and",
                                left=SemanticBinaryExpr(
                                    op="ge",
                                    left=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                                    right=SemanticLiteralExpr(value=400),
                                ),
                                right=SemanticBinaryExpr(
                                    op="gt",
                                    left=AggExpr(
                                        func="count", column=ColumnExpr(column="order_id")
                                    ),
                                    right=SemanticLiteralExpr(value=2),
                                ),
                            ),
                            then_expr=SemanticLiteralExpr(value="OK"),
                            else_expr=SemanticLiteralExpr(value="LOW"),
                        ),
                    ),
                ),
            ),
        )
    )
    bundle = ProjectBundle(
        ir=ProjectIR(name="expanded_calc", etl=etl_ir, semantic=semantic_ir),
        data_tables={"sales": sales_df},
    )
    xlsx_path = tmp_path / "expanded.xlsx"
    notes: list[Diagnostic] = []
    write_excel_project(bundle, xlsx_path, diagnostics=notes)
    assert notes == []

    # Roundtrip through read_excel_project preserves all formulas structurally
    # (Excel serializes whole floats as ints and dates as datetimes on reload).
    loaded = read_excel_project(xlsx_path)
    assert loaded.ir.diagnostics == ()
    assert loaded.ir.semantic.tables[0].measures == bundle.ir.semantic.tables[0].measures
    assert loaded.ir.etl == bundle.ir.etl

    out_dir = tmp_path / "recalc_expanded"
    out_dir.mkdir()
    proc = subprocess.run(
        [
            "soffice",
            "--headless",
            "--norestore",
            "--convert-to",
            "xlsx",
            "--outdir",
            str(out_dir),
            str(xlsx_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    wb = openpyxl.load_workbook(out_dir / "expanded.xlsx", data_only=True)
    try:
        summary = {
            (row[0], row[1]): row[2] for row in wb["Summary"].iter_rows(min_row=2, values_only=True)
        }
        ws = wb["sales"]
        headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        rows = [
            {
                str(headers[c - 1]): ws.cell(row=r, column=c).value
                for c in range(1, ws.max_column + 1)
            }
            for r in range(2, 6)
        ]
    finally:
        wb.close()

    assert summary[("sales", "east_avg")] == pytest.approx((180.0 + 60.0) / 2)
    assert summary[("sales", "check_range")] == "OK"
    assert [r["flag_vip"] for r in rows] == ["VIP", "STD", "VIP", "STD"]
    assert [r["reg_tag"] for r in rows] == ["EAST_east", "WEST_west", "EAST_east", "EAST_east"]
    assert [r["is_missing"] for r in rows] == [False, True, False, False]
    assert [r["yr"] for r in rows] == [2025, 2026, 2026, 2025]
    assert [r["mo"] for r in rows] == [3, 7, 11, 1]
    assert [r["dy"] for r in rows] == [15, 22, 5, 9]
    assert [r["either_big"] for r in rows] == [False, True, True, False]
