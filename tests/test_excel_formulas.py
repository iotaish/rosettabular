"""Unit tests for the Excel structured-reference formula parser and emitter (v0.5)."""

from __future__ import annotations

import pytest

from rosettabular.emitters.excel_formula_emitter import (
    emit_excel_aggregate_formula,
    emit_excel_row_formula,
)
from rosettabular.ir import (
    AggExpr,
    BinaryExpr,
    ColumnExpr,
    ColumnRefExpr,
    DataType,
    DivideExpr,
    FilteredExpr,
    IfExpr,
    LiteralExpr,
    MeasureRefExpr,
    SemanticBinaryExpr,
    SemanticIfExpr,
    SemanticLiteralExpr,
    UnsupportedSemanticsError,
)
from rosettabular.parsers.excel_formula_parser import (
    parse_excel_aggregate_formula,
    parse_excel_row_formula,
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
