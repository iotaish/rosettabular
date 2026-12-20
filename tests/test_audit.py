"""Tests for safe-subset migration audit diagnostics and CLI --version."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
from typer.testing import CliRunner

from rosettabular import __version__
from rosettabular.cli import app
from rosettabular.ir import (
    AggExpr,
    ColumnExpr,
    ColumnIR,
    EtlIR,
    EtlPipeline,
    MeasureIR,
    ProjectIR,
    RelationshipIR,
    SemanticIR,
    SourceStep,
    TableIR,
)
from rosettabular.projects import (
    ProjectBundle,
    audit_pbixray_model,
    audit_project,
    format_audit_report,
    write_excel_project,
    write_pbip_project,
    write_pbit,
    write_python_project,
)

runner = CliRunner()


class _AuditFakePBIXRay:
    def __init__(self) -> None:
        self.schema = pd.DataFrame(
            [
                {"TableName": "sales", "ColumnName": "amount", "PandasDataType": "float64"},
                {"TableName": "sales", "ColumnName": "region", "PandasDataType": "object"},
                {"TableName": "products", "ColumnName": "product_id", "PandasDataType": "int64"},
                {"TableName": "LocalDateTable_1", "ColumnName": "Date", "PandasDataType": "object"},
            ]
        )
        self.dax_columns = pd.DataFrame(
            [
                {
                    "TableName": "sales",
                    "ColumnName": "tier",
                    "Expression": 'SWITCH(TRUE(), sales[amount] >= 100, "High", sales[amount] >= 50, "Mid", "Low")',
                },
                {
                    "TableName": "sales",
                    "ColumnName": "bad_col",
                    "Expression": "EARLIER(sales[amount])",
                },
            ]
        )
        self.dax_measures = pd.DataFrame(
            [
                {"TableName": "sales", "Name": "total", "Expression": "SUM(sales[amount])"},
                {
                    "TableName": "sales",
                    "Name": "all_total",
                    "Expression": "CALCULATE(SUM(sales[amount]), ALL(sales))",
                },
                {
                    "TableName": "sales",
                    "Name": "iter_total",
                    "Expression": "SUMX(sales, sales[amount])",
                },
                {
                    "TableName": "sales",
                    "Name": "override_total",
                    "Expression": 'CALCULATE(SUM(sales[amount]), sales[region] = "East")',
                },
            ]
        )
        self.relationships = pd.DataFrame(
            [
                {
                    "FromTableName": "sales",
                    "FromColumnName": "product_id",
                    "ToTableName": "products",
                    "ToColumnName": "product_id",
                    "CrossFilteringBehavior": "OneDirection",
                    "Cardinality": "M:1",
                    "IsActive": True,
                },
                {
                    "FromTableName": "products",
                    "FromColumnName": "product_id",
                    "ToTableName": "sales",
                    "ToColumnName": "product_id",
                    "CrossFilteringBehavior": "BothDirections",
                    "Cardinality": "M:1",
                    "IsActive": True,
                },
            ]
        )
        self.power_query = pd.DataFrame(
            [
                {
                    "TableName": "sales",
                    "Expression": 'let\n    Source = Parquet.Document(File.Contents("data/sales.parquet"))\nin\n    Source',
                },
                {
                    "TableName": "pivoted",
                    "Expression": 'let\n    Source = Parquet.Document(File.Contents("data/sales.parquet")),\n    P = Table.Pivot(Source, {}, "a", "b")\nin\n    P',
                },
            ]
        )


def test_audit_pbixray_model_mixed_coverage() -> None:
    report = audit_pbixray_model(_AuditFakePBIXRay(), source_name="sample.pbix")
    assert report.format == "pbix"
    assert report.summary.total == 10
    assert report.summary.supported == 4
    assert report.summary.unsupported == 6
    assert report.summary.coverage_ratio == 0.4

    assert report.by_category["etl"].supported == 1
    assert report.by_category["etl"].total == 2
    assert report.by_category["dimension"].supported == 1
    assert report.by_category["dimension"].total == 2
    assert report.by_category["measure"].supported == 1
    assert report.by_category["measure"].total == 4
    assert report.by_category["relationship"].supported == 1
    assert report.by_category["relationship"].total == 2

    assert report.error_code_counts["DAX_UNSUPPORTED_ALL"] == 1
    assert report.error_code_counts["DAX_UNSUPPORTED_SUMX"] == 1
    assert report.error_code_counts["DAX_FILTER_OVERRIDE"] == 1
    assert report.error_code_counts["DAX_UNSUPPORTED_EARLIER"] == 1
    assert report.error_code_counts["M_UNSUPPORTED_FUNCTION"] == 1
    assert report.error_code_counts["UNSUPPORTED_CROSS_FILTER"] == 1

    rendered = format_audit_report(report)
    assert "4/10 supported (40.0%)" in rendered
    assert "DAX_UNSUPPORTED_ALL" in rendered


def _minimal_bundle(name: str) -> ProjectBundle:
    import polars as pl

    return ProjectBundle(
        ir=ProjectIR(
            name=name,
            etl=EtlIR(
                pipelines=(
                    EtlPipeline(
                        name="products",
                        steps=(
                            SourceStep(op="source", format="parquet", path="data/products.parquet"),
                        ),
                    ),
                    EtlPipeline(
                        name="sales",
                        steps=(
                            SourceStep(op="source", format="parquet", path="data/sales.parquet"),
                        ),
                    ),
                )
            ),
            semantic=SemanticIR(
                tables=(
                    TableIR(
                        name="products",
                        source_path="data/products.parquet",
                        columns=(ColumnIR(name="product_id", data_type="int64"),),
                        primary_key="product_id",
                    ),
                    TableIR(
                        name="sales",
                        source_path="data/sales.parquet",
                        columns=(
                            ColumnIR(name="product_id", data_type="int64"),
                            ColumnIR(name="amount", data_type="float64"),
                        ),
                        measures=(
                            MeasureIR(
                                name="total_amount",
                                expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                            ),
                        ),
                    ),
                ),
                relationships=(
                    RelationshipIR(
                        from_table="sales",
                        from_column="product_id",
                        to_table="products",
                        to_column="product_id",
                    ),
                ),
            ),
        ),
        data_tables={
            "products": pl.DataFrame({"product_id": [1, 2]}),
            "sales": pl.DataFrame({"product_id": [1, 2], "amount": [10.0, 20.0]}),
        },
    )


def test_audit_project_all_formats_and_cli(tmp_path: Path) -> None:
    bundle = _minimal_bundle("audit_demo")
    pbip_dir = tmp_path / "pbip"
    py_dir = tmp_path / "py"
    pbit_path = tmp_path / "model.pbit"
    xlsx_path = tmp_path / "book.xlsx"

    write_pbip_project(bundle, pbip_dir)
    write_python_project(bundle, py_dir)
    write_pbit(bundle, pbit_path)
    write_excel_project(bundle, xlsx_path)

    for target, fmt in [
        (pbip_dir, "pbip"),
        (py_dir, "python"),
        (pbit_path, "pbit"),
        (xlsx_path, "excel"),
    ]:
        rep = audit_project(target)
        assert rep.format == fmt
        assert rep.summary.unsupported == 0
        assert rep.summary.coverage_ratio == 1.0

    # CLI audit text & JSON
    r_txt = runner.invoke(app, ["audit", "--input", str(pbip_dir)])
    assert r_txt.exit_code == 0, r_txt.output
    assert "100.0%" in r_txt.output

    json_out = tmp_path / "audit.json"
    r_json = runner.invoke(
        app, ["audit", "--input", str(pbit_path), "--json", "--output", str(json_out)]
    )
    assert r_json.exit_code == 0, r_json.output
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["format"] == "pbit"
    assert data["summary"]["coverage_ratio"] == 1.0

    # CLI --version
    r_ver = runner.invoke(app, ["--version"])
    assert r_ver.exit_code == 0, r_ver.output
    assert __version__ in r_ver.output
