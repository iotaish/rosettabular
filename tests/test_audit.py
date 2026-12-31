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


def _realfile_blob(payload: object) -> str:
    """Build a Power BI embedded-table blob: raw-deflate(json) then base64."""
    import base64
    import zlib

    raw = json.dumps(payload).encode("utf-8")
    compressor = zlib.compressobj(wbits=-15)
    compressed = compressor.compress(raw) + compressor.flush()
    return base64.b64encode(compressed).decode("ascii")


class _RealWorldMPatternPBIXRay:
    """Fake PBIXRay model carrying the six real-world M query patterns."""

    def __init__(self) -> None:
        logo_blob = _realfile_blob([["<svg>logo</svg>"]])
        month_blob = _realfile_blob([["7", "January"], ["12", "June\nJune"]])
        self.schema = pd.DataFrame([])
        self.dax_columns = pd.DataFrame([])
        self.dax_measures = pd.DataFrame([])
        self.relationships = pd.DataFrame([])
        self.power_query = pd.DataFrame(
            [
                {
                    "TableName": "Supply Analytics",
                    "Expression": (
                        "let\n"
                        '    Source = Excel.Workbook(File.Contents("C:\\data\\Backorders2.xlsx"), null, true),\n'
                        '    #"bank-full2_Sheet" = Source{[Item="Backorders",Kind="Sheet"]}[Data],\n'
                        '    #"Promoted Headers" = Table.PromoteHeaders(#"bank-full2_Sheet", [PromoteAllScalars=true]),\n'
                        '    #"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers",{{"Col", type number}}),\n'
                        '    #"Removed Columns" = Table.RemoveColumns(#"Changed Type",{"Col"}),\n'
                        '    #"Filtered Rows" = Table.SelectRows(#"Removed Columns", each true)\n'
                        "in\n"
                        '    #"Filtered Rows"'
                    ),
                },
                {
                    "TableName": "Risk",
                    "Expression": (
                        "let\n"
                        '    Source = Excel.Workbook(AzureStorage.BlobContents("https://example.blob.core.windows.net/demo.xlsx"), null, true),\n'
                        '    Sheet1_Sheet = Source{[Item="Sheet1",Kind="Sheet"]}[Data],\n'
                        '    #"Promoted Headers" = Table.PromoteHeaders(Sheet1_Sheet, [PromoteAllScalars=true]),\n'
                        '    #"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers",{{"Product ID", Int64.Type}})\n'
                        "in\n"
                        '    #"Changed Type"'
                    ),
                },
                {
                    "TableName": "Explanations",
                    "Expression": (
                        "let\n"
                        '    Source = Excel.Workbook(File.Contents("C:\\data\\Explanations.xlsx"), null, true),\n'
                        '    Sheet1_Sheet = Source{[Item="Sheet1",Kind="Sheet"]}[Data],\n'
                        '    #"Promoted Headers" = Table.PromoteHeaders(Sheet1_Sheet, [PromoteAllScalars=true]),\n'
                        '    #"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers",{{"Product ID", Int64.Type}, {"Location", type text}})\n'
                        "in\n"
                        '    #"Changed Type"'
                    ),
                },
                {
                    "TableName": "Logo",
                    "Expression": (
                        "let\n"
                        f'    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("{logo_blob}", BinaryEncoding.Base64), Compression.Deflate)), let _t = ((type text) meta [Serialized.Text = true]) in type table [URL = _t]),\n'
                        '    #"Changed Type" = Table.TransformColumnTypes(Source,{{"URL", type text}})\n'
                        "in\n"
                        '    #"Changed Type"'
                    ),
                },
                {
                    "TableName": "Month",
                    "Expression": (
                        "let\n"
                        f'    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("{month_blob}", BinaryEncoding.Base64), Compression.Deflate)), let _t = ((type text) meta [Serialized.Text = true]) in type table [ID = _t, Month = _t]),\n'
                        '    #"Changed Type" = Table.TransformColumnTypes(Source,{{"ID", Int64.Type}, {"Month", type text}}),\n'
                        '    #"Replaced Value" = Table.ReplaceValue(#"Changed Type","June#(lf)June","June",Replacer.ReplaceText,{"Month"})\n'
                        "in\n"
                        '    #"Replaced Value"'
                    ),
                },
                {
                    "TableName": "Backorder Percentage",
                    "Expression": (
                        "let\n"
                        '    Source = Excel.Workbook(File.Contents("C:\\data\\Backorders %.xlsx"), null, true),\n'
                        '    Sheet1_Sheet = Source{[Item="Sheet1",Kind="Sheet"]}[Data],\n'
                        '    #"Promoted Headers" = Table.PromoteHeaders(Sheet1_Sheet, [PromoteAllScalars=true]),\n'
                        '    #"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers",{{"Month", type text}, {"Backorder %", type number}})\n'
                        "in\n"
                        '    #"Changed Type"'
                    ),
                },
            ]
        )


def test_audit_real_world_m_patterns_etl_coverage() -> None:
    report = audit_pbixray_model(_RealWorldMPatternPBIXRay(), source_name="supply-chain.pbix")
    etl = report.by_category["etl"]
    assert etl.total == 6
    assert etl.supported == 5
    assert etl.unsupported == 1

    unsupported = [item for item in report.items if not item.supported]
    assert len(unsupported) == 1
    assert unsupported[0].category == "etl"
    assert unsupported[0].name == "Risk"
    assert unsupported[0].diagnostic is not None
    assert unsupported[0].diagnostic.code == "M_UNSUPPORTED_CLOUD_SOURCE"
    assert report.error_code_counts == {"M_UNSUPPORTED_CLOUD_SOURCE": 1}

    rendered = format_audit_report(report)
    assert "etl: 5/6" in rendered
    assert "M_UNSUPPORTED_CLOUD_SOURCE" in rendered


def test_audit_pbixray_skips_numeric_zero_inactive_relationship() -> None:
    class _InactiveZeroModel:
        schema = pd.DataFrame(
            [
                {"TableName": "sales", "ColumnName": "product_id", "PandasDataType": "int64"},
                {"TableName": "products", "ColumnName": "product_id", "PandasDataType": "int64"},
            ]
        )
        dax_columns = pd.DataFrame([])
        dax_measures = pd.DataFrame([])
        power_query = pd.DataFrame([])
        relationships = pd.DataFrame(
            [
                {
                    "FromTableName": "sales",
                    "FromColumnName": "product_id",
                    "ToTableName": "products",
                    "ToColumnName": "product_id",
                    "CrossFilteringBehavior": "BothDirections",
                    "Cardinality": "M:M",
                    "IsActive": 0,
                }
            ]
        )

    report = audit_pbixray_model(_InactiveZeroModel(), source_name="inactive.pbix")
    assert report.summary.total == 0


def test_audit_excel_live_formulas_and_error_handling(tmp_path: Path) -> None:
    import openpyxl
    import pytest
    from openpyxl.worksheet.table import Table, TableStyleInfo

    from rosettabular.ir import ParseError

    xlsx_path = tmp_path / "formulas.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "sales"
    ws.append(["id", "amount", "double_amt", "bad_calc"])
    ws.append([1, 10.0, None, None])
    ws.append([2, 20.0, None, None])
    ws["C2"] = "=[@amount]*2"
    ws["C3"] = "=[@amount]*2"
    ws["D2"] = "=VLOOKUP([@id], sales, 2)"
    ws["D3"] = "=VLOOKUP([@id], sales, 2)"
    tbl = Table(displayName="sales", ref="A1:D3")
    tbl.tableStyleInfo = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
    ws.add_table(tbl)

    sum_ws = wb.create_sheet("Summary")
    sum_ws.append(["table", "measure", "value"])
    sum_ws.append(["sales", "total_amount", "=SUM(sales[amount])"])
    sum_ws.append(["sales", "bad_measure", "=VLOOKUP(A2, sales, 2)"])
    wb.save(xlsx_path)
    wb.close()

    report = audit_project(xlsx_path)
    assert report.format == "excel"
    by_name = {(item.category, item.name): item for item in report.items}
    assert by_name[("etl", "sales.double_amt")].supported is True
    assert by_name[("etl", "sales.bad_calc")].supported is False
    bad_calc_diag = by_name[("etl", "sales.bad_calc")].diagnostic
    assert bad_calc_diag is not None
    assert bad_calc_diag.code == "EXCEL_FORMULA_UNSUPPORTED_FUNCTION"
    assert by_name[("measure", "sales.total_amount")].supported is True
    assert by_name[("measure", "sales.bad_measure")].supported is False
    bad_measure_diag = by_name[("measure", "sales.bad_measure")].diagnostic
    assert bad_measure_diag is not None
    assert bad_measure_diag.code == "EXCEL_FORMULA_UNSUPPORTED_FUNCTION"

    # Corrupt Excel file raises ParseError("EXCEL_READ_ERROR").
    corrupt_xlsx = tmp_path / "corrupt.xlsx"
    corrupt_xlsx.write_bytes(b"not a zip")
    with pytest.raises(ParseError) as exc_info:
        audit_project(corrupt_xlsx)
    assert exc_info.value.diagnostic.code == "EXCEL_READ_ERROR"

    # Non-existent path raises ParseError("AUDIT_PATH_NOT_FOUND").
    with pytest.raises(ParseError) as missing_exc:
        audit_project(tmp_path / "does_not_exist.xlsx")
    assert missing_exc.value.diagnostic.code == "AUDIT_PATH_NOT_FOUND"

    # Corrupt .pbix raises ParseError("PBIX_READ_ERROR").
    corrupt_pbix = tmp_path / "corrupt.pbix"
    corrupt_pbix.write_bytes(b"not a pbix")
    with pytest.raises(ParseError) as pbix_exc:
        audit_project(corrupt_pbix)
    assert pbix_exc.value.diagnostic.code == "PBIX_READ_ERROR"


def test_audit_pbit_and_pbip_edge_cases(tmp_path: Path) -> None:
    import zipfile

    # PBIT with system table, inactive relationship, M:M relationship, unsupported TMSL type,
    # and a measure referencing a calculated column.
    schema = {
        "name": "pbit_audit_demo",
        "model": {
            "tables": [
                {
                    "name": "LocalDateTable_123",
                    "columns": [{"name": "Date", "dataType": "binary"}],
                },
                {
                    "name": "sales",
                    "columns": [
                        {"name": "amount", "dataType": "double"},
                        {"name": "raw_blob", "dataType": "binary"},
                        {
                            "name": "double_amt",
                            "type": "calculated",
                            "expression": "sales[amount] * 2",
                        },
                    ],
                    "measures": [
                        {"name": "total_double", "expression": "SUM(sales[double_amt])"},
                    ],
                },
            ],
            "relationships": [
                {
                    "fromTable": "sales",
                    "fromColumn": "id",
                    "toTable": "products",
                    "toColumn": "id",
                    "fromCardinality": "many",
                    "toCardinality": "many",
                    "crossFilteringBehavior": "oneDirection",
                    "isActive": True,
                },
                {
                    "fromTable": "sales",
                    "fromColumn": "id",
                    "toTable": "products",
                    "toColumn": "id",
                    "fromCardinality": "many",
                    "toCardinality": "many",
                    "crossFilteringBehavior": "bothDirections",
                    "isActive": False,
                },
            ],
        },
    }
    pbit_path = tmp_path / "edge.pbit"
    with zipfile.ZipFile(pbit_path, mode="w") as zf:
        zf.writestr("DataModelSchema", json.dumps(schema).encode("utf-16-le"))

    pbit_rep = audit_project(pbit_path)
    assert "PBIT_UNSUPPORTED_TYPE" in pbit_rep.error_code_counts
    assert "UNSUPPORTED_CARDINALITY" in pbit_rep.error_code_counts
    # Measure referencing calculated column must be supported.
    measure_items = [i for i in pbit_rep.items if i.category == "measure"]
    assert len(measure_items) == 1
    assert measure_items[0].supported is True
    # Inactive relationship skipped; only 1 active relationship audited.
    rel_items = [i for i in pbit_rep.items if i.category == "relationship"]
    assert len(rel_items) == 1
    assert rel_items[0].supported is False

    # PBIP missing definition/ must report PBIP_MISSING_DEFINITION.
    pbip_missing = tmp_path / "pbip_no_def"
    (pbip_missing / "demo.SemanticModel").mkdir(parents=True)
    missing_rep = audit_project(pbip_missing)
    assert "PBIP_MISSING_DEFINITION" in missing_rep.error_code_counts

    # PBIP with UTF-8 BOM .tmdl and inline relationship in tables/*.tmdl.
    pbip_bom = tmp_path / "pbip_bom"
    tables_dir = pbip_bom / "demo.SemanticModel" / "definition" / "tables"
    tables_dir.mkdir(parents=True)
    tmdl_bom = (
        "table sales\n"
        "\tcolumn product_id\n"
        "\t\tdataType: int64\n"
        "\tcolumn amount\n"
        "\t\tdataType: double\n"
        "\tmeasure total = SUM(sales[amount])\n"
        "\n"
        "relationship rel_sales_prod\n"
        "\tfromColumn: sales.product_id\n"
        "\ttoColumn: products.product_id\n"
        "\tcrossFilteringBehavior: oneDirection\n"
    )
    (tables_dir / "sales.tmdl").write_bytes(b"\xef\xbb\xbf" + tmdl_bom.encode("utf-8"))
    bom_rep = audit_project(pbip_bom)
    assert bom_rep.summary.unsupported == 0
    assert any(i.category == "relationship" and i.supported for i in bom_rep.items)
    assert any(i.category == "measure" and i.supported for i in bom_rep.items)


def test_audit_pbixray_m_parameters_queries_and_scalar_skip() -> None:
    class _MParamModel:
        schema = pd.DataFrame([])
        dax_columns = pd.DataFrame([])
        dax_measures = pd.DataFrame([])
        relationships = pd.DataFrame([])
        power_query = pd.DataFrame(
            [
                {
                    "TableName": "sales",
                    "Expression": (
                        "let\n"
                        '    Source = Parquet.Document(File.Contents("data/sales.parquet"))\n'
                        "in\n"
                        "    Source"
                    ),
                }
            ]
        )
        m_parameters = pd.DataFrame(
            [
                {
                    "ParameterName": "helper_query",
                    "Expression": (
                        "let\n"
                        '    Source = Csv.Document(File.Contents("data/helper.csv"))\n'
                        "in\n"
                        "    Source"
                    ),
                },
                {
                    "ParameterName": "EnvName",
                    "Expression": (
                        '"prod" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]'
                    ),
                },
            ]
        )

    report = audit_pbixray_model(_MParamModel(), source_name="params.pbix")
    etl_items = {item.name: item.supported for item in report.items if item.category == "etl"}
    assert etl_items == {"sales": True, "helper_query": True}
    assert report.summary.coverage_ratio == 1.0


def test_audit_excel_expanded_formulas_supported(tmp_path: Path) -> None:
    import datetime as dt

    import openpyxl
    from openpyxl.worksheet.table import Table, TableStyleInfo

    xlsx_path = tmp_path / "expanded_audit.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "sales"
    ws.append(["id", "region", "order_date", "amount", "reg_up", "yr", "tag", "ok_flag"])
    ws.append([1, "east", dt.date(2026, 5, 1), 120.0, None, None, None, None])
    ws.append([2, "west", dt.date(2025, 8, 9), 50.0, None, None, None, None])
    for r in (2, 3):
        ws.cell(row=r, column=5, value="=UPPER([@region])")
        ws.cell(row=r, column=6, value="=YEAR([@order_date])")
        ws.cell(row=r, column=7, value='=CONCATENATE([@region], "-", "X")')
        ws.cell(
            row=r,
            column=8,
            value="=AND(OR([@amount]>=100, NOT(ISBLANK([@id]))), [@amount]>0)",
        )
    tbl = Table(displayName="sales", ref="A1:H3")
    tbl.tableStyleInfo = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
    ws.add_table(tbl)

    sum_ws = wb.create_sheet("Summary")
    sum_ws.append(["table", "measure", "value"])
    sum_ws.append(["sales", "east_avg", '=AVERAGEIFS(sales[amount], sales[region], "east")'])
    sum_ws.append(
        [
            "sales",
            "logic_check",
            "=IF(AND(SUM(sales[amount])>100, NOT(ISBLANK(COUNT(sales[id])))), 1, 0)",
        ]
    )
    wb.save(xlsx_path)
    wb.close()

    report = audit_project(xlsx_path)
    assert report.format == "excel"
    assert report.summary.unsupported == 0, report
    assert report.summary.coverage_ratio == 1.0
    names = {(item.category, item.name) for item in report.items}
    assert ("etl", "sales.reg_up") in names
    assert ("etl", "sales.yr") in names
    assert ("etl", "sales.tag") in names
    assert ("etl", "sales.ok_flag") in names
    assert ("measure", "sales.east_avg") in names
    assert ("measure", "sales.logic_check") in names
