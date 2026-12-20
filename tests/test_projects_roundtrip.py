"""Roundtrip and end-to-end tests for project-level converters (v0.2)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
import polars as pl
import pytest
from typer.testing import CliRunner

from rosettabular.cli import app
from rosettabular.emitters import compile_malloy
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
    FilterRowsStep,
    JoinStep,
    LiteralExpr,
    MeasureIR,
    ProjectIR,
    RelationshipIR,
    SemanticBinaryExpr,
    SemanticIfExpr,
    SemanticIR,
    SemanticLiteralExpr,
    SourceStep,
    TableIR,
    UnsupportedSemanticsError,
)
from rosettabular.parsers import parse_tmdl, parse_tmdl_partitions
from rosettabular.projects import (
    ProjectBundle,
    decode_datamashup_bytes,
    embed_m_into_xlsx,
    encode_datamashup_bytes,
    extract_from_pbixray_model,
    extract_m_from_xlsx,
    read_excel_project,
    read_pbip_project,
    read_pbit,
    read_python_project,
    write_excel_project,
    write_pbip_project,
    write_pbit,
    write_python_project,
)

runner = CliRunner()


def _sample_bundle(name: str = "sales_demo") -> ProjectBundle:
    products_df = pl.DataFrame(
        {
            "product_id": [1, 2, 3],
            "product_name": ["Atlas", "Chess", "YoYo"],
            "category": ["Books", "Games", "Toys"],
        }
    )
    sales_df = pl.DataFrame(
        {
            "order_id": [101, 102, None, 104],
            "product_id": [1, 2, 1, 3],
            "region": ["East", "West", "East", "East"],
            "quantity": [2, 1, 3, 0],
            "amount": [120.0, 50.0, 180.0, 0.0],
        }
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
                    FilterRowsStep(
                        op="filter",
                        predicate=BinaryExpr(
                            op="ge",
                            left=pl_col_ref("amount"),
                            right=LiteralExpr(value=0),
                        ),
                    ),
                    AddColumnStep(
                        op="add_column",
                        name="net_amount",
                        expr=BinaryExpr(
                            op="mul",
                            left=pl_col_ref("amount"),
                            right=LiteralExpr(value=1.1),
                        ),
                    ),
                    JoinStep(
                        op="join",
                        right_pipeline="products",
                        left_on=("product_id",),
                        right_on=("product_id",),
                        how="left",
                        right_columns=("category",),
                    ),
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
                    ColumnIR(name="product_name", data_type="string"),
                    ColumnIR(name="category", data_type="string"),
                ),
                primary_key="product_id",
            ),
            TableIR(
                name="sales",
                source_path="data/sales.parquet",
                columns=(
                    ColumnIR(name="order_id", data_type="int64"),
                    ColumnIR(name="product_id", data_type="int64"),
                    ColumnIR(name="region", data_type="string"),
                    ColumnIR(name="quantity", data_type="int64"),
                    ColumnIR(name="amount", data_type="float64"),
                ),
                dimensions=(
                    DimensionIR(
                        name="tier",
                        expr=SemanticIfExpr(
                            condition=SemanticBinaryExpr(
                                op="ge",
                                left=ColumnExpr(column="amount"),
                                right=SemanticLiteralExpr(value=100),
                            ),
                            then_expr=SemanticLiteralExpr(value="High"),
                            else_expr=SemanticLiteralExpr(value="Low"),
                        ),
                    ),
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
                        name="avg_unit_revenue",
                        expr=DivideExpr(
                            numerator=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                            denominator=AggExpr(func="sum", column=ColumnExpr(column="quantity")),
                        ),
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
    )

    return ProjectBundle(
        ir=ProjectIR(name=name, etl=etl_ir, semantic=semantic_ir),
        data_tables={"products": products_df, "sales": sales_df},
    )


def pl_col_ref(name: str) -> Any:
    from rosettabular.ir import ColumnRefExpr

    return ColumnRefExpr(name=name)


def test_tmdl_pbip_headers_multiline_dax_and_partitions() -> None:
    tmdl_text = """
database database
\tcompatibilityLevel: 1550

model Model
\tculture: en-US

ref table sales

table sales
\tcolumn amount
\t\tdataType: double
\tcolumn tier = ```
\t\tIF(
\t\t\tsales[amount] >= 100,
\t\t\t"High",
\t\t\t"Low"
\t\t)
\t\t```
\t\tlineageTag: 1111-2222
\tmeasure total_amount =
\t\tSUM(
\t\t\tsales[amount]
\t\t)
\t\tformatString: #,##0.00
\tpartition sales-Partition = m
\t\tmode: import
\t\tsource =
\t\t\tlet
\t\t\t    Source = Parquet.Document(File.Contents("data/sales.parquet")),
\t\t\t    Filtered = Table.SelectRows(Source, each [amount] > 0)
\t\t\tin
\t\t\t    Filtered
"""
    sem = parse_tmdl(tmdl_text, source_name="sales.tmdl")
    assert len(sem.tables) == 1
    assert sem.tables[0].dimensions[0].name == "tier"
    assert sem.tables[0].measures[0].name == "total_amount"

    etl = parse_tmdl_partitions(tmdl_text, source_name="sales.tmdl")
    assert len(etl.pipelines) == 1
    assert etl.pipelines[0].name == "sales"
    assert len(etl.pipelines[0].steps) == 2


def test_datamashup_encode_decode_and_xlsx_embed(tmp_path: Path) -> None:
    m_code = (
        'let\n    Source = Parquet.Document(File.Contents("data/sales.parquet"))\nin\n    Source\n'
    )
    raw = encode_datamashup_bytes(m_code)
    assert decode_datamashup_bytes(raw) == m_code

    xlsx_path = tmp_path / "book.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "sales"
    ws.append(["id", "amount"])
    ws.append([1, 42.5])
    wb.save(xlsx_path)

    embed_m_into_xlsx(xlsx_path, m_code)
    assert extract_m_from_xlsx(xlsx_path) == m_code

    # Ensure openpyxl can still open the modified OOXML workbook.
    wb2 = openpyxl.load_workbook(xlsx_path, data_only=True)
    try:
        assert wb2.sheetnames == ["sales"]
        assert wb2["sales"]["B2"].value == 42.5
    finally:
        wb2.close()

    # Updating an existing DataMashup part replaces cleanly without duplication.
    m_code2 = 'let\n    Source = Csv.Document(File.Contents("data/sales.csv"))\nin\n    Source\n'
    embed_m_into_xlsx(xlsx_path, m_code2)
    assert extract_m_from_xlsx(xlsx_path) == m_code2


def test_pbip_python_pbip_roundtrip_and_main_exec(tmp_path: Path) -> None:
    bundle = _sample_bundle("demo_bi")
    pbip_dir = tmp_path / "pbip_src"
    pbip_file = write_pbip_project(bundle, pbip_dir)
    assert pbip_file.exists()

    loaded_pbip = read_pbip_project(pbip_file)
    assert loaded_pbip.ir.semantic == bundle.ir.semantic
    assert {p.name: p for p in loaded_pbip.ir.etl.pipelines} == {
        p.name: p for p in bundle.ir.etl.pipelines
    }
    assert set(loaded_pbip.data_tables.keys()) == {"products", "sales"}

    py_dir = tmp_path / "py_proj"
    write_python_project(loaded_pbip, py_dir)
    pipeline_py = (py_dir / "etl" / "pipeline.py").read_text(encoding="utf-8")
    ast.parse(pipeline_py)

    malloy_text = (py_dir / "semantic" / "model.malloy").read_text(encoding="utf-8")
    compile_malloy(malloy_text, workdir=py_dir)

    proc = subprocess.run(
        [sys.executable, str(py_dir / "main.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[ETL] sales: 4 rows" in proc.stdout
    assert "[DuckDB] sales.parquet: 4 rows" in proc.stdout

    loaded_py = read_python_project(py_dir)
    assert loaded_py.ir.semantic == bundle.ir.semantic
    assert {p.name: p for p in loaded_py.ir.etl.pipelines} == {
        p.name: p for p in bundle.ir.etl.pipelines
    }

    pbip_out_dir = tmp_path / "pbip_out"
    pbip_file2 = write_pbip_project(loaded_py, pbip_out_dir)
    loaded_pbip2 = read_pbip_project(pbip_file2)
    assert loaded_pbip2.ir.semantic == bundle.ir.semantic
    assert {p.name: p for p in loaded_pbip2.ir.etl.pipelines} == {
        p.name: p for p in bundle.ir.etl.pipelines
    }
    for tname, df in bundle.data_tables.items():
        assert loaded_pbip2.data_tables[tname].equals(df)


def test_pbit_python_pbit_roundtrip(tmp_path: Path) -> None:
    bundle = _sample_bundle("tmpl_demo")
    pbit_path = tmp_path / "model.pbit"
    write_pbit(bundle, pbit_path)

    with zipfile.ZipFile(pbit_path, mode="r") as zf:
        names = set(zf.namelist())
        assert {
            "[Content_Types].xml",
            "Version",
            "DataModelSchema",
            "DataMashup",
            "Report/Layout",
        }.issubset(names)
        schema_json = json.loads(zf.read("DataModelSchema").decode("utf-16-le"))
        assert schema_json["compatibilityLevel"] == 1550

    loaded_pbit = read_pbit(pbit_path)
    assert loaded_pbit.ir.semantic == bundle.ir.semantic
    assert {p.name: p for p in loaded_pbit.ir.etl.pipelines} == {
        p.name: p for p in bundle.ir.etl.pipelines
    }

    py_dir = tmp_path / "py_from_pbit"
    write_python_project(loaded_pbit, py_dir)
    loaded_py = read_python_project(py_dir)

    pbit_path2 = tmp_path / "model2.pbit"
    write_pbit(loaded_py, pbit_path2)
    loaded_pbit2 = read_pbit(pbit_path2)
    assert loaded_pbit2.ir.semantic == bundle.ir.semantic
    assert {p.name: p for p in loaded_pbit2.ir.etl.pipelines} == {
        p.name: p for p in bundle.ir.etl.pipelines
    }


def test_excel_python_excel_roundtrip_with_summary_and_mashup(tmp_path: Path) -> None:
    bundle = _sample_bundle("excel_demo")
    xlsx_path = tmp_path / "report.xlsx"
    write_notes: list[Any] = []
    write_excel_project(bundle, xlsx_path, diagnostics=write_notes)

    # v0.5: data sheets are real Excel tables and Summary measures that map onto
    # the formula safe subset are LIVE formulas; DivideExpr measures fall back to
    # static values (noted in the write diagnostics).
    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    try:
        assert "products" in wb.sheetnames
        assert "sales" in wb.sheetnames
        assert "Summary" in wb.sheetnames
        assert set(wb["products"].tables.keys()) == {"products"}
        assert set(wb["sales"].tables.keys()) == {"sales"}
        summary_rows = list(wb["Summary"].iter_rows(values_only=True))
        sales_net_amount = wb["sales"]["F2"].value
    finally:
        wb.close()

    assert summary_rows[0] == ("table", "measure", "value")
    summary_map = {(r[0], r[1]): r[2] for r in summary_rows[1:]}
    assert summary_map[("sales", "total_amount")] == "=SUM(sales[amount])"
    assert summary_map[("sales", "order_count")] == "=COUNT(sales[order_id])"
    assert summary_map[("sales", "east_sales")] == '=SUMIFS(sales[amount], sales[region], "East")'
    # DivideExpr (DAX DIVIDE semantics) is outside the formula subset -> static fallback.
    assert summary_map[("sales", "avg_unit_revenue")] == pytest.approx(350.0 / 6.0)
    # ETL AddColumnStep is written as a calculated-column formula cell.
    assert sales_net_amount == "=(sales[[#This Row],[amount]] * 1.1)"
    fallback_notes = [d for d in write_notes if d.code == "EXCEL_MEASURE_STATIC_FALLBACK"]
    assert len(fallback_notes) == 1
    assert "avg_unit_revenue" in fallback_notes[0].message

    loaded_xlsx = read_excel_project(xlsx_path)
    # Summary sheet must not be treated as a data table.
    assert set(loaded_xlsx.data_tables.keys()) == {"products", "sales"}
    assert {p.name: p for p in loaded_xlsx.ir.etl.pipelines} == {
        p.name: p for p in bundle.ir.etl.pipelines
    }
    # Live Summary formulas are imported back as semantic measures.
    loaded_sales = next(t for t in loaded_xlsx.ir.semantic.tables if t.name == "sales")
    assert {m.name for m in loaded_sales.measures} == {
        "total_amount",
        "order_count",
        "east_sales",
    }

    py_dir = tmp_path / "py_from_excel"
    write_python_project(loaded_xlsx, py_dir)
    loaded_py = read_python_project(py_dir)
    assert set(loaded_py.data_tables.keys()) == {"products", "sales"}
    assert {p.name: p for p in loaded_py.ir.etl.pipelines} == {
        p.name: p for p in bundle.ir.etl.pipelines
    }


class _FakePBIXRay:
    def __init__(
        self,
        *,
        tables: list[str],
        schema: pd.DataFrame,
        dax_columns: pd.DataFrame,
        dax_measures: pd.DataFrame,
        relationships: pd.DataFrame,
        power_query: pd.DataFrame,
        data: dict[str, pd.DataFrame],
    ) -> None:
        self.tables = tables
        self.schema = schema
        self.dax_columns = dax_columns
        self.dax_measures = dax_measures
        self.relationships = relationships
        self.power_query = power_query
        self._data = data

    def get_table(self, name: str) -> pd.DataFrame:
        return self._data[name]


def test_pbix_extractor_contract_and_forbidden_semantics(tmp_path: Path) -> None:
    # Ensure pbixray itself is importable in this environment.
    import pbixray  # pyright: ignore[reportMissingTypeStubs]

    assert hasattr(pbixray, "PBIXRay")

    fake = _FakePBIXRay(
        tables=["products", "sales", "LocalDateTable_abc"],
        schema=pd.DataFrame(
            [
                {"TableName": "products", "ColumnName": "product_id", "PandasDataType": "int64"},
                {"TableName": "products", "ColumnName": "category", "PandasDataType": "object"},
                {"TableName": "sales", "ColumnName": "product_id", "PandasDataType": "int64"},
                {"TableName": "sales", "ColumnName": "amount", "PandasDataType": "float64"},
                {"TableName": "sales", "ColumnName": "tier", "PandasDataType": "object"},
                {
                    "TableName": "LocalDateTable_abc",
                    "ColumnName": "Date",
                    "PandasDataType": "datetime64[ns]",
                },
            ]
        ),
        dax_columns=pd.DataFrame(
            [
                {
                    "TableName": "sales",
                    "ColumnName": "tier",
                    "Expression": 'IF(sales[amount] >= 100, "High", "Low")',
                }
            ]
        ),
        dax_measures=pd.DataFrame(
            [
                {
                    "TableName": "sales",
                    "Name": "total_amount",
                    "Expression": "SUM(sales[amount])",
                }
            ]
        ),
        relationships=pd.DataFrame(
            [
                {
                    "FromTableName": "sales",
                    "FromColumnName": "product_id",
                    "ToTableName": "products",
                    "ToColumnName": "product_id",
                    "CrossFilteringBehavior": "OneDirection",
                    "Cardinality": "M:1",
                    "IsActive": True,
                }
            ]
        ),
        power_query=pd.DataFrame(
            [
                {
                    "TableName": "sales",
                    "Expression": 'let\n    Source = Parquet.Document(File.Contents("data/sales.parquet"))\nin\n    Source',
                }
            ]
        ),
        data={
            "products": pd.DataFrame({"product_id": [1, 2], "category": ["Books", "Games"]}),
            "sales": pd.DataFrame({"product_id": [1, 2], "amount": [120.0, 40.0]}),
        },
    )

    bundle = extract_from_pbixray_model(fake, project_name="pbix_demo", source_name="demo.pbix")
    assert [t.name for t in bundle.ir.semantic.tables] == ["products", "sales"]
    assert "LocalDateTable_abc" not in bundle.data_tables
    assert bundle.ir.semantic.tables[1].columns[0].name == "product_id"
    # Calculated column must not be duplicated in base columns.
    assert all(c.name != "tier" for c in bundle.ir.semantic.tables[1].columns)
    assert len(bundle.ir.semantic.tables[1].dimensions) == 1
    assert len(bundle.ir.semantic.tables[1].measures) == 1
    assert len(bundle.ir.etl.pipelines) == 1

    # Can emit directly to Python project, PBIP, PBIT, and Excel.
    write_python_project(bundle, tmp_path / "py")
    write_pbip_project(bundle, tmp_path / "pbip")
    write_pbit(bundle, tmp_path / "out.pbit")
    write_excel_project(bundle, tmp_path / "out.xlsx")

    # Bidirectional relationship must raise UnsupportedSemanticsError.
    bad_rel = _FakePBIXRay(
        tables=["a", "b"],
        schema=pd.DataFrame(
            [
                {"TableName": "a", "ColumnName": "k", "PandasDataType": "int64"},
                {"TableName": "b", "ColumnName": "k", "PandasDataType": "int64"},
            ]
        ),
        dax_columns=pd.DataFrame([]),
        dax_measures=pd.DataFrame([]),
        relationships=pd.DataFrame(
            [
                {
                    "FromTableName": "a",
                    "FromColumnName": "k",
                    "ToTableName": "b",
                    "ToColumnName": "k",
                    "CrossFilteringBehavior": "BothDirections",
                    "Cardinality": "M:1",
                    "IsActive": True,
                }
            ]
        ),
        power_query=pd.DataFrame([]),
        data={},
    )
    with pytest.raises(UnsupportedSemanticsError) as exc_info:
        extract_from_pbixray_model(bad_rel, project_name="bad", source_name="bad.pbix")
    assert exc_info.value.diagnostic.code == "PBIX_UNSUPPORTED_CROSS_FILTER"


def test_cli_project_command_end_to_end(tmp_path: Path) -> None:
    bundle = _sample_bundle("cli_demo")
    pbip_dir = tmp_path / "src_pbip"
    write_pbip_project(bundle, pbip_dir)

    py_dir = tmp_path / "out_py"
    r1 = runner.invoke(
        app,
        ["project", "--input", str(pbip_dir), "--to", "python", "--output", str(py_dir)],
    )
    assert r1.exit_code == 0, r1.output
    assert (py_dir / "main.py").exists()

    pbit_out = tmp_path / "out.pbit"
    r2 = runner.invoke(
        app,
        ["project", "--input", str(py_dir), "--to", "pbit", "--output", str(pbit_out)],
    )
    assert r2.exit_code == 0, r2.output
    assert pbit_out.exists()

    xlsx_out = tmp_path / "out.xlsx"
    r3 = runner.invoke(
        app,
        ["project", "--input", str(py_dir), "--to", "excel", "--output", str(xlsx_out)],
    )
    assert r3.exit_code == 0, r3.output
    assert xlsx_out.exists()

    py_from_xlsx = tmp_path / "py_from_xlsx"
    r4 = runner.invoke(
        app,
        ["project", "--input", str(xlsx_out), "--to", "python", "--output", str(py_from_xlsx)],
    )
    assert r4.exit_code == 0, r4.output
    assert (py_from_xlsx / "data" / "sales.parquet").exists()

    pbix_out = tmp_path / "out.pbix"
    r_pbix = runner.invoke(
        app,
        [
            "project",
            "--input",
            str(py_dir),
            "--to",
            "pbix",
            "--output",
            str(pbix_out),
        ],
    )
    # .pbix writing goes through the optional pbix-mcp extra (installed in dev).
    # Environments without the extra get a PBIX_WRITE_DEPS_MISSING diagnostic.
    if r_pbix.exit_code != 0:
        assert "PBIX_WRITE_DEPS_MISSING" in r_pbix.output
    else:
        assert pbix_out.exists()
        pbixray = pytest.importorskip("pbixray")
        model = pbixray.PBIXRay(str(pbix_out))
        try:
            assert set(model.schema["TableName"].unique()) >= {"sales"}
        finally:
            close_fn = getattr(model, "close", None)
            if callable(close_fn):
                close_fn()


def test_python_project_with_spaced_table_names_roundtrip(tmp_path: Path) -> None:
    """Real-world table names containing spaces must yield runnable Python projects."""
    df = pl.DataFrame(
        {
            "order_id": [101, 102, 103],
            "amount": [120.0, 50.0, 180.0],
        }
    )
    bundle = ProjectBundle(
        ir=ProjectIR(name="supply_chain", etl=EtlIR(), semantic=SemanticIR()),
        data_tables={"Supply Analytics": df},
    )

    py_dir = tmp_path / "py_proj"
    write_python_project(bundle, py_dir)

    pipeline_py = (py_dir / "etl" / "pipeline.py").read_text(encoding="utf-8")
    # Previously this produced invalid Python ("Supply Analytics = (...");
    # it must now parse, execute, and roundtrip through the registry.
    ast.parse(pipeline_py)
    assert "_rosettabular_pipeline_names" in pipeline_py
    assert (py_dir / "data" / "Supply Analytics.parquet").exists()

    proc = subprocess.run(
        [sys.executable, str(py_dir / "main.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[ETL]" in proc.stdout
    assert "[DuckDB] Supply Analytics.parquet: 3 rows" in proc.stdout

    loaded_py = read_python_project(py_dir)
    assert [p.name for p in loaded_py.ir.etl.pipelines] == ["Supply Analytics"]
    assert set(loaded_py.data_tables.keys()) == {"Supply Analytics"}
    assert loaded_py.data_tables["Supply Analytics"].shape == df.shape
