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


def test_path_traversal_protection_and_windows_path_bundle_helpers(tmp_path: Path) -> None:
    from rosettabular.ir import RosettabularError
    from rosettabular.projects.bundle import ensure_bundle_layers, safe_child_path

    for unsafe in ["", ".", "..", "../escape.parquet", "a/b.parquet", r"a\b.parquet", "x\x00y"]:
        with pytest.raises(RosettabularError) as exc_info:
            safe_child_path(tmp_path, unsafe, label="table")
        assert exc_info.value.diagnostic.code == "IO_UNSAFE_PATH"

    # write_python_project and write_pbip_project reject traversal table/project names.
    evil_df = pl.DataFrame({"a": [1]})
    evil_bundle = ProjectBundle(
        ir=ProjectIR(name="ok"),
        data_tables={"../evil": evil_df},
    )
    with pytest.raises(RosettabularError) as py_exc:
        write_python_project(evil_bundle, tmp_path / "py_out")
    assert py_exc.value.diagnostic.code == "IO_UNSAFE_PATH"

    with pytest.raises(RosettabularError) as pbip_exc:
        write_pbip_project(evil_bundle, tmp_path / "pbip_out")
    assert pbip_exc.value.diagnostic.code == "IO_UNSAFE_PATH"

    evil_proj_bundle = ProjectBundle(ir=ProjectIR(name="../evil_proj"), data_tables={"ok": evil_df})
    with pytest.raises(RosettabularError) as proj_exc:
        write_pbip_project(evil_proj_bundle, tmp_path / "pbip_out2")
    assert proj_exc.value.diagnostic.code == "IO_UNSAFE_PATH"

    # Windows backslash path stem resolution + column inference via matched table name.
    win_bundle = ProjectBundle(
        ir=ProjectIR(
            name="win",
            semantic=SemanticIR(
                tables=(TableIR(name="SalesView", source_path=r"C:\data\sales_raw.parquet"),)
            ),
        ),
        data_tables={"sales_raw": pl.DataFrame({"amount": [10.0, 20.0]})},
    )
    norm = ensure_bundle_layers(win_bundle, data_dir_prefix="data")
    assert norm.ir.semantic.tables[0].source_path == "data/sales_raw.parquet"
    assert [c.name for c in norm.ir.semantic.tables[0].columns] == ["amount"]


def test_pbix_extractor_inactive_zero_calc_col_drop_and_empty_schema(tmp_path: Path) -> None:
    from rosettabular.ir import ParseError
    from rosettabular.projects import read_pbix

    fake = _FakePBIXRay(
        tables=["products", "sales", "empty_tbl"],
        schema=pd.DataFrame(
            [
                {"TableName": "products", "ColumnName": "product_id", "PandasDataType": "int64"},
                {"TableName": "sales", "ColumnName": "product_id", "PandasDataType": "int64"},
                {"TableName": "sales", "ColumnName": "amount", "PandasDataType": "float64"},
                {"TableName": "sales", "ColumnName": "tier", "PandasDataType": "object"},
                {"TableName": "empty_tbl", "ColumnName": "id", "PandasDataType": "int64"},
                {"TableName": "empty_tbl", "ColumnName": "price", "PandasDataType": "float64"},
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
                    "Name": "tier_count",
                    "Expression": "COUNT(sales[tier])",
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
                    "CrossFilteringBehavior": "BothDirections",
                    "Cardinality": "M:M",
                    "IsActive": 0,
                }
            ]
        ),
        power_query=pd.DataFrame([]),
        data={
            "products": pd.DataFrame({"product_id": [1, 2]}),
            # Simulate pbixray returning the calculated column 'tier' inside get_table().
            "sales": pd.DataFrame(
                {"product_id": [1, 2], "amount": [120.0, 40.0], "tier": ["High", "Low"]}
            ),
            "empty_tbl": pd.DataFrame({"id": [None, None], "price": [None, None]}),
        },
    )

    bundle = extract_from_pbixray_model(fake, project_name="edge_pbix", source_name="edge.pbix")
    # IsActive=0 relationship skipped cleanly (no BothDirections/M:M error).
    assert bundle.ir.semantic.relationships == ()
    # Calculated column 'tier' dropped from data_tables so Parquet doesn't collide with Malloy dimension.
    assert "tier" not in bundle.data_tables["sales"].columns
    # Measure referencing calculated column 'tier' parsed cleanly via known_cols.
    sales_tbl = next(t for t in bundle.ir.semantic.tables if t.name == "sales")
    assert [m.name for m in sales_tbl.measures] == ["tier_count"]
    # All-null table preserves base column Polars schema instead of becoming pl.Null.
    assert bundle.data_tables["empty_tbl"].schema["id"] == pl.Int64
    assert bundle.data_tables["empty_tbl"].schema["price"] == pl.Float64

    # Corrupt .pbix raises ParseError("PBIX_READ_ERROR").
    corrupt = tmp_path / "bad.pbix"
    corrupt.write_bytes(b"not a pbix")
    with pytest.raises(ParseError) as err:
        read_pbix(corrupt)
    assert err.value.diagnostic.code == "PBIX_READ_ERROR"


def test_excel_edge_cases_read_and_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import datetime as dt

    from openpyxl.worksheet.table import Table, TableStyleInfo

    from rosettabular.ir import Diagnostic, EmitError, LiteralTableStep, ParseError
    from rosettabular.projects import excel_project

    # 1) Mixed types, date+datetime promotion, stray right cell, totalsRowCount, headerRowCount=0,
    # and sheet title differing from ListObject displayName.
    edge_xlsx = tmp_path / "edge.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "RawSheet"
    ws.append(["id", "mixed_str", "bool_int", "when", "amount"])
    ws.append([1, 42, True, dt.date(2026, 1, 1), 10.0])
    ws.append([2, "hello", 1, dt.datetime(2026, 1, 2, 15, 45), 20.0])
    ws.append(["Total", None, None, None, 30.0])
    # Stray cell far to the right must not drop the sheet.
    ws["G2"] = "stray note"
    tbl = Table(displayName="SalesTbl", ref="A1:E4")
    tbl.totalsRowCount = 1
    tbl.tableStyleInfo = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
    ws.add_table(tbl)

    # Sheet with headerRowCount=0 table.
    ws_nohdr = wb.create_sheet("NoHeader")
    ws_nohdr.append(["a", "b"])
    ws_nohdr.append([1, 2])
    nohdr_tbl = Table(displayName="NoHdrTbl", ref="A1:B2")
    nohdr_tbl.headerRowCount = 0
    ws_nohdr.add_table(nohdr_tbl)

    sum_ws = wb.create_sheet("Summary")
    sum_ws.append(["table", "measure", "value"])
    sum_ws.append(["SalesTbl", "total_amt", "=SUM(SalesTbl[amount])"])
    wb.save(edge_xlsx)
    wb.close()

    loaded = read_excel_project(edge_xlsx)
    assert "SalesTbl" in loaded.data_tables
    df = loaded.data_tables["SalesTbl"]
    # Totals row excluded -> only 2 data rows.
    assert df.height == 2
    assert df.schema["mixed_str"] == pl.String
    assert df["mixed_str"].to_list() == ["42", "hello"]
    assert df.schema["bool_int"] == pl.String
    assert df.schema["when"] == pl.Datetime
    assert df["when"].to_list() == [
        dt.datetime(2026, 1, 1, 0, 0),
        dt.datetime(2026, 1, 2, 15, 45),
    ]
    # Summary measure attached cleanly via displayName key.
    sales_tbl = next(t for t in loaded.ir.semantic.tables if t.name == "SalesTbl")
    assert [m.name for m in sales_tbl.measures] == ["total_amt"]
    # headerRowCount=0 emitted layout-skipped warning.
    assert any(d.code == "EXCEL_FORMULA_TABLE_LAYOUT_SKIPPED" for d in loaded.ir.diagnostics)

    # 2) Anonymous single-table LiteralTableStep recovers table name.
    lit_xlsx = tmp_path / "literal.xlsx"
    lit_bundle = ProjectBundle(
        ir=ProjectIR(
            name="lit",
            etl=EtlIR(
                pipelines=(
                    EtlPipeline(
                        name="OnlyTable",
                        steps=(
                            LiteralTableStep(
                                op="literal_table",
                                columns=("k",),
                                rows=(("a",), ("b",)),
                            ),
                        ),
                    ),
                )
            ),
        ),
        data_tables={"OnlyTable": pl.DataFrame({"k": ["a", "b"]})},
    )
    write_excel_project(lit_bundle, lit_xlsx)
    lit_loaded = read_excel_project(lit_xlsx)
    assert [p.name for p in lit_loaded.ir.etl.pipelines] == ["OnlyTable"]

    # 3) Write validations: Summary collision, invalid chars, >31 chars.
    with pytest.raises(EmitError) as sum_exc:
        write_excel_project(
            ProjectBundle(
                ir=ProjectIR(name="x"), data_tables={"Summary": pl.DataFrame({"a": [1]})}
            ),
            tmp_path / "reserved.xlsx",
        )
    assert sum_exc.value.diagnostic.code == "EXCEL_RESERVED_SHEET_NAME"

    for bad_name in ["a/b", "bad*name", "x" * 32]:
        with pytest.raises(EmitError) as inv_exc:
            write_excel_project(
                ProjectBundle(
                    ir=ProjectIR(name="x"), data_tables={bad_name: pl.DataFrame({"a": [1]})}
                ),
                tmp_path / "invalid.xlsx",
            )
        assert inv_exc.value.diagnostic.code == "EXCEL_INVALID_SHEET_NAME"

    # 4) Leading '=' string safety, tz-aware datetime normalization, duplicate AddColumnStep
    # (keeps final), and skipping calculated columns referencing missing columns.
    jst = dt.timezone(dt.timedelta(hours=9))
    eq_df = pl.DataFrame(
        {
            "note": ["=SUM(A1:A2)", "plain"],
            "amount": [10.0, 20.0],
            "ts": pl.Series(
                [
                    dt.datetime(2026, 3, 1, 9, 0, tzinfo=jst),
                    dt.datetime(2026, 3, 2, 9, 0, tzinfo=jst),
                ],
                dtype=pl.Datetime("us", time_zone="UTC"),
            ),
        }
    )
    eq_bundle = ProjectBundle(
        ir=ProjectIR(
            name="eq_demo",
            etl=EtlIR(
                pipelines=(
                    EtlPipeline(
                        name="items",
                        steps=(
                            SourceStep(op="source", format="parquet", path="data/items.parquet"),
                            AddColumnStep(
                                op="add_column",
                                name="bonus",
                                expr=BinaryExpr(
                                    op="mul", left=pl_col_ref("amount"), right=LiteralExpr(value=2)
                                ),
                            ),
                            AddColumnStep(
                                op="add_column",
                                name="bonus",
                                expr=BinaryExpr(
                                    op="mul", left=pl_col_ref("amount"), right=LiteralExpr(value=3)
                                ),
                            ),
                            AddColumnStep(
                                op="add_column",
                                name="ghost_calc",
                                expr=BinaryExpr(
                                    op="add",
                                    left=pl_col_ref("missing_col"),
                                    right=LiteralExpr(value=1),
                                ),
                            ),
                        ),
                    ),
                )
            ),
        ),
        data_tables={"items": eq_df},
    )
    eq_xlsx = tmp_path / "eq.xlsx"
    write_notes: list[Diagnostic] = []
    write_excel_project(eq_bundle, eq_xlsx, diagnostics=write_notes)

    assert any(d.code == "EXCEL_TIMEZONE_NORMALIZED" for d in write_notes)
    assert any(
        d.code == "EXCEL_FORMULA_COLUMN_SKIPPED" and "missing_col" in d.message for d in write_notes
    )

    wb_f = openpyxl.load_workbook(eq_xlsx, data_only=False)
    try:
        c_f = wb_f["items"]["A2"]
        assert c_f.data_type == "s"
        assert c_f.value == "=SUM(A1:A2)"
        # Duplicate AddColumnStep emitted final expression (* 3), not (* 2).
        assert wb_f["items"]["D1"].value == "bonus"
        assert wb_f["items"]["D2"].value == "=(items[[#This Row],[amount]] * 3)"
        assert wb_f["items"]["E1"].value is None
    finally:
        wb_f.close()

    wb_v = openpyxl.load_workbook(eq_xlsx, data_only=True)
    try:
        assert wb_v["items"]["A2"].value == "=SUM(A1:A2)"
    finally:
        wb_v.close()

    # 5) Atomic write: failed embed_m_into_xlsx leaves no partial file behind.
    def _boom_embed(_path: object, _m: str) -> None:
        raise RuntimeError("embed boom")

    monkeypatch.setattr(excel_project, "embed_m_into_xlsx", _boom_embed)
    partial_target = tmp_path / "atomic_fail.xlsx"
    with pytest.raises(RuntimeError, match="embed boom"):
        write_excel_project(eq_bundle, partial_target, diagnostics=[])
    assert not partial_target.exists()
    assert not list(tmp_path.glob("*.xlsx.tmp"))

    # 6) _quote_malloy_ident quotes reserved keywords.
    assert excel_project._quote_malloy_ident("order") == "`order`"
    assert excel_project._quote_malloy_ident("source") == "`source`"
    assert excel_project._quote_malloy_ident("year") == "`year`"
    assert excel_project._quote_malloy_ident("revenue") == "revenue"

    # 7) Corrupt Excel raises ParseError("EXCEL_READ_ERROR").
    bad_xlsx = tmp_path / "bad.xlsx"
    bad_xlsx.write_bytes(b"corrupt")
    with pytest.raises(ParseError) as bad_exc:
        read_excel_project(bad_xlsx)
    assert bad_exc.value.diagnostic.code == "EXCEL_READ_ERROR"


def test_datamashup_exact_tag_and_error_wrapping(tmp_path: Path) -> None:
    import base64

    from rosettabular.ir import ParseError

    # CustomDataMashup must NOT be mistaken for real DataMashup.
    xlsx_path = tmp_path / "custom_xml.xlsx"
    wb = openpyxl.Workbook()
    wb.save(xlsx_path)
    wb.close()
    with zipfile.ZipFile(xlsx_path, mode="a") as zf:
        zf.writestr(
            "customXml/item1.xml",
            '<?xml version="1.0" encoding="utf-8"?><CustomDataMashup>notbase64!!!</CustomDataMashup>',
        )
    assert extract_m_from_xlsx(xlsx_path) is None

    # Corrupt inner UTF-8 or bad zip raises ParseError.
    with pytest.raises(ParseError):
        decode_datamashup_bytes(b"\x00\x00\x00\x00\x04\x00\x00\x00\xff\xff\xff\xff")

    corrupt_zip = tmp_path / "corrupt_mashup.xlsx"
    corrupt_zip.write_bytes(b"not-a-zip")
    with pytest.raises(ParseError) as zip_exc:
        extract_m_from_xlsx(corrupt_zip)
    assert zip_exc.value.diagnostic.code == "DATAMASHUP_BAD_ZIP"

    # Invalid base64 in real DataMashup element raises ParseError.
    bad_b64_xlsx = tmp_path / "bad_b64.xlsx"
    wb2 = openpyxl.Workbook()
    wb2.save(bad_b64_xlsx)
    wb2.close()
    with zipfile.ZipFile(bad_b64_xlsx, mode="a") as zf:
        zf.writestr(
            "customXml/item1.xml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<DataMashup xmlns="http://schemas.microsoft.com/DataMashup">'
            + base64.b64encode(b"short").decode("ascii")
            + "</DataMashup>",
        )
    with pytest.raises(ParseError):
        extract_m_from_xlsx(bad_b64_xlsx)


def test_pbit_pbip_python_edge_cases_and_cli_fixes(tmp_path: Path) -> None:
    from rosettabular.ir import LiteralTableStep, ParseError

    # --- PBIT edge cases ---
    # 1) No ETL pipelines -> [Content_Types].xml omits /DataMashup override.
    empty_pbit = tmp_path / "empty.pbit"
    write_pbit(ProjectBundle(ir=ProjectIR(name="empty")), empty_pbit)
    with zipfile.ZipFile(empty_pbit, mode="r") as zf:
        ct_xml = zf.read("[Content_Types].xml").decode("utf-8")
        assert "/DataMashup" not in ct_xml

    # 2) PBIT staging query merged from DataMashup + system table & inactive rel filtered + calc col in known_cols.
    staging_bundle = ProjectBundle(
        ir=ProjectIR(
            name="staged",
            etl=EtlIR(
                pipelines=(
                    EtlPipeline(
                        name="staging_raw",
                        steps=(SourceStep(op="source", format="parquet", path="data/raw.parquet"),),
                    ),
                    EtlPipeline(
                        name="sales",
                        steps=(
                            SourceStep(op="source", format="parquet", path="data/sales.parquet"),
                            JoinStep(
                                op="join",
                                right_pipeline="staging_raw",
                                left_on=("id",),
                                right_on=("id",),
                                how="left",
                                right_columns=("tag",),
                            ),
                        ),
                    ),
                )
            ),
            semantic=SemanticIR(
                tables=(
                    TableIR(
                        name="sales",
                        source_path="data/sales.parquet",
                        columns=(
                            ColumnIR(name="id", data_type="int64"),
                            ColumnIR(name="amount", data_type="float64"),
                        ),
                        dimensions=(
                            DimensionIR(
                                name="double_amt",
                                expr=SemanticBinaryExpr(
                                    op="mul",
                                    left=ColumnExpr(column="amount"),
                                    right=SemanticLiteralExpr(value=2),
                                ),
                            ),
                        ),
                        measures=(
                            MeasureIR(
                                name="sum_double",
                                expr=AggExpr(func="sum", column=ColumnExpr(column="double_amt")),
                            ),
                        ),
                    ),
                )
            ),
        )
    )
    staged_pbit = tmp_path / "staged.pbit"
    write_pbit(staging_bundle, staged_pbit)
    loaded_staged_pbit = read_pbit(staged_pbit)
    assert {p.name for p in loaded_staged_pbit.ir.etl.pipelines} == {"staging_raw", "sales"}

    # 3) PBIT rejects non-M:1 cardinality, skips LocalDateTable & inactive rels, wraps corrupt zip.
    bad_card_pbit = tmp_path / "bad_card.pbit"
    schema_bad_card = {
        "name": "bad_card",
        "model": {
            "tables": [
                {"name": "LocalDateTable_1", "columns": [{"name": "d", "dataType": "binary"}]},
                {"name": "a", "columns": [{"name": "k", "dataType": "int64"}]},
                {"name": "b", "columns": [{"name": "k", "dataType": "int64"}]},
            ],
            "relationships": [
                {
                    "fromTable": "a",
                    "fromColumn": "k",
                    "toTable": "b",
                    "toColumn": "k",
                    "fromCardinality": "many",
                    "toCardinality": "many",
                }
            ],
        },
    }
    with zipfile.ZipFile(bad_card_pbit, mode="w") as zf:
        zf.writestr("DataModelSchema", json.dumps(schema_bad_card).encode("utf-16-le"))
    with pytest.raises(UnsupportedSemanticsError) as card_exc:
        read_pbit(bad_card_pbit)
    assert card_exc.value.diagnostic.code == "PBIT_UNSUPPORTED_CARDINALITY"

    corrupt_pbit = tmp_path / "corrupt.pbit"
    corrupt_pbit.write_bytes(b"corrupt")
    with pytest.raises(ParseError) as pbit_err:
        read_pbit(corrupt_pbit)
    assert pbit_err.value.diagnostic.code == "PBIT_BAD_ZIP"

    # --- PBIP edge cases ---
    # 1) Staging ETL pipeline roundtrips via definition/expressions.tmdl + multi-line DAX fencing.
    pbip_staged_dir = tmp_path / "pbip_staged"
    pbip_staged_file = write_pbip_project(staging_bundle, pbip_staged_dir)
    exprs_tmdl = pbip_staged_dir / "staged.SemanticModel" / "definition" / "expressions.tmdl"
    assert exprs_tmdl.exists()
    loaded_staged_pbip = read_pbip_project(pbip_staged_file)
    assert {p.name for p in loaded_staged_pbip.ir.etl.pipelines} == {"staging_raw", "sales"}

    # 2) UTF-8 BOM in .tmdl and LiteralTableStep fallback data load + rejecting escaping source path.
    lit_pbip_dir = tmp_path / "pbip_lit"
    lit_bundle = ProjectBundle(
        ir=ProjectIR(
            name="lit_pbip",
            etl=EtlIR(
                pipelines=(
                    EtlPipeline(
                        name="manual",
                        steps=(
                            LiteralTableStep(
                                op="literal_table",
                                columns=("label",),
                                rows=(("line1\nline2",),),
                            ),
                        ),
                    ),
                )
            ),
            semantic=SemanticIR(
                tables=(
                    TableIR(
                        name="manual",
                        source_path="",
                        columns=(ColumnIR(name="label", data_type="string"),),
                        dimensions=(
                            DimensionIR(
                                name="multiline_lit",
                                expr=SemanticLiteralExpr(value="hello\nworld"),
                            ),
                        ),
                    ),
                )
            ),
        ),
        data_tables={"manual": pl.DataFrame({"label": ["line1\nline2"]})},
    )
    lit_pbip_file = write_pbip_project(lit_bundle, lit_pbip_dir)
    tmdl_path = lit_pbip_dir / "lit_pbip.SemanticModel" / "definition" / "tables" / "manual.tmdl"
    tmdl_text = tmdl_path.read_text(encoding="utf-8")
    assert "```" in tmdl_text
    # Rewrite with UTF-8 BOM to verify BOM-safe reading.
    tmdl_path.write_bytes(b"\xef\xbb\xbf" + tmdl_text.encode("utf-8"))
    loaded_lit_pbip = read_pbip_project(lit_pbip_file)
    assert "manual" in loaded_lit_pbip.data_tables
    assert loaded_lit_pbip.data_tables["manual"]["label"].to_list() == ["line1\nline2"]

    # _try_load_source_data rejects absolute and escaping paths.
    from rosettabular.projects.pbip_project import _try_load_source_data

    outside_pq = tmp_path / "outside.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(outside_pq)
    assert _try_load_source_data(str(outside_pq), lit_pbip_dir) is None
    assert _try_load_source_data("../outside.parquet", lit_pbip_dir) is None

    # --- Python project edge cases ---
    # 1) Empty bundle writes '# No ETL pipelines\n' and roundtrips cleanly.
    empty_py = tmp_path / "empty_py"
    write_python_project(ProjectBundle(ir=ProjectIR(name="empty_py")), empty_py)
    assert (empty_py / "etl" / "pipeline.py").read_text(encoding="utf-8") == "# No ETL pipelines\n"
    loaded_empty_py = read_python_project(empty_py)
    assert loaded_empty_py.ir.etl.pipelines == ()

    # 2) main.py handles Parquet filenames containing single quotes cleanly.
    quote_py = tmp_path / "quote_py"
    write_python_project(
        ProjectBundle(
            ir=ProjectIR(name="quote_demo"),
            data_tables={"sales's": pl.DataFrame({"id": [1, 2]})},
        ),
        quote_py,
    )
    proc = subprocess.run(
        [sys.executable, str(quote_py / "main.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[DuckDB] sales's.parquet: 2 rows" in proc.stdout

    # 3) read_python_project validates directory existence and pyproject.toml syntax.
    with pytest.raises(ParseError) as miss_py:
        read_python_project(tmp_path / "no_such_py")
    assert miss_py.value.diagnostic.code == "PYTHON_PROJECT_NOT_FOUND"

    bad_toml_dir = tmp_path / "bad_toml"
    bad_toml_dir.mkdir()
    (bad_toml_dir / "pyproject.toml").write_text("[project\nbroken", encoding="utf-8")
    with pytest.raises(ParseError) as toml_exc:
        read_python_project(bad_toml_dir)
    assert toml_exc.value.diagnostic.code == "PYTHON_INVALID_PYPROJECT"

    # --- CLI fixes ---
    # 1) excel-to-parquet --sheet 2024 resolves numeric sheet name.
    num_xlsx = tmp_path / "num_sheet.xlsx"
    wb_num = openpyxl.Workbook()
    ws_num = wb_num.active
    assert ws_num is not None
    ws_num.title = "2024"
    ws_num.append(["k"])
    ws_num.append([7])
    wb_num.save(num_xlsx)
    wb_num.close()
    num_pq = tmp_path / "num_sheet.parquet"
    r_num = runner.invoke(
        app,
        ["excel-to-parquet", str(num_xlsx), str(num_pq), "--sheet", "2024"],
    )
    assert r_num.exit_code == 0, r_num.output
    assert pl.read_parquet(num_pq)["k"].to_list() == [7]

    # 2) validate --format malloy on <py_dir>/semantic/model.malloy uses project root as workdir.
    val_py = tmp_path / "val_py"
    write_python_project(_sample_bundle("val_demo"), val_py)
    r_val = runner.invoke(
        app,
        ["validate", "--format", "malloy", "--input", str(val_py / "semantic" / "model.malloy")],
    )
    assert r_val.exit_code == 0, r_val.output

    # 3) Passing a directory to transpile / validate gives clean CLI error (no traceback).
    r_dir = runner.invoke(
        app,
        ["transpile", "--from", "m", "--to", "polars", "--input", str(tmp_path)],
    )
    assert r_dir.exit_code != 0
    assert "not a file" in r_dir.output

    # 4) project --to excel echoes warning diagnostics cleanly without Python UserWarning traceback.
    diag_xlsx = tmp_path / "diag_cli.xlsx"
    r_diag = runner.invoke(
        app,
        ["project", "--input", str(val_py), "--to", "excel", "--output", str(diag_xlsx)],
    )
    assert r_diag.exit_code == 0, r_diag.output
    assert "[EXCEL_MEASURE_STATIC_FALLBACK]" in r_diag.output
    assert "UserWarning" not in r_diag.output


def test_cli_validate_malloy_generated_python_project_and_non_clobber(tmp_path: Path) -> None:
    """CLI validate works on generated Python project and never overwrites model.malloy."""
    py_dir = tmp_path / "py_val"
    write_python_project(_sample_bundle("val_non_clobber"), py_dir)
    model_path = py_dir / "semantic" / "model.malloy"
    original_bytes = model_path.read_bytes()

    r1 = runner.invoke(app, ["validate", "--format", "malloy", "--input", str(model_path)])
    assert r1.exit_code == 0, r1.output

    other_path = py_dir / "semantic" / "other.malloy"
    other_path.write_text(
        "source: products_copy is duckdb.table('data/products.parquet')\n",
        encoding="utf-8",
    )
    r2 = runner.invoke(app, ["validate", "--format", "malloy", "--input", str(other_path)])
    assert r2.exit_code == 0, r2.output
    assert model_path.read_bytes() == original_bytes
    assert not list(py_dir.glob(".rosettabular_tmp_*.malloy"))
    assert not list((py_dir / "semantic").glob(".rosettabular_tmp_*.malloy"))


def test_excel_write_cross_table_sumifs_falls_back_to_static(tmp_path: Path) -> None:
    """Cross-table FilteredExpr measures must fall back to static values instead of broken SUMIFS."""
    base = _sample_bundle("cross_table_excel")
    cross_measure = MeasureIR(
        name="books_sales",
        expr=FilteredExpr(
            expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
            filters=(
                SemanticBinaryExpr(
                    op="eq",
                    left=ColumnExpr(column="category", table="products"),
                    right=SemanticLiteralExpr(value="Books"),
                ),
            ),
        ),
    )
    updated_tables = tuple(
        TableIR(
            name=t.name,
            source_path=t.source_path,
            columns=t.columns,
            primary_key=t.primary_key,
            dimensions=t.dimensions,
            measures=(*t.measures, cross_measure) if t.name == "sales" else t.measures,
        )
        for t in base.ir.semantic.tables
    )
    bundle = ProjectBundle(
        ir=ProjectIR(
            name=base.ir.name,
            etl=base.ir.etl,
            semantic=SemanticIR(
                tables=updated_tables, relationships=base.ir.semantic.relationships
            ),
        ),
        data_tables=base.data_tables,
    )
    xlsx_path = tmp_path / "cross_table.xlsx"
    notes: list[Any] = []
    write_excel_project(bundle, xlsx_path, diagnostics=notes)

    fallbacks = [d for d in notes if d.code == "EXCEL_MEASURE_STATIC_FALLBACK"]
    assert any("books_sales" in d.message for d in fallbacks), notes

    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    try:
        summary_map = {
            (r[0], r[1]): r[2] for r in wb["Summary"].iter_rows(min_row=2, values_only=True)
        }
    finally:
        wb.close()
    assert isinstance(summary_map[("sales", "books_sales")], (int, float))
    assert summary_map[("sales", "books_sales")] == pytest.approx(300.0)


def test_pbix_extractor_reads_auxiliary_m_parameters_and_skips_scalar_params() -> None:
    """m_parameters M let queries are imported; IsParameterQuery scalar params are skipped."""
    fake = _FakePBIXRay(
        tables=["sales"],
        schema=pd.DataFrame(
            [{"TableName": "sales", "ColumnName": "amount", "PandasDataType": "float64"}]
        ),
        dax_columns=pd.DataFrame([]),
        dax_measures=pd.DataFrame([]),
        relationships=pd.DataFrame([]),
        power_query=pd.DataFrame(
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
        ),
        data={"sales": pd.DataFrame({"amount": [10.0]})},
    )
    fake.m_parameters = pd.DataFrame(  # type: ignore[attr-defined]
        [
            {
                "ParameterName": "staging_helper",
                "Expression": (
                    "let\n"
                    '    Source = Csv.Document(File.Contents("data/staging.csv"))\n'
                    "in\n"
                    "    Source"
                ),
            },
            {
                "ParameterName": "sales",
                "Expression": (
                    'let\n    Source = Csv.Document(File.Contents("data/dup.csv"))\nin\n    Source'
                ),
            },
            {
                "ParameterName": "DataFolder",
                "Expression": (
                    '"C:\\\\data" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]'
                ),
            },
        ]
    )

    bundle = extract_from_pbixray_model(fake, project_name="expr_demo", source_name="expr.pbix")
    assert [p.name for p in bundle.ir.etl.pipelines] == ["sales", "staging_helper"]
    sales_pipe = bundle.ir.etl.pipelines[0]
    assert isinstance(sales_pipe.steps[0], SourceStep)
    assert sales_pipe.steps[0].format == "parquet"
    helper_pipe = bundle.ir.etl.pipelines[1]
    assert isinstance(helper_pipe.steps[0], SourceStep)
    assert helper_pipe.steps[0].format == "csv"
