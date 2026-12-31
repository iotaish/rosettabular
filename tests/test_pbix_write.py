"""Tests for .pbix writing via the optional pbix-mcp extra (issue #8).

Verification strategy: generated files are read back with two independent
readers — ``pbixray`` (metadata: schema / measures / relationships) and
pbix-mcp's own ``ModelReader`` (data rows). Note a known cross-reader caveat:
pbixray decodes a null in a Boolean column as ``True`` for files written by
pbix-mcp 0.9.x, while pbix-mcp's own reader returns ``None``. Data assertions
therefore use ModelReader; the final arbiter is Power BI Desktop on Windows
(manual checklist, see issue #8).
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from pathlib import Path
from typing import Protocol, cast

import polars as pl
import pytest

from rosettabular.ir import (
    AddColumnStep,
    AggExpr,
    BinaryExpr,
    CastColumnsStep,
    ColumnCast,
    ColumnExpr,
    ColumnIR,
    ColumnRefExpr,
    Diagnostic,
    DimensionIR,
    DivideExpr,
    EtlIR,
    EtlPipeline,
    FilterRowsStep,
    LiteralExpr,
    MeasureIR,
    ProjectIR,
    RelationshipIR,
    SemanticBinaryExpr,
    SemanticFuncExpr,
    SemanticIfExpr,
    SemanticIR,
    SemanticIsNullExpr,
    SemanticLiteralExpr,
    SourceStep,
    SwitchCase,
    SwitchExpr,
    TableIR,
)
from rosettabular.projects import ProjectBundle, audit_project, read_pbix, write_pbix_project

pbix_mcp = pytest.importorskip("pbix_mcp", reason="optional 'pbix' extra not installed")
pbixray = pytest.importorskip("pbixray")


def _sample_bundle() -> ProjectBundle:
    """Bundle exercising all seven data types, nulls, measures, and a relationship."""
    products_df = pl.DataFrame(
        {
            "product_id": pl.Series([1, 2], dtype=pl.Int64),
            "product_name": pl.Series(["Atlas", None], dtype=pl.String),
            "price": pl.Series([12.5, None], dtype=pl.Float64),
            "cost": pl.Series([Decimal("3.25"), None], dtype=pl.Decimal(18, 4)),
            "in_stock": pl.Series([True, None], dtype=pl.Boolean),
            "released": pl.Series([dt.date(2024, 1, 1), None], dtype=pl.Date),
            "updated_at": pl.Series([dt.datetime(2024, 1, 1, 12, 30), None], dtype=pl.Datetime),
        }
    )
    sales_df = pl.DataFrame(
        {
            "order_id": pl.Series([101, 102], dtype=pl.Int64),
            "product_id": pl.Series([1, 2], dtype=pl.Int64),
            "amount": pl.Series([120.0, 50.0], dtype=pl.Float64),
        }
    )
    semantic = SemanticIR(
        tables=(
            TableIR(
                name="products",
                source_path="data/products.parquet",
                columns=(
                    ColumnIR(name="product_id", data_type="int64"),
                    ColumnIR(name="product_name", data_type="string"),
                    ColumnIR(name="price", data_type="float64"),
                    ColumnIR(name="cost", data_type="decimal"),
                    ColumnIR(name="in_stock", data_type="bool"),
                    ColumnIR(name="released", data_type="date"),
                    ColumnIR(name="updated_at", data_type="datetime"),
                ),
                dimensions=(
                    DimensionIR(
                        name="price_label",
                        expr=ColumnExpr(kind="column", column="product_name"),
                    ),
                ),
            ),
            TableIR(
                name="sales",
                source_path="data/sales.parquet",
                columns=(
                    ColumnIR(name="order_id", data_type="int64"),
                    ColumnIR(name="product_id", data_type="int64"),
                    ColumnIR(name="amount", data_type="float64"),
                ),
                measures=(
                    MeasureIR(
                        name="Total Amount",
                        expr=AggExpr(
                            kind="agg",
                            func="sum",
                            column=ColumnExpr(kind="column", column="amount"),
                        ),
                    ),
                    MeasureIR(
                        name="Order Count",
                        expr=AggExpr(kind="agg", func="count", column=None),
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
    etl = EtlIR(
        pipelines=(
            EtlPipeline(
                name="sales",
                steps=(SourceStep(op="source", format="parquet", path="data/sales.parquet"),),
            ),
        )
    )
    return ProjectBundle(
        ir=ProjectIR(name="pbix_write_test", etl=etl, semantic=semantic),
        data_tables={"products": products_df, "sales": sales_df},
    )


def test_write_pbix_project_metadata_roundtrip(tmp_path: Path) -> None:
    """Schema, calculated columns, measures, M partitions, and relationships must read back via pbixray."""
    bundle = _sample_bundle()
    out = tmp_path / "out.pbix"
    diagnostics: list[Diagnostic] = []
    written = write_pbix_project(bundle, out, diagnostics=diagnostics)
    assert written == out
    assert out.exists()
    assert diagnostics == []

    model = pbixray.PBIXRay(str(out))
    try:
        schema = model.schema
        pairs = set(zip(schema["TableName"], schema["ColumnName"], strict=True))
        assert ("products", "product_id") in pairs
        assert ("products", "price_label") in pairs
        assert ("products", "updated_at") in pairs
        assert ("sales", "amount") in pairs

        calc_cols = model.dax_columns
        calc_map = {
            (r["TableName"], r["ColumnName"]): r["Expression"] for _, r in calc_cols.iterrows()
        }
        assert calc_map[("products", "price_label")] == "products[product_name]"

        pq = model.power_query
        pq_map = dict(zip(pq["TableName"], pq["Expression"], strict=True))
        assert 'Parquet.Document(File.Contents("data/sales.parquet"))' in pq_map["sales"]

        measures = model.dax_measures
        measure_map = dict(zip(measures["Name"], measures["Expression"], strict=True))
        assert measure_map["Total Amount"] == "SUM(sales[amount])"
        assert measure_map["Order Count"] == "COUNTROWS(sales)"

        rels = model.relationships
        assert len(rels) == 1
        row = rels.iloc[0]
        assert row["FromTableName"] == "sales"
        assert row["FromColumnName"] == "product_id"
        assert row["ToTableName"] == "products"
        assert row["ToColumnName"] == "product_id"
    finally:
        close_fn = getattr(model, "close", None)
        if callable(close_fn):
            close_fn()


def test_write_pbix_project_data_roundtrip(tmp_path: Path) -> None:
    """Data rows (including nulls, all seven types, and calc columns) must roundtrip via ModelReader."""
    model_reader_mod = pytest.importorskip("pbix_mcp.formats.model_reader")
    ModelReader = model_reader_mod.ModelReader

    bundle = _sample_bundle()
    out = tmp_path / "out.pbix"
    write_pbix_project(bundle, out, diagnostics=[])

    reader = ModelReader(str(out))
    dax_cols = {(c["TableName"], c["ColumnName"]): c["DataType"] for c in reader.dax_columns}
    assert dax_cols[("products", "price_label")] == "String"

    base_products = reader.get_table("products", include_calculated=False)
    assert base_products["columns"] == [
        "product_id",
        "product_name",
        "price",
        "cost",
        "in_stock",
        "released",
        "updated_at",
    ]

    products = reader.get_table("products", include_calculated=True)
    assert products["columns"] == [
        "product_id",
        "product_name",
        "price",
        "cost",
        "in_stock",
        "released",
        "updated_at",
        "price_label",
    ]
    rows = products["rows"]
    assert len(rows) == 2
    first = dict(zip(products["columns"], rows[0], strict=True))
    assert first["product_id"] == 1
    assert first["product_name"] == "Atlas"
    assert first["price"] == 12.5
    assert float(first["cost"]) == pytest.approx(3.25)
    assert first["in_stock"] is True
    assert first["price_label"] == "Atlas"
    # date columns come back as datetime-like values
    assert dt.datetime(2024, 1, 1).date() == _as_date(first["released"])
    assert _as_datetime(first["updated_at"]) == dt.datetime(2024, 1, 1, 12, 30)

    second = dict(zip(products["columns"], rows[1], strict=True))
    # Nulls must be preserved as nulls by pbix-mcp's own reader (see module docstring
    # for the known pbixray Boolean-null decoding caveat).
    assert second["product_name"] is None
    assert second["price"] is None
    assert second["in_stock"] is None
    assert second["released"] is None
    assert second["price_label"] is None

    sales = reader.get_table("sales")
    assert [dict(zip(sales["columns"], r, strict=True))["amount"] for r in sales["rows"]] == [
        120.0,
        50.0,
    ]


def _as_date(value: object) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    raise AssertionError(f"unexpected date value: {value!r}")


class _DateTimeLike(Protocol):
    """Structural view of pbix-mcp's DAXDateTime wrapper."""

    year: int
    month: int
    day: int
    hour: int
    minute: int
    second: int


def _as_datetime(value: object) -> dt.datetime:
    if isinstance(value, dt.datetime):
        return value
    # pbix-mcp may return its own DAXDateTime wrapper with the same attributes
    like = cast(_DateTimeLike, value)
    return dt.datetime(like.year, like.month, like.day, like.hour, like.minute, like.second)


def test_write_pbix_project_embeds_dimensions_and_m_without_warnings(tmp_path: Path) -> None:
    """Valid same-table dimensions and matching ETL M pipelines must embed with no warnings."""
    bundle = _sample_bundle()
    out = tmp_path / "out.pbix"
    diagnostics: list[Diagnostic] = []
    write_pbix_project(bundle, out, diagnostics=diagnostics)
    assert diagnostics == []
    assert out.exists()


def test_write_pbix_project_no_warnings_when_clean(tmp_path: Path) -> None:
    """A bundle without dimensions or ETL pipelines produces no warnings."""
    bundle = _sample_bundle()
    clean_ir = ProjectIR(
        name=bundle.ir.name,
        etl=EtlIR(),
        semantic=SemanticIR(
            tables=tuple(
                TableIR(
                    name=t.name,
                    source_path=t.source_path,
                    columns=t.columns,
                    measures=t.measures,
                )
                for t in bundle.ir.semantic.tables
            ),
            relationships=bundle.ir.semantic.relationships,
        ),
    )
    clean = ProjectBundle(ir=clean_ir, data_tables=bundle.data_tables)
    out = tmp_path / "clean.pbix"
    diagnostics: list[Diagnostic] = []
    write_pbix_project(clean, out, diagnostics=diagnostics)
    assert diagnostics == []
    assert out.exists()


def test_pbix_write_preserves_decimal_and_normalizes_tz_datetime(tmp_path: Path) -> None:
    """Decimal must remain Decimal in _cell_value and tz-aware datetimes normalize to naive UTC."""
    from rosettabular.projects.pbix_write import _cell_value

    precise = Decimal("12345678901234.5678")
    converted_dec = _cell_value(precise)
    assert isinstance(converted_dec, Decimal)
    assert converted_dec == precise

    jst = dt.timezone(dt.timedelta(hours=9))
    aware = dt.datetime(2026, 6, 15, 18, 30, tzinfo=jst)
    assert _cell_value(aware) == dt.datetime(2026, 6, 15, 9, 30)

    df = pl.DataFrame(
        {
            "id": pl.Series([1], dtype=pl.Int64),
            "ts": pl.Series([aware], dtype=pl.Datetime("us", time_zone="UTC")),
        }
    )
    bundle = ProjectBundle(
        ir=ProjectIR(name="tz_demo"),
        data_tables={"events": df},
    )
    out = tmp_path / "tz.pbix"
    diags: list[Diagnostic] = []
    write_pbix_project(bundle, out, diagnostics=diags)
    assert any(d.code == "PBIX_TIMEZONE_NORMALIZED" for d in diags)
    assert out.exists()


def test_pbix_write_auto_orient_false_and_atomic_error_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writer must pass auto_orient=False, not create dirs on missing deps, and preserve existing file on failure."""
    from rosettabular.ir import RosettabularError
    from rosettabular.projects import pbix_write

    # 1) auto_orient=False passed to PBIXBuilder.add_relationship
    recorded_kwargs: list[dict[str, object]] = []
    orig_add_rel = pbix_mcp.builder.PBIXBuilder.add_relationship

    def spy_add_relationship(self: object, *args: object, **kwargs: object) -> object:
        recorded_kwargs.append(dict(kwargs))
        return orig_add_rel(self, *args, **kwargs)

    monkeypatch.setattr(pbix_mcp.builder.PBIXBuilder, "add_relationship", spy_add_relationship)
    bundle = _sample_bundle()
    out_ok = tmp_path / "orient.pbix"
    write_pbix_project(bundle, out_ok, diagnostics=[])
    assert recorded_kwargs and recorded_kwargs[0].get("auto_orient") is False

    # 2) Atomic write preserves pre-existing file if builder.save raises
    existing = tmp_path / "existing.pbix"
    existing.write_bytes(b"ORIGINAL_PBIX_CONTENT")

    class _FailingBuilder:
        def __init__(self, _name: str) -> None:
            pass

        def add_table(self, *_args: object, **_kwargs: object) -> None:
            pass

        def add_measure(self, *_args: object, **_kwargs: object) -> None:
            pass

        def add_relationship(self, *_args: object, **_kwargs: object) -> None:
            pass

        def save(self, target: str) -> None:
            Path(target).write_bytes(b"PARTIAL")
            raise RuntimeError("boom during save")

    monkeypatch.setattr(pbix_write, "_load_builder_type", lambda: _FailingBuilder)
    with pytest.raises(RosettabularError) as fail_exc:
        write_pbix_project(bundle, existing, diagnostics=[])
    assert fail_exc.value.diagnostic.code == "PBIX_WRITE_FAILED"
    assert existing.read_bytes() == b"ORIGINAL_PBIX_CONTENT"
    assert not list(tmp_path.glob("*.pbix.tmp"))

    # 3) Missing extra does not create output parent directory
    missing_dir = tmp_path / "never_created"

    def _raise_missing() -> object:
        from rosettabular.ir import make_diagnostic

        raise RosettabularError(make_diagnostic("PBIX_WRITE_DEPS_MISSING", "missing extra"))

    monkeypatch.setattr(pbix_write, "_load_builder_type", _raise_missing)
    with pytest.raises(RosettabularError) as deps_exc:
        write_pbix_project(bundle, missing_dir / "out.pbix", diagnostics=[])
    assert deps_exc.value.diagnostic.code == "PBIX_WRITE_DEPS_MISSING"
    assert not missing_dir.exists()


def test_write_pbix_project_read_pbix_roundtrip(tmp_path: Path) -> None:
    """Generated .pbix must roundtrip calc columns, ETL M, measures, and relationships via read_pbix."""
    bundle = _sample_bundle()
    out = tmp_path / "roundtrip.pbix"
    write_pbix_project(bundle, out, diagnostics=[])

    loaded = read_pbix(out)
    assert [t.name for t in loaded.ir.semantic.tables] == ["products", "sales"]
    assert {p.name for p in loaded.ir.etl.pipelines} == {"products", "sales"}

    products_tbl = next(t for t in loaded.ir.semantic.tables if t.name == "products")
    assert [d.name for d in products_tbl.dimensions] == ["price_label"]
    assert "price_label" not in loaded.data_tables["products"].columns

    sales_pipe = next(p for p in loaded.ir.etl.pipelines if p.name == "sales")
    assert isinstance(sales_pipe.steps[0], SourceStep)
    assert sales_pipe.steps[0].format == "parquet"
    assert sales_pipe.steps[0].path == "data/sales.parquet"

    sales_tbl = next(t for t in loaded.ir.semantic.tables if t.name == "sales")
    assert {m.name for m in sales_tbl.measures} == {"Total Amount", "Order Count"}
    assert len(loaded.ir.semantic.relationships) == 1
    rel = loaded.ir.semantic.relationships[0]
    assert (rel.from_table, rel.from_column, rel.to_table, rel.to_column) == (
        "sales",
        "product_id",
        "products",
        "product_id",
    )
    assert loaded.data_tables["products"].height == 2
    assert loaded.data_tables["sales"].height == 2
    assert set(loaded.data_tables["sales"].columns) >= {"order_id", "product_id", "amount"}


def test_write_pbix_project_audit_full_coverage(tmp_path: Path) -> None:
    """Generated .pbix must pass audit_project with 100% coverage across all four categories."""
    bundle = _sample_bundle()
    out = tmp_path / "audit.pbix"
    write_pbix_project(bundle, out, diagnostics=[])

    report = audit_project(out)
    assert report.format == "pbix"
    assert report.summary.unsupported == 0, report
    assert report.summary.coverage_ratio == 1.0
    assert report.by_category["etl"].coverage_ratio == 1.0
    assert report.by_category["dimension"].coverage_ratio == 1.0
    assert report.by_category["measure"].coverage_ratio == 1.0
    assert report.by_category["relationship"].coverage_ratio == 1.0


def test_write_pbix_project_rich_calculated_columns_and_chaining(tmp_path: Path) -> None:
    """Rich row expressions, chained calc columns, all-null, and empty-table dims must roundtrip."""
    model_reader_mod = pytest.importorskip("pbix_mcp.formats.model_reader")
    ModelReader = model_reader_mod.ModelReader

    items_df = pl.DataFrame(
        {
            "id": pl.Series([1, 2, 3], dtype=pl.Int64),
            "name": pl.Series(["  alpha ", "Beta", None], dtype=pl.String),
            "qty": pl.Series([2, 5, 0], dtype=pl.Int64),
            "price": pl.Series([10.0, 20.0, 5.0], dtype=pl.Float64),
            "sold_on": pl.Series([dt.date(2024, 3, 15), dt.date(2025, 7, 1), None], dtype=pl.Date),
        }
    )
    empty_df = pl.DataFrame(
        {
            "id": pl.Series([], dtype=pl.Int64),
            "val": pl.Series([], dtype=pl.Float64),
        }
    )
    semantic = SemanticIR(
        tables=(
            TableIR(
                name="items",
                source_path="data/items.parquet",
                columns=(
                    ColumnIR(name="id", data_type="int64"),
                    ColumnIR(name="name", data_type="string"),
                    ColumnIR(name="qty", data_type="int64"),
                    ColumnIR(name="price", data_type="float64"),
                    ColumnIR(name="sold_on", data_type="date"),
                ),
                dimensions=(
                    DimensionIR(
                        name="gross",
                        expr=SemanticBinaryExpr(
                            op="mul",
                            left=ColumnExpr(column="qty"),
                            right=ColumnExpr(column="price"),
                        ),
                    ),
                    DimensionIR(
                        name="gross_with_tax",
                        expr=SemanticBinaryExpr(
                            op="mul",
                            left=ColumnExpr(column="gross"),
                            right=SemanticLiteralExpr(value=1.1),
                        ),
                    ),
                    DimensionIR(
                        name="tier",
                        expr=SwitchExpr(
                            cases=(
                                SwitchCase(
                                    condition=SemanticBinaryExpr(
                                        op="ge",
                                        left=ColumnExpr(column="gross"),
                                        right=SemanticLiteralExpr(value=100.0),
                                    ),
                                    result=SemanticLiteralExpr(value="High"),
                                ),
                                SwitchCase(
                                    condition=SemanticBinaryExpr(
                                        op="gt",
                                        left=ColumnExpr(column="gross"),
                                        right=SemanticLiteralExpr(value=0.0),
                                    ),
                                    result=SemanticLiteralExpr(value="Mid"),
                                ),
                            ),
                            default=SemanticLiteralExpr(value="Zero"),
                        ),
                    ),
                    DimensionIR(
                        name="unit_check",
                        expr=DivideExpr(
                            numerator=ColumnExpr(column="gross"),
                            denominator=ColumnExpr(column="qty"),
                            alternate=SemanticLiteralExpr(value=0.0),
                        ),
                    ),
                    DimensionIR(
                        name="is_unnamed",
                        expr=SemanticIsNullExpr(expr=ColumnExpr(column="name")),
                    ),
                    DimensionIR(
                        name="clean_name",
                        expr=SemanticIfExpr(
                            condition=SemanticIsNullExpr(expr=ColumnExpr(column="name")),
                            then_expr=SemanticLiteralExpr(value="UNKNOWN"),
                            else_expr=SemanticFuncExpr(
                                func="concat",
                                args=(
                                    SemanticFuncExpr(
                                        func="upper",
                                        args=(
                                            SemanticFuncExpr(
                                                func="trim", args=(ColumnExpr(column="name"),)
                                            ),
                                        ),
                                    ),
                                    SemanticLiteralExpr(value="!"),
                                ),
                            ),
                        ),
                    ),
                    DimensionIR(
                        name="sold_year",
                        expr=SemanticFuncExpr(func="year", args=(ColumnExpr(column="sold_on"),)),
                    ),
                    DimensionIR(
                        name="always_null",
                        expr=SemanticLiteralExpr(value=None),
                    ),
                ),
            ),
            TableIR(
                name="empty_tbl",
                source_path="data/empty_tbl.parquet",
                columns=(
                    ColumnIR(name="id", data_type="int64"),
                    ColumnIR(name="val", data_type="float64"),
                ),
                dimensions=(
                    DimensionIR(
                        name="doubled",
                        expr=SemanticBinaryExpr(
                            op="mul",
                            left=ColumnExpr(column="val"),
                            right=SemanticLiteralExpr(value=2.0),
                        ),
                    ),
                ),
            ),
        )
    )
    bundle = ProjectBundle(
        ir=ProjectIR(
            name="rich_calcs",
            etl=EtlIR(
                pipelines=(
                    EtlPipeline(
                        name="empty_tbl",
                        steps=(
                            SourceStep(
                                op="source", format="parquet", path="data/empty_tbl.parquet"
                            ),
                        ),
                    ),
                )
            ),
            semantic=semantic,
        ),
        data_tables={"items": items_df, "empty_tbl": empty_df},
    )
    out = tmp_path / "rich.pbix"
    diags: list[Diagnostic] = []
    write_pbix_project(bundle, out, diagnostics=diags)
    assert diags == []

    reader = ModelReader(str(out))
    items = reader.get_table("items", include_calculated=True)
    by_id = {
        dict(zip(items["columns"], r, strict=True))["id"]: dict(
            zip(items["columns"], r, strict=True)
        )
        for r in items["rows"]
    }
    assert by_id[1]["gross"] == pytest.approx(20.0)
    assert by_id[1]["gross_with_tax"] == pytest.approx(22.0)
    assert by_id[1]["tier"] == "Mid"
    assert by_id[2]["tier"] == "High"
    assert by_id[3]["tier"] == "Zero"
    assert by_id[1]["unit_check"] == pytest.approx(10.0)
    assert by_id[3]["unit_check"] == pytest.approx(0.0)
    assert by_id[1]["is_unnamed"] is False
    assert by_id[3]["is_unnamed"] is True
    assert by_id[1]["clean_name"] == "ALPHA!"
    assert by_id[2]["clean_name"] == "BETA!"
    assert by_id[3]["clean_name"] == "UNKNOWN"
    assert by_id[1]["sold_year"] == 2024
    assert by_id[2]["sold_year"] == 2025
    assert by_id[3]["sold_year"] is None
    assert by_id[1]["always_null"] is None

    loaded = read_pbix(out)
    items_tbl = next(t for t in loaded.ir.semantic.tables if t.name == "items")
    assert len(items_tbl.dimensions) == 8
    empty_tbl = next(t for t in loaded.ir.semantic.tables if t.name == "empty_tbl")
    assert [d.name for d in empty_tbl.dimensions] == ["doubled"]


def test_write_pbix_project_multi_step_etl_m_and_auxiliary_pipeline(tmp_path: Path) -> None:
    """Multi-step M partition updates and auxiliary shared Expression entries must roundtrip."""
    sales_df = pl.DataFrame(
        {
            "order_id": pl.Series([1, 2], dtype=pl.Int64),
            "amount": pl.Series([100.0, 200.0], dtype=pl.Float64),
        }
    )
    etl = EtlIR(
        pipelines=(
            EtlPipeline(
                name="sales",
                steps=(
                    SourceStep(op="source", format="parquet", path="data/sales.parquet"),
                    FilterRowsStep(
                        op="filter",
                        predicate=BinaryExpr(
                            op="gt",
                            left=ColumnRefExpr(name="amount"),
                            right=LiteralExpr(value=50.0),
                        ),
                    ),
                    AddColumnStep(
                        op="add_column",
                        name="double_amt",
                        expr=BinaryExpr(
                            op="mul",
                            left=ColumnRefExpr(name="amount"),
                            right=LiteralExpr(value=2.0),
                        ),
                    ),
                    CastColumnsStep(
                        op="cast",
                        casts=(ColumnCast(column="order_id", data_type="int64"),),
                    ),
                ),
            ),
            EtlPipeline(
                name="staging_helper",
                steps=(SourceStep(op="source", format="csv", path="data/staging.csv"),),
            ),
        )
    )
    bundle = ProjectBundle(
        ir=ProjectIR(name="m_embed_test", etl=etl),
        data_tables={"sales": sales_df},
    )
    out = tmp_path / "m_embed.pbix"
    diags: list[Diagnostic] = []
    write_pbix_project(bundle, out, diagnostics=diags)

    assert [d.code for d in diags] == ["PBIX_AUXILIARY_M_EMBEDDED_AS_EXPRESSION"]

    model = pbixray.PBIXRay(str(out))
    try:
        m_params = model.m_parameters
        param_map = dict(zip(m_params["ParameterName"], m_params["Expression"], strict=True))
        assert "staging_helper" in param_map
        assert "Csv.Document" in param_map["staging_helper"]
    finally:
        close_fn = getattr(model, "close", None)
        if callable(close_fn):
            close_fn()

    loaded = read_pbix(out)
    sales_pipe = next(p for p in loaded.ir.etl.pipelines if p.name == "sales")
    assert len(sales_pipe.steps) == 4
    assert isinstance(sales_pipe.steps[1], FilterRowsStep)
    assert isinstance(sales_pipe.steps[2], AddColumnStep)
    assert isinstance(sales_pipe.steps[3], CastColumnsStep)

    helper_pipe = next(p for p in loaded.ir.etl.pipelines if p.name == "staging_helper")
    assert isinstance(helper_pipe.steps[0], SourceStep)
    assert helper_pipe.steps[0].format == "csv"
    assert helper_pipe.steps[0].path == "data/staging.csv"

    report = audit_project(out)
    assert report.summary.unsupported == 0, report
    etl_names = {item.name for item in report.items if item.category == "etl"}
    assert {"sales", "staging_helper"} <= etl_names


def test_write_pbix_project_unsupported_dimension_warns_without_dropping_valid_ones(
    tmp_path: Path,
) -> None:
    """Unsupported, cross-table, and cyclic dimensions warn while valid siblings still embed."""
    sales_df = pl.DataFrame(
        {
            "order_id": pl.Series([1, 2], dtype=pl.Int64),
            "amount": pl.Series([10.0, 20.0], dtype=pl.Float64),
        }
    )
    semantic = SemanticIR(
        tables=(
            TableIR(
                name="sales",
                source_path="data/sales.parquet",
                columns=(
                    ColumnIR(name="order_id", data_type="int64"),
                    ColumnIR(name="amount", data_type="float64"),
                ),
                dimensions=(
                    DimensionIR(
                        name="valid_double",
                        expr=SemanticBinaryExpr(
                            op="mul",
                            left=ColumnExpr(column="amount"),
                            right=SemanticLiteralExpr(value=2.0),
                        ),
                    ),
                    DimensionIR(
                        name="bad_agg",
                        expr=AggExpr(func="sum", column=ColumnExpr(column="amount")),
                    ),
                    DimensionIR(
                        name="bad_cross",
                        expr=ColumnExpr(table="other", column="x"),
                    ),
                    DimensionIR(name="cycle_a", expr=ColumnExpr(column="cycle_b")),
                    DimensionIR(name="cycle_b", expr=ColumnExpr(column="cycle_a")),
                ),
            ),
        )
    )
    bundle = ProjectBundle(
        ir=ProjectIR(name="partial_dims", semantic=semantic),
        data_tables={"sales": sales_df},
    )
    out = tmp_path / "partial.pbix"
    diags: list[Diagnostic] = []
    write_pbix_project(bundle, out, diagnostics=diags)

    warned_sources = {
        d.span.source
        for d in diags
        if d.code == "PBIX_DIMENSIONS_NOT_EMBEDDED" and d.span is not None
    }
    assert warned_sources == {
        "sales.bad_agg",
        "sales.bad_cross",
        "sales.cycle_a",
        "sales.cycle_b",
    }

    loaded = read_pbix(out)
    sales_tbl = next(t for t in loaded.ir.semantic.tables if t.name == "sales")
    assert [d.name for d in sales_tbl.dimensions] == ["valid_double"]


def test_write_pbix_project_related_single_and_multihop(tmp_path: Path) -> None:
    """Single-hop and multi-hop RELATED calculated columns (including calc targets) must roundtrip."""
    model_reader_mod = pytest.importorskip("pbix_mcp.formats.model_reader")
    ModelReader = model_reader_mod.ModelReader

    categories_df = pl.DataFrame(
        {
            "category_id": pl.Series([10, 20], dtype=pl.Int64),
            "category_name": pl.Series(["Books", "Games"], dtype=pl.String),
        }
    )
    products_df = pl.DataFrame(
        {
            "product_id": pl.Series([1, 2], dtype=pl.Int64),
            "category_id": pl.Series([10, 20], dtype=pl.Int64),
            "product_name": pl.Series(["Atlas", "Chess"], dtype=pl.String),
        }
    )
    sales_df = pl.DataFrame(
        {
            "order_id": pl.Series([101, 102, 103, 104], dtype=pl.Int64),
            "product_id": pl.Series([1, 2, 999, None], dtype=pl.Int64),
            "amount": pl.Series([100.0, 50.0, 25.0, 10.0], dtype=pl.Float64),
        }
    )
    semantic = SemanticIR(
        tables=(
            TableIR(
                name="categories",
                source_path="data/categories.parquet",
                columns=(
                    ColumnIR(name="category_id", data_type="int64"),
                    ColumnIR(name="category_name", data_type="string"),
                ),
                primary_key="category_id",
            ),
            TableIR(
                name="products",
                source_path="data/products.parquet",
                columns=(
                    ColumnIR(name="product_id", data_type="int64"),
                    ColumnIR(name="category_id", data_type="int64"),
                    ColumnIR(name="product_name", data_type="string"),
                ),
                primary_key="product_id",
                dimensions=(
                    DimensionIR(
                        name="upper_cat",
                        expr=SemanticFuncExpr(
                            func="upper",
                            args=(ColumnExpr(table="categories", column="category_name"),),
                        ),
                    ),
                ),
            ),
            TableIR(
                name="sales",
                source_path="data/sales.parquet",
                columns=(
                    ColumnIR(name="order_id", data_type="int64"),
                    ColumnIR(name="product_id", data_type="int64"),
                    ColumnIR(name="amount", data_type="float64"),
                ),
                dimensions=(
                    DimensionIR(
                        name="prod_name",
                        expr=ColumnExpr(table="products", column="product_name"),
                    ),
                    DimensionIR(
                        name="cat_upper",
                        expr=ColumnExpr(table="products", column="upper_cat"),
                    ),
                    DimensionIR(
                        name="cat_direct",
                        expr=ColumnExpr(table="categories", column="category_name"),
                    ),
                    DimensionIR(
                        name="self_amount",
                        expr=ColumnExpr(table="sales", column="amount"),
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
            RelationshipIR(
                from_table="products",
                from_column="category_id",
                to_table="categories",
                to_column="category_id",
            ),
        ),
    )
    bundle = ProjectBundle(
        ir=ProjectIR(name="related_demo", semantic=semantic),
        data_tables={
            "categories": categories_df,
            "products": products_df,
            "sales": sales_df,
        },
    )
    out = tmp_path / "related.pbix"
    diags: list[Diagnostic] = []
    write_pbix_project(bundle, out, diagnostics=diags)
    assert diags == []

    model = pbixray.PBIXRay(str(out))
    try:
        calc_map = {
            (r["TableName"], r["ColumnName"]): r["Expression"]
            for _, r in model.dax_columns.iterrows()
        }
        assert calc_map[("products", "upper_cat")] == "UPPER(RELATED(categories[category_name]))"
        assert calc_map[("sales", "prod_name")] == "RELATED(products[product_name])"
        assert calc_map[("sales", "cat_upper")] == "RELATED(products[upper_cat])"
        assert calc_map[("sales", "cat_direct")] == "RELATED(categories[category_name])"
        assert calc_map[("sales", "self_amount")] == "sales[amount]"
    finally:
        close_fn = getattr(model, "close", None)
        if callable(close_fn):
            close_fn()

    reader = ModelReader(str(out))
    sales = reader.get_table("sales", include_calculated=True)
    by_id = {
        dict(zip(sales["columns"], r, strict=True))["order_id"]: dict(
            zip(sales["columns"], r, strict=True)
        )
        for r in sales["rows"]
    }
    assert by_id[101]["prod_name"] == "Atlas"
    assert by_id[101]["cat_upper"] == "BOOKS"
    assert by_id[101]["cat_direct"] == "Books"
    assert by_id[101]["self_amount"] == pytest.approx(100.0)
    assert by_id[102]["cat_upper"] == "GAMES"
    # Orphan and null FKs evaluate to NULL (DAX BLANK()).
    assert by_id[103]["prod_name"] is None
    assert by_id[103]["cat_direct"] is None
    assert by_id[104]["prod_name"] is None
    assert by_id[104]["cat_direct"] is None

    loaded = read_pbix(out)
    sales_tbl = next(t for t in loaded.ir.semantic.tables if t.name == "sales")
    assert {d.name for d in sales_tbl.dimensions} == {
        "prod_name",
        "cat_upper",
        "cat_direct",
        "self_amount",
    }

    report = audit_project(out)
    assert report.summary.unsupported == 0, report
    assert report.summary.coverage_ratio == 1.0


def test_write_pbix_project_related_rejects_invalid_paths_and_duplicate_keys(
    tmp_path: Path,
) -> None:
    """Missing path, ambiguous diamond path, and non-unique target keys warn cleanly."""
    sales_df = pl.DataFrame(
        {
            "order_id": pl.Series([1], dtype=pl.Int64),
            "dup_id": pl.Series([10], dtype=pl.Int64),
            "left_id": pl.Series([1], dtype=pl.Int64),
            "right_id": pl.Series([1], dtype=pl.Int64),
            "amount": pl.Series([42.0], dtype=pl.Float64),
        }
    )
    dup_dim_df = pl.DataFrame(
        {
            "dup_id": pl.Series([10, 10], dtype=pl.Int64),
            "label": pl.Series(["A", "B"], dtype=pl.String),
        }
    )
    orphan_df = pl.DataFrame(
        {
            "id": pl.Series([1], dtype=pl.Int64),
            "note": pl.Series(["x"], dtype=pl.String),
        }
    )
    left_df = pl.DataFrame(
        {"id": pl.Series([1], dtype=pl.Int64), "top_id": pl.Series([1], dtype=pl.Int64)}
    )
    right_df = pl.DataFrame(
        {"id": pl.Series([1], dtype=pl.Int64), "top_id": pl.Series([1], dtype=pl.Int64)}
    )
    top_df = pl.DataFrame(
        {"id": pl.Series([1], dtype=pl.Int64), "name": pl.Series(["Root"], dtype=pl.String)}
    )
    semantic = SemanticIR(
        tables=(
            TableIR(
                name="sales",
                source_path="data/sales.parquet",
                columns=(
                    ColumnIR(name="order_id", data_type="int64"),
                    ColumnIR(name="dup_id", data_type="int64"),
                    ColumnIR(name="left_id", data_type="int64"),
                    ColumnIR(name="right_id", data_type="int64"),
                    ColumnIR(name="amount", data_type="float64"),
                ),
                dimensions=(
                    DimensionIR(
                        name="valid_amt",
                        expr=SemanticBinaryExpr(
                            op="mul",
                            left=ColumnExpr(column="amount"),
                            right=SemanticLiteralExpr(value=2.0),
                        ),
                    ),
                    DimensionIR(name="bad_missing", expr=ColumnExpr(table="orphan", column="note")),
                    DimensionIR(name="bad_dup", expr=ColumnExpr(table="dup_dim", column="label")),
                    DimensionIR(name="bad_ambig", expr=ColumnExpr(table="top", column="name")),
                ),
            ),
            TableIR(
                name="dup_dim",
                source_path="data/dup_dim.parquet",
                columns=(
                    ColumnIR(name="dup_id", data_type="int64"),
                    ColumnIR(name="label", data_type="string"),
                ),
            ),
            TableIR(
                name="orphan",
                source_path="data/orphan.parquet",
                columns=(
                    ColumnIR(name="id", data_type="int64"),
                    ColumnIR(name="note", data_type="string"),
                ),
            ),
            TableIR(
                name="left_mid",
                source_path="data/left_mid.parquet",
                columns=(
                    ColumnIR(name="id", data_type="int64"),
                    ColumnIR(name="top_id", data_type="int64"),
                ),
            ),
            TableIR(
                name="right_mid",
                source_path="data/right_mid.parquet",
                columns=(
                    ColumnIR(name="id", data_type="int64"),
                    ColumnIR(name="top_id", data_type="int64"),
                ),
            ),
            TableIR(
                name="top",
                source_path="data/top.parquet",
                columns=(
                    ColumnIR(name="id", data_type="int64"),
                    ColumnIR(name="name", data_type="string"),
                ),
            ),
        ),
        relationships=(
            RelationshipIR(
                from_table="sales",
                from_column="dup_id",
                to_table="dup_dim",
                to_column="dup_id",
            ),
            RelationshipIR(
                from_table="sales",
                from_column="left_id",
                to_table="left_mid",
                to_column="id",
            ),
            RelationshipIR(
                from_table="sales",
                from_column="right_id",
                to_table="right_mid",
                to_column="id",
            ),
            RelationshipIR(
                from_table="left_mid",
                from_column="top_id",
                to_table="top",
                to_column="id",
            ),
            RelationshipIR(
                from_table="right_mid",
                from_column="top_id",
                to_table="top",
                to_column="id",
            ),
        ),
    )
    bundle = ProjectBundle(
        ir=ProjectIR(name="bad_related", semantic=semantic),
        data_tables={
            "sales": sales_df,
            "dup_dim": dup_dim_df,
            "orphan": orphan_df,
            "left_mid": left_df,
            "right_mid": right_df,
            "top": top_df,
        },
    )
    out = tmp_path / "bad_related.pbix"
    diags: list[Diagnostic] = []
    write_pbix_project(bundle, out, diagnostics=diags)

    by_source = {
        d.span.source: d.message
        for d in diags
        if d.code == "PBIX_DIMENSIONS_NOT_EMBEDDED" and d.span is not None
    }
    assert set(by_source) == {"sales.bad_missing", "sales.bad_dup", "sales.bad_ambig"}
    assert "no many-to-one" in by_source["sales.bad_missing"]
    assert "duplicate key" in by_source["sales.bad_dup"]
    assert "ambiguous" in by_source["sales.bad_ambig"]

    loaded = read_pbix(out)
    sales_tbl = next(t for t in loaded.ir.semantic.tables if t.name == "sales")
    assert [d.name for d in sales_tbl.dimensions] == ["valid_amt"]


def test_write_pbix_project_empty_table_auto_hash_table_roundtrip(tmp_path: Path) -> None:
    """Empty tables without explicit SourceStep roundtrip via pbix-mcp's auto-generated #table."""
    from rosettabular.ir import LiteralTableStep

    empty_df = pl.DataFrame(
        {
            "id": pl.Series([], dtype=pl.Int64),
            "val": pl.Series([], dtype=pl.Float64),
        }
    )
    bundle = ProjectBundle(
        ir=ProjectIR(
            name="empty_hash_table",
            semantic=SemanticIR(
                tables=(
                    TableIR(
                        name="empty_tbl",
                        source_path="data/empty_tbl.parquet",
                        columns=(
                            ColumnIR(name="id", data_type="int64"),
                            ColumnIR(name="val", data_type="float64"),
                        ),
                    ),
                )
            ),
        ),
        data_tables={"empty_tbl": empty_df},
    )
    out = tmp_path / "empty_hash.pbix"
    write_pbix_project(bundle, out, diagnostics=[])

    loaded = read_pbix(out)
    empty_pipe = next(p for p in loaded.ir.etl.pipelines if p.name == "empty_tbl")
    assert isinstance(empty_pipe.steps[0], LiteralTableStep)
    assert empty_pipe.steps[0].columns == ("id", "val")
    assert empty_pipe.steps[0].rows == ()

    report = audit_project(out)
    assert report.summary.unsupported == 0, report
    assert report.by_category["etl"].coverage_ratio == 1.0
