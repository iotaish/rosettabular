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
    AggExpr,
    ColumnExpr,
    ColumnIR,
    Diagnostic,
    DimensionIR,
    EtlIR,
    EtlPipeline,
    MeasureIR,
    ProjectIR,
    RelationshipIR,
    SemanticIR,
    SourceStep,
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
    """Schema, measures, and relationships must read back via pbixray."""
    bundle = _sample_bundle()
    out = tmp_path / "out.pbix"
    diagnostics: list[Diagnostic] = []
    written = write_pbix_project(bundle, out, diagnostics=diagnostics)
    assert written == out
    assert out.exists()

    model = pbixray.PBIXRay(str(out))
    try:
        schema = model.schema
        pairs = set(zip(schema["TableName"], schema["ColumnName"], strict=True))
        assert ("products", "product_id") in pairs
        assert ("products", "updated_at") in pairs
        assert ("sales", "amount") in pairs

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
    """Data rows (including nulls and all seven types) must roundtrip via ModelReader."""
    model_reader_mod = pytest.importorskip("pbix_mcp.formats.model_reader")
    ModelReader = model_reader_mod.ModelReader

    bundle = _sample_bundle()
    out = tmp_path / "out.pbix"
    write_pbix_project(bundle, out, diagnostics=[])

    reader = ModelReader(str(out))
    products = reader.get_table("products")
    assert products["columns"] == [
        "product_id",
        "product_name",
        "price",
        "cost",
        "in_stock",
        "released",
        "updated_at",
    ]
    rows = products["rows"]
    assert len(rows) == 2
    first = dict(zip(products["columns"], rows[0], strict=True))
    assert first["product_id"] == 1
    assert first["product_name"] == "Atlas"
    assert first["price"] == 12.5
    assert float(first["cost"]) == pytest.approx(3.25)
    assert first["in_stock"] is True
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


def test_write_pbix_project_collects_warning_diagnostics(tmp_path: Path) -> None:
    """Dimensions and ETL M pipelines must surface warnings, not silent drops."""
    bundle = _sample_bundle()
    out = tmp_path / "out.pbix"
    diagnostics: list[Diagnostic] = []
    write_pbix_project(bundle, out, diagnostics=diagnostics)
    codes = {d.code for d in diagnostics}
    assert "PBIX_DIMENSIONS_NOT_EMBEDDED" in codes
    assert "PBIX_M_NOT_EMBEDDED" in codes
    assert all(d.severity == "warning" for d in diagnostics)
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
    """Generated .pbix must read back cleanly via read_pbix (including 3-arg TransformColumnTypes)."""
    bundle = _sample_bundle()
    out = tmp_path / "roundtrip.pbix"
    write_pbix_project(bundle, out, diagnostics=[])

    loaded = read_pbix(out)
    assert [t.name for t in loaded.ir.semantic.tables] == ["products", "sales"]
    assert {p.name for p in loaded.ir.etl.pipelines} == {"products", "sales"}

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
    """Generated .pbix must pass audit_project with 100% ETL, measure, and relationship coverage."""
    bundle = _sample_bundle()
    out = tmp_path / "audit.pbix"
    write_pbix_project(bundle, out, diagnostics=[])

    report = audit_project(out)
    assert report.format == "pbix"
    assert report.summary.unsupported == 0, report
    assert report.summary.coverage_ratio == 1.0
    assert report.by_category["etl"].coverage_ratio == 1.0
    assert report.by_category["measure"].coverage_ratio == 1.0
    assert report.by_category["relationship"].coverage_ratio == 1.0
