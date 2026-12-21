"""Canonical Semantic intermediate representation (TMDL/DAX <=> Malloy)."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from rosettabular.ir.etl_ir import BinaryOp, DataType, LiteralValue, UnaryOp

SemanticAggFunc = Literal["sum", "avg", "count", "distinct_count", "min", "max"]
SemanticFuncName = Literal["upper", "lower", "trim", "concat", "year", "month", "day"]
Cardinality = Literal["many_to_one"]


class ColumnExpr(BaseModel):
    """Reference to a column; ``table`` is ``None`` for the owning table."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["column"] = "column"
    column: str
    table: str | None = None


class MeasureRefExpr(BaseModel):
    """Reference to another measure defined on the same table."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["measure_ref"] = "measure_ref"
    name: str


class SemanticLiteralExpr(BaseModel):
    """Constant scalar literal value inside a semantic expression."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["literal"] = "literal"
    value: LiteralValue

    @field_validator("value")
    @classmethod
    def _reject_non_finite_float(cls, value: LiteralValue) -> LiteralValue:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Non-finite float literal is not allowed: {value!r}")
        return value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemanticLiteralExpr):
            return NotImplemented
        return (
            self.kind == other.kind
            and type(self.value) is type(other.value)
            and self.value == other.value
        )

    def __hash__(self) -> int:
        return hash((self.kind, type(self.value), self.value))


class AggExpr(BaseModel):
    """Scalar aggregation over a column (or rows when ``column`` is ``None``)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["agg"] = "agg"
    func: SemanticAggFunc
    column: ColumnExpr | None = None


class SemanticBinaryExpr(BaseModel):
    """Binary arithmetic, comparison, or logical expression."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["binary"] = "binary"
    op: BinaryOp
    left: SemanticExpr
    right: SemanticExpr


class SemanticUnaryExpr(BaseModel):
    """Unary negation or logical not expression."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["unary"] = "unary"
    op: UnaryOp
    operand: SemanticExpr


class DivideExpr(BaseModel):
    """Safe division expression corresponding to DAX ``DIVIDE``."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["divide"] = "divide"
    numerator: SemanticExpr
    denominator: SemanticExpr
    alternate: SemanticExpr | None = None


class SemanticIfExpr(BaseModel):
    """Conditional expression corresponding to DAX ``IF`` and Malloy ``pick``."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["if"] = "if"
    condition: SemanticExpr
    then_expr: SemanticExpr
    else_expr: SemanticExpr


class FilteredExpr(BaseModel):
    """Expression constrained by additive (AND-combined) filters."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["filtered"] = "filtered"
    expr: SemanticExpr
    filters: tuple[SemanticExpr, ...] = Field(min_length=1)


class SemanticIsNullExpr(BaseModel):
    """Null / blank check expression (optionally negated)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["is_null"] = "is_null"
    expr: SemanticExpr
    negated: bool = False


class SwitchCase(BaseModel):
    """Single condition/result branch inside a SwitchExpr."""

    model_config = ConfigDict(frozen=True)

    condition: SemanticExpr
    result: SemanticExpr


class SwitchExpr(BaseModel):
    """Multi-branch conditional corresponding to DAX ``SWITCH`` and chained Malloy ``pick``."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["switch"] = "switch"
    cases: tuple[SwitchCase, ...] = Field(min_length=1)
    default: SemanticExpr


class SemanticFuncExpr(BaseModel):
    """Safe-subset scalar string or date function call."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["func_call"] = "func_call"
    func: SemanticFuncName
    args: tuple[SemanticExpr, ...]


SemanticExpr = Annotated[
    ColumnExpr
    | MeasureRefExpr
    | SemanticLiteralExpr
    | AggExpr
    | SemanticBinaryExpr
    | SemanticUnaryExpr
    | DivideExpr
    | SemanticIfExpr
    | FilteredExpr
    | SemanticIsNullExpr
    | SwitchExpr
    | SemanticFuncExpr,
    Field(discriminator="kind"),
]

SemanticBinaryExpr.model_rebuild()
SemanticUnaryExpr.model_rebuild()
DivideExpr.model_rebuild()
SemanticIfExpr.model_rebuild()
FilteredExpr.model_rebuild()
SemanticIsNullExpr.model_rebuild()
SwitchCase.model_rebuild()
SwitchExpr.model_rebuild()
SemanticFuncExpr.model_rebuild()


class ColumnIR(BaseModel):
    """Base column declaration with canonical data type."""

    model_config = ConfigDict(frozen=True)

    name: str
    data_type: DataType


class DimensionIR(BaseModel):
    """Calculated dimension (TMDL calculated column / Malloy dimension)."""

    model_config = ConfigDict(frozen=True)

    name: str
    expr: SemanticExpr


class MeasureIR(BaseModel):
    """Aggregated measure (DAX measure / Malloy measure)."""

    model_config = ConfigDict(frozen=True)

    name: str
    expr: SemanticExpr


class TableIR(BaseModel):
    """Semantic table with source backing, columns, dimensions, and measures."""

    model_config = ConfigDict(frozen=True)

    name: str
    source_path: str
    columns: tuple[ColumnIR, ...] = ()
    primary_key: str | None = None
    dimensions: tuple[DimensionIR, ...] = ()
    measures: tuple[MeasureIR, ...] = ()


class RelationshipIR(BaseModel):
    """Many-to-one relationship from a fact column to a dimension key column."""

    model_config = ConfigDict(frozen=True)

    from_table: str
    from_column: str
    to_table: str
    to_column: str
    cardinality: Cardinality = "many_to_one"


class SemanticIR(BaseModel):
    """Canonical semantic model with deterministic ordering for structural equality."""

    model_config = ConfigDict(frozen=True)

    tables: tuple[TableIR, ...] = ()
    relationships: tuple[RelationshipIR, ...] = ()

    @field_validator("tables")
    @classmethod
    def _sort_tables(cls, tables: tuple[TableIR, ...]) -> tuple[TableIR, ...]:
        seen: set[str] = set()
        for table in tables:
            if table.name in seen:
                raise ValueError(f"Duplicate table name in SemanticIR: '{table.name}'")
            seen.add(table.name)
        return tuple(sorted(tables, key=lambda t: t.name))

    @field_validator("relationships")
    @classmethod
    def _sort_relationships(
        cls,
        relationships: tuple[RelationshipIR, ...],
    ) -> tuple[RelationshipIR, ...]:
        return tuple(
            sorted(
                relationships,
                key=lambda r: (r.from_table, r.from_column, r.to_table, r.to_column),
            )
        )
