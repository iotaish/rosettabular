"""Canonical ETL intermediate representation (M <=> Polars)."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

DataType = Literal["int64", "float64", "decimal", "string", "bool", "date", "datetime"]
SourceFormat = Literal["parquet", "csv", "excel"]
JoinKind = Literal["inner", "left", "right", "full"]
AggFunc = Literal["sum", "mean", "count", "min", "max", "n_unique"]
BinaryOp = Literal[
    "add",
    "sub",
    "mul",
    "div",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "and",
    "or",
]
UnaryOp = Literal["neg", "not"]
EtlFuncName = Literal["upper", "lower", "trim", "concat", "year", "month", "day"]
LiteralValue = StrictBool | int | float | str | None


def _ensure_finite_literal(value: LiteralValue, context: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{context} must be a finite number, got {value!r}")


class ColumnRefExpr(BaseModel):
    """Reference to a column in the current ETL row."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["column"] = "column"
    name: str


class LiteralExpr(BaseModel):
    """Constant scalar literal value."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["literal"] = "literal"
    value: LiteralValue

    @model_validator(mode="after")
    def _validate_value(self) -> LiteralExpr:
        _ensure_finite_literal(self.value, "LiteralExpr.value")
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LiteralExpr):
            return NotImplemented
        return (
            self.kind == other.kind
            and type(self.value) is type(other.value)
            and self.value == other.value
        )

    def __hash__(self) -> int:
        return hash((self.kind, type(self.value), self.value))


class BinaryExpr(BaseModel):
    """Binary arithmetic, comparison, or boolean expression."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["binary"] = "binary"
    op: BinaryOp
    left: EtlExpr
    right: EtlExpr


class UnaryExpr(BaseModel):
    """Unary arithmetic negation or logical not expression."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["unary"] = "unary"
    op: UnaryOp
    operand: EtlExpr


class IfExpr(BaseModel):
    """Conditional ternary expression."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["if"] = "if"
    condition: EtlExpr
    then_expr: EtlExpr
    else_expr: EtlExpr


class CastExpr(BaseModel):
    """Type cast expression."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["cast"] = "cast"
    expr: EtlExpr
    data_type: DataType


class IsNullExpr(BaseModel):
    """Null check expression (optionally negated)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["is_null"] = "is_null"
    expr: EtlExpr
    negated: bool = False


class FuncCallExpr(BaseModel):
    """Safe-subset scalar string or date function call."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["func_call"] = "func_call"
    func: EtlFuncName
    args: tuple[EtlExpr, ...]

    @model_validator(mode="after")
    def _validate_args(self) -> FuncCallExpr:
        if self.func == "concat" and not self.args:
            raise ValueError("FuncCallExpr with func='concat' requires at least one argument")
        return self


EtlExpr = Annotated[
    ColumnRefExpr
    | LiteralExpr
    | BinaryExpr
    | UnaryExpr
    | IfExpr
    | CastExpr
    | IsNullExpr
    | FuncCallExpr,
    Field(discriminator="kind"),
]

BinaryExpr.model_rebuild()
UnaryExpr.model_rebuild()
IfExpr.model_rebuild()
CastExpr.model_rebuild()
IsNullExpr.model_rebuild()
FuncCallExpr.model_rebuild()


class ColumnCast(BaseModel):
    """Column-to-DataType cast specification."""

    model_config = ConfigDict(frozen=True)

    column: str
    data_type: DataType


class AggregationSpec(BaseModel):
    """Single aggregation definition inside a GroupByStep."""

    model_config = ConfigDict(frozen=True)

    alias: str
    func: AggFunc
    column: str | None = None


class SortKey(BaseModel):
    """Single sort key inside a SortStep."""

    model_config = ConfigDict(frozen=True)

    column: str
    descending: bool = False


class SourceStep(BaseModel):
    """Read rows from a Parquet, CSV, or Excel file."""

    model_config = ConfigDict(frozen=True)

    op: Literal["source"] = "source"
    format: SourceFormat
    path: str
    sheet: str | None = None


class LiteralTableStep(BaseModel):
    """Literal in-memory table (e.g. Power BI "Enter data" embedded tables).

    Must be the first step of a pipeline. Every row has exactly
    ``len(columns)`` values (short rows are null-padded at parse time).
    """

    model_config = ConfigDict(frozen=True)

    op: Literal["literal_table"] = "literal_table"
    columns: tuple[str, ...]
    rows: tuple[tuple[LiteralValue, ...], ...]

    @model_validator(mode="after")
    def _rows_match_columns(self) -> LiteralTableStep:
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("LiteralTableStep.columns must not contain duplicate column names")
        if not self.columns and self.rows:
            raise ValueError("LiteralTableStep.columns cannot be empty when rows are provided")
        for row in self.rows:
            if len(row) != len(self.columns):
                raise ValueError(
                    f"LiteralTableStep row width {len(row)} does not match "
                    f"column count {len(self.columns)}"
                )
            for cell in row:
                _ensure_finite_literal(cell, "LiteralTableStep cell")
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LiteralTableStep):
            return NotImplemented
        return (
            self.op == other.op
            and self.columns == other.columns
            and len(self.rows) == len(other.rows)
            and all(
                all(type(a) is type(b) and a == b for a, b in zip(r1, r2, strict=True))
                for r1, r2 in zip(self.rows, other.rows, strict=True)
            )
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.op,
                self.columns,
                tuple(tuple((type(v).__name__, v) for v in row) for row in self.rows),
            )
        )


class SelectColumnsStep(BaseModel):
    """Project a subset of columns in order."""

    model_config = ConfigDict(frozen=True)

    op: Literal["select"] = "select"
    columns: tuple[str, ...]


class FilterRowsStep(BaseModel):
    """Filter rows matching a boolean predicate."""

    model_config = ConfigDict(frozen=True)

    op: Literal["filter"] = "filter"
    predicate: EtlExpr


class CastColumnsStep(BaseModel):
    """Cast one or more columns to target data types."""

    model_config = ConfigDict(frozen=True)

    op: Literal["cast"] = "cast"
    casts: tuple[ColumnCast, ...]

    @model_validator(mode="after")
    def _validate_casts(self) -> CastColumnsStep:
        seen: set[str] = set()
        for cast in self.casts:
            if cast.column in seen:
                raise ValueError(f"Duplicate target column '{cast.column}' in CastColumnsStep")
            seen.add(cast.column)
        return self


class AddColumnStep(BaseModel):
    """Append or replace a computed column."""

    model_config = ConfigDict(frozen=True)

    op: Literal["add_column"] = "add_column"
    name: str
    expr: EtlExpr


class JoinStep(BaseModel):
    """Join with another named ETL pipeline.

    ``right_columns`` lists the non-key columns expanded from ``right_pipeline``
    (``None`` when no explicit expansion is specified).
    """

    model_config = ConfigDict(frozen=True)

    op: Literal["join"] = "join"
    right_pipeline: str
    left_on: tuple[str, ...]
    right_on: tuple[str, ...]
    how: JoinKind = "left"
    right_columns: tuple[str, ...] | None = None


class GroupByStep(BaseModel):
    """Group rows by key columns and compute aggregations."""

    model_config = ConfigDict(frozen=True)

    op: Literal["group_by"] = "group_by"
    keys: tuple[str, ...]
    aggregations: tuple[AggregationSpec, ...]


class SortStep(BaseModel):
    """Sort rows by one or more keys."""

    model_config = ConfigDict(frozen=True)

    op: Literal["sort"] = "sort"
    by: tuple[SortKey, ...]


class ColumnRename(BaseModel):
    """Single column rename pair."""

    model_config = ConfigDict(frozen=True)

    old_name: str
    new_name: str


class RenameColumnsStep(BaseModel):
    """Rename one or more columns."""

    model_config = ConfigDict(frozen=True)

    op: Literal["rename"] = "rename"
    mapping: tuple[ColumnRename, ...]

    @model_validator(mode="after")
    def _validate_mapping(self) -> RenameColumnsStep:
        seen: set[str] = set()
        for item in self.mapping:
            if item.old_name in seen:
                raise ValueError(f"Duplicate source column '{item.old_name}' in RenameColumnsStep")
            seen.add(item.old_name)
        return self


class DropColumnsStep(BaseModel):
    """Drop one or more columns."""

    model_config = ConfigDict(frozen=True)

    op: Literal["drop"] = "drop"
    columns: tuple[str, ...]


class DistinctStep(BaseModel):
    """Deduplicate rows globally or on a column subset."""

    model_config = ConfigDict(frozen=True)

    op: Literal["distinct"] = "distinct"
    columns: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def _validate_columns(self) -> DistinctStep:
        if self.columns is not None and not self.columns:
            raise ValueError("DistinctStep.columns cannot be empty (use None for all columns)")
        return self


class FillNullStep(BaseModel):
    """Replace null values in target columns with a constant literal."""

    model_config = ConfigDict(frozen=True)

    op: Literal["fill_null"] = "fill_null"
    columns: tuple[str, ...]
    value: LiteralValue

    @model_validator(mode="after")
    def _validate_fill_null(self) -> FillNullStep:
        if not self.columns:
            raise ValueError("FillNullStep.columns must not be empty")
        if self.value is None:
            raise ValueError("FillNullStep.value must not be None")
        _ensure_finite_literal(self.value, "FillNullStep.value")
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FillNullStep):
            return NotImplemented
        return (
            self.op == other.op
            and self.columns == other.columns
            and type(self.value) is type(other.value)
            and self.value == other.value
        )

    def __hash__(self) -> int:
        return hash((self.op, self.columns, type(self.value), self.value))


class ReplaceTextStep(BaseModel):
    """Replace literal text occurrences in target columns."""

    model_config = ConfigDict(frozen=True)

    op: Literal["replace_text"] = "replace_text"
    columns: tuple[str, ...]
    old: str
    new: str

    @model_validator(mode="after")
    def _validate_columns(self) -> ReplaceTextStep:
        if not self.columns:
            raise ValueError("ReplaceTextStep.columns must not be empty")
        return self


class ConcatStep(BaseModel):
    """Vertically concatenate multiple named ETL pipelines."""

    model_config = ConfigDict(frozen=True)

    op: Literal["concat"] = "concat"
    pipelines: tuple[str, ...]

    @model_validator(mode="after")
    def _validate_pipelines(self) -> ConcatStep:
        if not self.pipelines:
            raise ValueError("ConcatStep.pipelines must not be empty")
        return self


EtlStep = Annotated[
    SourceStep
    | LiteralTableStep
    | SelectColumnsStep
    | FilterRowsStep
    | CastColumnsStep
    | AddColumnStep
    | JoinStep
    | GroupByStep
    | SortStep
    | RenameColumnsStep
    | DropColumnsStep
    | DistinctStep
    | FillNullStep
    | ReplaceTextStep
    | ConcatStep,
    Field(discriminator="op"),
]


class EtlPipeline(BaseModel):
    """Named sequence of canonical ETL steps."""

    model_config = ConfigDict(frozen=True)

    name: str
    steps: tuple[EtlStep, ...]


class EtlIR(BaseModel):
    """Collection of ETL pipelines forming the ETL layer of a ProjectIR."""

    model_config = ConfigDict(frozen=True)

    pipelines: tuple[EtlPipeline, ...] = ()

    @model_validator(mode="after")
    def _validate_unique_pipeline_names(self) -> EtlIR:
        seen: set[str] = set()
        for pipeline in self.pipelines:
            if pipeline.name in seen:
                raise ValueError(f"Duplicate pipeline name '{pipeline.name}' in EtlIR")
            seen.add(pipeline.name)
        return self
