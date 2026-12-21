"""Polars LazyFrame pipeline parser converting safe-subset Python into EtlIR."""

from __future__ import annotations

import ast
import math

from rosettabular.ir.diagnostics import ParseError, UnsupportedSemanticsError, make_diagnostic
from rosettabular.ir.etl_ir import (
    AddColumnStep,
    AggFunc,
    AggregationSpec,
    BinaryExpr,
    BinaryOp,
    CastColumnsStep,
    CastExpr,
    ColumnCast,
    ColumnRefExpr,
    ColumnRename,
    ConcatStep,
    DataType,
    DistinctStep,
    DropColumnsStep,
    EtlExpr,
    EtlFuncName,
    EtlIR,
    EtlPipeline,
    EtlStep,
    FillNullStep,
    FilterRowsStep,
    FuncCallExpr,
    GroupByStep,
    IfExpr,
    IsNullExpr,
    JoinKind,
    JoinStep,
    LiteralExpr,
    LiteralTableStep,
    LiteralValue,
    RenameColumnsStep,
    ReplaceTextStep,
    SelectColumnsStep,
    SortKey,
    SortStep,
    SourceStep,
    UnaryExpr,
)

_POLARS_TYPE_MAP: dict[str, DataType] = {
    "Int64": "int64",
    "Float64": "float64",
    "Decimal": "decimal",
    "String": "string",
    "Utf8": "string",
    "Boolean": "bool",
    "Date": "date",
    "Datetime": "datetime",
}

_POLARS_AGG_MAP: dict[str, AggFunc] = {
    "sum": "sum",
    "mean": "mean",
    "count": "count",
    "min": "min",
    "max": "max",
    "n_unique": "n_unique",
}

_VALID_JOIN_KINDS: frozenset[str] = frozenset({"inner", "left", "right", "full"})

# Wire-format constant: must match _REGISTRY_VAR in emitters/polars_emitter.py.
# When pipeline names are not valid Python identifiers, the emitter sanitizes
# them and records the original names in this registry assignment.
_REGISTRY_VAR = "_rosettabular_pipeline_names"
_MAX_EXPR_DEPTH = 200
_BOOL_CAST_MAP: dict[str, bool] = {"true": True, "false": False, "1": True, "0": False}
_DT_FUNCS: dict[str, EtlFuncName] = {"year": "year", "month": "month", "day": "day"}


def _collect_expr_columns(expr: EtlExpr) -> set[str]:
    """Collect all column names referenced by an EtlExpr."""
    if isinstance(expr, ColumnRefExpr):
        return {expr.name}
    if isinstance(expr, LiteralExpr):
        return set()
    if isinstance(expr, BinaryExpr):
        return _collect_expr_columns(expr.left) | _collect_expr_columns(expr.right)
    if isinstance(expr, UnaryExpr):
        return _collect_expr_columns(expr.operand)
    if isinstance(expr, IfExpr):
        return (
            _collect_expr_columns(expr.condition)
            | _collect_expr_columns(expr.then_expr)
            | _collect_expr_columns(expr.else_expr)
        )
    if isinstance(expr, (CastExpr, IsNullExpr)):
        return _collect_expr_columns(expr.expr)
    if isinstance(expr, FuncCallExpr):
        cols: set[str] = set()
        for arg in expr.args:
            cols |= _collect_expr_columns(arg)
        return cols
    return set()


class _PolarsParser:
    def __init__(self, source_name: str) -> None:
        self._source_name = source_name
        self._name_map: dict[str, str] = {}
        self._expr_depth = 0

    def _span(self, node: ast.AST) -> tuple[int, int]:
        return (getattr(node, "lineno", 1), getattr(node, "col_offset", 0) + 1)

    def _err_parse(self, code: str, message: str, node: ast.AST) -> ParseError:
        line, col = self._span(node)
        return ParseError(
            make_diagnostic(code, message, source=self._source_name, line=line, column=col)
        )

    def _err_unsupported(
        self, code: str, message: str, node: ast.AST, *, hint: str | None = None
    ) -> UnsupportedSemanticsError:
        line, col = self._span(node)
        return UnsupportedSemanticsError(
            make_diagnostic(
                code, message, source=self._source_name, line=line, column=col, hint=hint
            )
        )

    def _check_call_args(
        self,
        call: ast.Call,
        *,
        max_pos: int | None = None,
        allowed_kwargs: frozenset[str] = frozenset(),
    ) -> dict[str, ast.expr]:
        for arg in call.args:
            if isinstance(arg, ast.Starred):
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    "*args unpacking is not supported",
                    arg,
                )
        if max_pos is not None and len(call.args) > max_pos:
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_ARG",
                f"Too many positional arguments (expected at most {max_pos}, got {len(call.args)})",
                call,
            )
        kw_map: dict[str, ast.expr] = {}
        for kw in call.keywords:
            if kw.arg is None:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    "**kwargs unpacking is not supported",
                    kw,
                )
            if kw.arg not in allowed_kwargs:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    f"Unsupported keyword argument '{kw.arg}'",
                    kw,
                )
            kw_map[kw.arg] = kw.value
        return kw_map

    def parse(self, source: str) -> EtlIR:
        try:
            tree = ast.parse(source, filename=self._source_name)
        except SyntaxError as exc:
            raise ParseError(
                make_diagnostic(
                    "POLARS_SYNTAX_ERROR",
                    exc.msg,
                    source=self._source_name,
                    line=exc.lineno or 1,
                    column=exc.offset or 1,
                )
            ) from exc

        pipelines: list[EtlPipeline] = []
        seen_pipelines: set[str] = set()
        self._name_map = self._extract_name_map(tree)
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name != "polars":
                        raise self._err_unsupported(
                            "POLARS_UNSUPPORTED_IMPORT",
                            f"Unsupported import '{alias.name}'",
                            stmt,
                        )
            elif isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    raise self._err_unsupported(
                        "POLARS_UNSUPPORTED_TARGET",
                        "Only simple variable assignments are supported",
                        stmt,
                    )
                target_id = stmt.targets[0].id
                if target_id == _REGISTRY_VAR:
                    continue
                pipe_name = self._name_map.get(target_id, target_id)
                if pipe_name in seen_pipelines:
                    raise self._err_parse(
                        "POLARS_DUPLICATE_PIPELINE",
                        f"Duplicate pipeline name '{pipe_name}'",
                        stmt,
                    )
                seen_pipelines.add(pipe_name)
                steps = self._parse_chain(stmt.value)
                pipelines.append(EtlPipeline(name=pipe_name, steps=steps))
            elif isinstance(stmt, ast.Expr):
                if "main" in seen_pipelines:
                    raise self._err_parse(
                        "POLARS_DUPLICATE_PIPELINE",
                        "Duplicate pipeline name 'main'",
                        stmt,
                    )
                seen_pipelines.add("main")
                steps = self._parse_chain(stmt.value)
                pipelines.append(EtlPipeline(name="main", steps=steps))
            else:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_STMT",
                    f"Unsupported statement '{type(stmt).__name__}' in Polars pipeline",
                    stmt,
                )

        if not pipelines:
            raise self._err_parse("POLARS_EMPTY", "No Polars pipeline found", tree)
        return EtlIR(pipelines=tuple(pipelines))

    def _extract_name_map(self, tree: ast.Module) -> dict[str, str]:
        """Read the optional pipeline-name registry emitted for sanitized identifiers."""
        name_map: dict[str, str] = {}
        seen_registry = False
        for stmt in tree.body:
            if not (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == _REGISTRY_VAR
            ):
                continue
            if seen_registry:
                raise self._err_parse(
                    "POLARS_DUPLICATE_REGISTRY",
                    "Duplicate pipeline-name registry assignment",
                    stmt,
                )
            seen_registry = True
            if not isinstance(stmt.value, ast.Dict):
                raise self._err_parse(
                    "POLARS_INVALID_REGISTRY",
                    "Pipeline-name registry must be a dict of string literals",
                    stmt.value,
                )
            for key_node, value_node in zip(stmt.value.keys, stmt.value.values, strict=False):
                if not (
                    isinstance(key_node, ast.Constant)
                    and isinstance(key_node.value, str)
                    and isinstance(value_node, ast.Constant)
                    and isinstance(value_node.value, str)
                ):
                    raise self._err_parse(
                        "POLARS_INVALID_REGISTRY",
                        "Pipeline-name registry must map string literals to string literals",
                        stmt.value,
                    )
                name_map[key_node.value] = value_node.value
        return name_map

    def _resolve_name(self, ident: str) -> str:
        return self._name_map.get(ident, ident)

    def _is_pl_attr(self, node: ast.expr, attr: str) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr == attr
            and isinstance(node.value, ast.Name)
            and node.value.id == "pl"
        )

    def _parse_chain(self, expr: ast.expr) -> tuple[EtlStep, ...]:
        calls: list[ast.Call] = []
        curr: ast.expr = expr
        while isinstance(curr, ast.Call):
            calls.append(curr)
            if isinstance(curr.func, ast.Attribute):
                if isinstance(curr.func.value, ast.Name) and curr.func.value.id == "pl":
                    break
                curr = curr.func.value
            else:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_CALL",
                    "Only pl.* source calls and method chains are supported",
                    curr,
                )
        if not calls:
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_EXPR",
                "Expected a Polars method chain starting from "
                "pl.scan_parquet/scan_csv/read_excel/LazyFrame",
                expr,
            )

        calls.reverse()
        steps: list[EtlStep] = []
        idx = 0
        source_call = calls[0]
        source_step = self._parse_source(source_call)
        steps.append(source_step)
        idx = 1

        # Allow .lazy() immediately after pl.read_excel(...)
        if idx < len(calls):
            first_func = calls[idx].func
            if isinstance(first_func, ast.Attribute) and first_func.attr == "lazy":
                self._check_call_args(calls[idx], max_pos=0)
                idx += 1

        while idx < len(calls):
            call = calls[idx]
            assert isinstance(call.func, ast.Attribute)
            method = call.func.attr
            if method == "select":
                steps.append(self._parse_select(call))
            elif method == "filter":
                steps.append(self._parse_filter(call))
            elif method == "cast":
                steps.append(self._parse_cast(call))
            elif method == "with_columns":
                steps.extend(self._parse_with_columns(call))
            elif method == "join":
                steps.append(self._parse_join(call))
            elif method == "group_by":
                if idx + 1 >= len(calls):
                    raise self._err_parse(
                        "POLARS_INCOMPLETE_GROUP_BY",
                        "group_by(...) must be followed by .agg(...)",
                        call,
                    )
                agg_call = calls[idx + 1]
                if not isinstance(agg_call.func, ast.Attribute) or agg_call.func.attr != "agg":
                    raise self._err_parse(
                        "POLARS_INCOMPLETE_GROUP_BY",
                        "group_by(...) must be followed immediately by .agg(...)",
                        agg_call,
                    )
                steps.append(self._parse_group_by(call, agg_call))
                idx += 1
            elif method == "sort":
                steps.append(self._parse_sort(call))
            elif method == "rename":
                steps.append(self._parse_rename(call))
            elif method == "drop":
                steps.append(self._parse_drop(call))
            elif method == "unique":
                steps.append(self._parse_unique(call))
            else:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_METHOD",
                    f"Unsupported Polars LazyFrame method '.{method}()'",
                    call,
                )
            idx += 1
        return tuple(steps)

    def _parse_source(self, call: ast.Call) -> SourceStep | LiteralTableStep | ConcatStep:
        if self._is_pl_attr(call.func, "concat"):
            kw_map = self._check_call_args(call, max_pos=1, allowed_kwargs=frozenset({"how"}))
            if "how" in kw_map:
                how_val = self._extract_str(kw_map["how"])
                if how_val != "vertical":
                    raise self._err_unsupported(
                        "POLARS_UNSUPPORTED_ARG",
                        f"Only how='vertical' is supported in pl.concat(...), got {how_val!r}",
                        kw_map["how"],
                    )
            if len(call.args) != 1 or not isinstance(call.args[0], (ast.List, ast.Tuple)):
                raise self._err_parse(
                    "POLARS_INVALID_CONCAT",
                    "pl.concat(...) requires a list of pipeline names",
                    call,
                )
            names: list[str] = []
            for el in call.args[0].elts:
                if not isinstance(el, ast.Name):
                    raise self._err_unsupported(
                        "POLARS_UNSUPPORTED_CONCAT_ITEM",
                        "pl.concat(...) items must be pipeline variable names",
                        el,
                    )
                names.append(self._resolve_name(el.id))
            if not names:
                raise self._err_unsupported(
                    "POLARS_EMPTY_CONCAT",
                    "pl.concat(...) requires at least one pipeline",
                    call,
                )
            return ConcatStep(op="concat", pipelines=tuple(names))
        if self._is_pl_attr(call.func, "scan_parquet"):
            kw_map = self._check_call_args(call, max_pos=1, allowed_kwargs=frozenset({"source"}))
            if call.args and "source" in kw_map:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    "scan_parquet(...) received both positional and keyword 'source'",
                    call,
                )
            path = (
                self._extract_str(call.args[0])
                if call.args
                else self._extract_kw_str(call, "source")
            )
            return SourceStep(op="source", format="parquet", path=path)
        if self._is_pl_attr(call.func, "scan_csv"):
            kw_map = self._check_call_args(call, max_pos=1, allowed_kwargs=frozenset({"source"}))
            if call.args and "source" in kw_map:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    "scan_csv(...) received both positional and keyword 'source'",
                    call,
                )
            path = (
                self._extract_str(call.args[0])
                if call.args
                else self._extract_kw_str(call, "source")
            )
            return SourceStep(op="source", format="csv", path=path)
        if self._is_pl_attr(call.func, "read_excel"):
            kw_map = self._check_call_args(
                call, max_pos=1, allowed_kwargs=frozenset({"source", "sheet_name"})
            )
            if call.args and "source" in kw_map:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    "read_excel(...) received both positional and keyword 'source'",
                    call,
                )
            path = (
                self._extract_str(call.args[0])
                if call.args
                else self._extract_kw_str(call, "source")
            )
            if "sheet_name" not in kw_map:
                raise self._err_unsupported(
                    "POLARS_EXCEL_SHEET_REQUIRED",
                    "pl.read_excel(...) requires an explicit sheet_name keyword argument",
                    call,
                )
            sheet = self._extract_str(kw_map["sheet_name"])
            return SourceStep(op="source", format="excel", path=path, sheet=sheet)
        if self._is_pl_attr(call.func, "LazyFrame"):
            return self._parse_literal_frame(call)
        raise self._err_unsupported(
            "POLARS_UNSUPPORTED_SOURCE",
            "Pipeline must begin with pl.scan_parquet(...), pl.scan_csv(...), "
            "pl.read_excel(...), or pl.LazyFrame({...})",
            call,
        )

    def _parse_literal_frame(self, call: ast.Call) -> LiteralTableStep:
        """Parse a ``pl.LazyFrame({'col': [v, ...], ...})`` pipeline head."""
        self._check_call_args(call, max_pos=1)
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Dict):
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_LITERAL_TABLE",
                "pl.LazyFrame(...) head requires a single dict literal "
                "mapping column names to lists of literal values",
                call,
            )
        columns: list[str] = []
        seen_cols: set[str] = set()
        col_values: list[list[LiteralValue]] = []
        for k_node, v_node in zip(call.args[0].keys, call.args[0].values, strict=True):
            if k_node is None:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_LITERAL_TABLE",
                    "Dict unpacking in pl.LazyFrame is unsupported",
                    call,
                )
            col_name = self._extract_str(k_node)
            if col_name in seen_cols:
                raise self._err_parse(
                    "POLARS_DUPLICATE_COLUMN",
                    f"Duplicate column '{col_name}' in pl.LazyFrame",
                    k_node,
                )
            seen_cols.add(col_name)
            columns.append(col_name)
            if not isinstance(v_node, (ast.List, ast.Tuple)):
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_LITERAL_TABLE",
                    "pl.LazyFrame dict values must be lists of literal values",
                    v_node,
                )
            col_values.append([self._parse_literal_const(el) for el in v_node.elts])
        lengths = {len(v) for v in col_values}
        if len(lengths) > 1:
            raise self._err_parse(
                "POLARS_LITERAL_TABLE_LENGTH_MISMATCH",
                "pl.LazyFrame column lists must all have the same length",
                call,
            )
        row_count = lengths.pop() if lengths else 0
        rows = tuple(tuple(col_values[c][r] for c in range(len(columns))) for r in range(row_count))
        return LiteralTableStep(op="literal_table", columns=tuple(columns), rows=rows)

    def _parse_literal_const(self, node: ast.expr) -> LiteralValue:
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, float) and not math.isfinite(val):
                raise self._err_parse(
                    "POLARS_INVALID_NUMBER",
                    f"Non-finite float literal {val!r} is not supported",
                    node,
                )
            if val is None or isinstance(val, bool | int | float | str):
                return val
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_LITERAL",
                f"Unsupported literal value {val!r}",
                node,
            )
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int | float)
            and not isinstance(node.operand.value, bool)
        ):
            val = -node.operand.value
            if isinstance(val, float) and not math.isfinite(val):
                raise self._err_parse(
                    "POLARS_INVALID_NUMBER",
                    f"Non-finite float literal {val!r} is not supported",
                    node,
                )
            return val
        raise self._err_unsupported(
            "POLARS_UNSUPPORTED_LITERAL",
            "Expected a scalar literal (null/boolean/number/string)",
            node,
        )

    def _extract_str(self, node: ast.expr) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        raise self._err_parse("POLARS_EXPECTED_STR", "Expected string literal", node)

    def _extract_kw_str(self, call: ast.Call, name: str) -> str:
        for kw in call.keywords:
            if kw.arg == name:
                return self._extract_str(kw.value)
        raise self._err_parse("POLARS_MISSING_ARG", f"Missing required argument '{name}'", call)

    def _extract_str_list(self, node: ast.expr) -> tuple[str, ...]:
        if isinstance(node, (ast.List, ast.Tuple)):
            return tuple(self._extract_str(el) for el in node.elts)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return (node.value,)
        raise self._err_parse(
            "POLARS_EXPECTED_STR_LIST", "Expected string or list of strings", node
        )

    def _parse_dtype(self, node: ast.expr) -> DataType:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "pl"
            and node.attr in _POLARS_TYPE_MAP
        ):
            return _POLARS_TYPE_MAP[node.attr]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "pl"
            and node.func.attr in _POLARS_TYPE_MAP
        ):
            dtype_name = node.func.attr
            if dtype_name == "Decimal":
                kw_map = self._check_call_args(
                    node, max_pos=2, allowed_kwargs=frozenset({"precision", "scale"})
                )
                prec_node = node.args[0] if len(node.args) >= 1 else kw_map.get("precision")
                scale_node = node.args[1] if len(node.args) >= 2 else kw_map.get("scale")
                if (len(node.args) >= 1 and "precision" in kw_map) or (
                    len(node.args) >= 2 and "scale" in kw_map
                ):
                    raise self._err_unsupported(
                        "POLARS_UNSUPPORTED_ARG",
                        "Duplicate precision/scale arguments in pl.Decimal(...)",
                        node,
                    )
                if not (
                    isinstance(prec_node, ast.Constant)
                    and type(prec_node.value) is int
                    and prec_node.value == 18
                    and isinstance(scale_node, ast.Constant)
                    and type(scale_node.value) is int
                    and scale_node.value == 4
                ):
                    raise self._err_unsupported(
                        "POLARS_UNSUPPORTED_TYPE",
                        "Only pl.Decimal(18, 4) is supported",
                        node,
                    )
                return "decimal"
            self._check_call_args(node, max_pos=0)
            return _POLARS_TYPE_MAP[dtype_name]
        raise self._err_unsupported("POLARS_UNSUPPORTED_TYPE", "Unsupported Polars data type", node)

    def _parse_select(self, call: ast.Call) -> SelectColumnsStep:
        self._check_call_args(call)
        if len(call.args) == 1 and isinstance(call.args[0], (ast.List, ast.Tuple)):
            cols = self._extract_str_list(call.args[0])
        else:
            cols = tuple(self._extract_str(arg) for arg in call.args)
        return SelectColumnsStep(op="select", columns=cols)

    def _parse_filter(self, call: ast.Call) -> FilterRowsStep:
        self._check_call_args(call, max_pos=1)
        if len(call.args) != 1:
            raise self._err_parse(
                "POLARS_INVALID_FILTER",
                "filter(...) requires exactly one predicate expression",
                call,
            )
        return FilterRowsStep(op="filter", predicate=self._parse_expr(call.args[0]))

    def _parse_cast(self, call: ast.Call) -> CastColumnsStep:
        self._check_call_args(call, max_pos=1)
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Dict):
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_CAST",
                "cast(...) requires a dict literal mapping column names to Polars dtypes",
                call,
            )
        casts: list[ColumnCast] = []
        seen_cols: set[str] = set()
        for k_node, v_node in zip(call.args[0].keys, call.args[0].values, strict=True):
            if k_node is None:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_CAST", "Dict unpacking in cast is unsupported", call
                )
            col_name = self._extract_str(k_node)
            if col_name in seen_cols:
                raise self._err_parse(
                    "POLARS_DUPLICATE_COLUMN",
                    f"Duplicate column '{col_name}' in cast(...)",
                    k_node,
                )
            seen_cols.add(col_name)
            casts.append(ColumnCast(column=col_name, data_type=self._parse_dtype(v_node)))
        return CastColumnsStep(op="cast", casts=tuple(casts))

    def _parse_with_columns(self, call: ast.Call) -> list[EtlStep]:
        for arg in call.args:
            if isinstance(arg, ast.Starred):
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    "*args unpacking is unsupported in with_columns",
                    arg,
                )
        for kw in call.keywords:
            if kw.arg is None:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    "**kwargs unpacking is unsupported in with_columns",
                    kw,
                )

        items: list[tuple[str, ast.expr]] = []
        raw_exprs: list[ast.expr] = []
        for arg in call.args:
            if isinstance(arg, (ast.List, ast.Tuple)):
                raw_exprs.extend(arg.elts)
            else:
                raw_exprs.append(arg)

        if not raw_exprs and not call.keywords:
            raise self._err_unsupported(
                "POLARS_EMPTY_WITH_COLUMNS",
                "with_columns(...) requires at least one expression",
                call,
            )

        # Recognize fill_null-only with_columns calls (with or without matching alias).
        fill_cols: list[str] = []
        fill_val: LiteralValue | None = None
        fill_val_set = False
        all_fill_null = bool(raw_exprs) and not call.keywords
        if all_fill_null:
            for raw in raw_exprs:
                target_name: str | None = None
                expr_node = raw
                if (
                    isinstance(raw, ast.Call)
                    and isinstance(raw.func, ast.Attribute)
                    and raw.func.attr == "alias"
                ):
                    self._check_call_args(raw, max_pos=1)
                    if len(raw.args) != 1:
                        all_fill_null = False
                        break
                    target_name = self._extract_str(raw.args[0])
                    expr_node = raw.func.value
                if (
                    isinstance(expr_node, ast.Call)
                    and isinstance(expr_node.func, ast.Attribute)
                    and expr_node.func.attr == "fill_null"
                    and isinstance(expr_node.func.value, ast.Call)
                    and self._is_pl_attr(expr_node.func.value.func, "col")
                ):
                    self._check_call_args(expr_node, max_pos=1)
                    self._check_call_args(expr_node.func.value, max_pos=1)
                    if len(expr_node.args) != 1 or len(expr_node.func.value.args) != 1:
                        all_fill_null = False
                        break
                    col_name = self._extract_str(expr_node.func.value.args[0])
                    if target_name is not None and target_name != col_name:
                        all_fill_null = False
                        break
                    val_expr = self._parse_expr(expr_node.args[0])
                    unwrapped_val: LiteralValue
                    if isinstance(val_expr, LiteralExpr):
                        unwrapped_val = val_expr.value
                    elif (
                        isinstance(val_expr, UnaryExpr)
                        and val_expr.op == "neg"
                        and isinstance(val_expr.operand, LiteralExpr)
                        and isinstance(val_expr.operand.value, int | float)
                        and not isinstance(val_expr.operand.value, bool)
                    ):
                        unwrapped_val = -val_expr.operand.value
                    else:
                        all_fill_null = False
                        break
                    if unwrapped_val is None:
                        raise self._err_unsupported(
                            "POLARS_UNSUPPORTED_FILL_NULL",
                            "fill_null(None) is not supported",
                            expr_node,
                        )
                    if not fill_val_set:
                        fill_val = unwrapped_val
                        fill_val_set = True
                    elif type(unwrapped_val) is not type(fill_val) or unwrapped_val != fill_val:
                        all_fill_null = False
                        break
                    if col_name in fill_cols:
                        raise self._err_unsupported(
                            "POLARS_PARALLEL_WITH_COLUMNS",
                            f"Duplicate target column '{col_name}' in fill_null with_columns(...)",
                            expr_node,
                        )
                    fill_cols.append(col_name)
                else:
                    all_fill_null = False
                    break
        if all_fill_null and fill_cols:
            return [FillNullStep(op="fill_null", columns=tuple(fill_cols), value=fill_val)]

        # Recognize str.replace_all-only with_columns calls -> ReplaceTextStep.
        replace_cols: list[str] = []
        replace_old: str | None = None
        replace_new: str | None = None
        all_replace = bool(raw_exprs) and not call.keywords
        if all_replace:
            for raw in raw_exprs:
                matched = self._match_replace_all(raw)
                if matched is None:
                    all_replace = False
                    break
                col_name, old_val, new_val = matched
                if replace_old is None:
                    replace_old, replace_new = old_val, new_val
                elif old_val != replace_old or new_val != replace_new:
                    all_replace = False
                    break
                if col_name in replace_cols:
                    raise self._err_unsupported(
                        "POLARS_PARALLEL_WITH_COLUMNS",
                        f"Duplicate target column '{col_name}' in replace_all with_columns(...)",
                        raw,
                    )
                replace_cols.append(col_name)
        if all_replace and replace_cols and replace_old is not None and replace_new is not None:
            return [
                ReplaceTextStep(
                    op="replace_text",
                    columns=tuple(replace_cols),
                    old=replace_old,
                    new=replace_new,
                )
            ]

        for raw in raw_exprs:
            if (
                isinstance(raw, ast.Call)
                and isinstance(raw.func, ast.Attribute)
                and raw.func.attr == "alias"
            ):
                self._check_call_args(raw, max_pos=1)
                if len(raw.args) != 1:
                    raise self._err_unsupported(
                        "POLARS_UNSUPPORTED_WITH_COLUMNS",
                        ".alias(...) requires exactly one string argument",
                        raw,
                    )
                items.append((self._extract_str(raw.args[0]), raw.func.value))
            else:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_WITH_COLUMNS",
                    "with_columns expressions must use .alias('name') or keyword arguments",
                    raw,
                )
        for kw in call.keywords:
            assert kw.arg is not None
            items.append((kw.arg, kw.value))

        parsed_items: list[tuple[str, EtlExpr]] = [
            (name, self._parse_expr(val)) for name, val in items
        ]

        if len(parsed_items) > 1:
            seen_targets: set[str] = set()
            for name, parsed_expr in parsed_items:
                if name in seen_targets:
                    raise self._err_unsupported(
                        "POLARS_PARALLEL_WITH_COLUMNS",
                        f"Duplicate target column '{name}' in multi-expression with_columns(...)",
                        call,
                    )
                conflict = _collect_expr_columns(parsed_expr) & seen_targets
                if conflict:
                    conflict_col = sorted(conflict)[0]
                    raise self._err_unsupported(
                        "POLARS_PARALLEL_WITH_COLUMNS",
                        f"Multi-expression with_columns(...) references earlier target column "
                        f"'{conflict_col}' in '{name}'; split into separate .with_columns() calls "
                        "to preserve sequential semantics",
                        call,
                    )
                seen_targets.add(name)

        # Check if all items are simple same-column casts -> normalize to CastColumnsStep.
        casts: list[ColumnCast] = []
        all_casts = bool(parsed_items)
        for name, parsed in parsed_items:
            if (
                isinstance(parsed, CastExpr)
                and isinstance(parsed.expr, ColumnRefExpr)
                and parsed.expr.name == name
            ):
                casts.append(ColumnCast(column=name, data_type=parsed.data_type))
            else:
                all_casts = False
                break
        if all_casts:
            return [CastColumnsStep(op="cast", casts=tuple(casts))]

        return [
            AddColumnStep(op="add_column", name=name, expr=parsed) for name, parsed in parsed_items
        ]

    def _match_replace_all(self, node: ast.expr) -> tuple[str, str, str] | None:
        """Recognize ``pl.col('c').str.replace_all('old', 'new', literal=True)``."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "replace_all"
        ):
            return None
        if len(node.args) != 2 or len(node.keywords) != 1:
            return None
        literal_kw = node.keywords[0]
        if literal_kw.arg != "literal":
            return None
        literal_val = literal_kw.value
        if not (isinstance(literal_val, ast.Constant) and literal_val.value is True):
            return None
        str_attr = node.func.value
        if not (isinstance(str_attr, ast.Attribute) and str_attr.attr == "str"):
            return None
        col_call = str_attr.value
        if not (
            isinstance(col_call, ast.Call)
            and self._is_pl_attr(col_call.func, "col")
            and len(col_call.args) == 1
            and not col_call.keywords
        ):
            return None
        try:
            col_name = self._extract_str(col_call.args[0])
            old_val = self._extract_str(node.args[0])
            new_val = self._extract_str(node.args[1])
        except ParseError:
            return None
        return (col_name, old_val, new_val)

    def _parse_join(self, call: ast.Call) -> JoinStep:
        kw_map = self._check_call_args(
            call, max_pos=1, allowed_kwargs=frozenset({"on", "left_on", "right_on", "how"})
        )
        if not call.args:
            raise self._err_parse(
                "POLARS_MISSING_ARG", "join(...) requires right frame argument", call
            )
        right_node = call.args[0]
        right_pipeline: str
        selected_right: tuple[str, ...] | None = None
        if isinstance(right_node, ast.Name):
            right_pipeline = self._resolve_name(right_node.id)
        elif (
            isinstance(right_node, ast.Call)
            and isinstance(right_node.func, ast.Attribute)
            and right_node.func.attr == "select"
            and isinstance(right_node.func.value, ast.Name)
        ):
            right_pipeline = self._resolve_name(right_node.func.value.id)
            selected_right = self._parse_select(right_node).columns
        else:
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_JOIN_RIGHT",
                "join right operand must be a pipeline variable or var.select([...])",
                right_node,
            )

        if "on" in kw_map:
            if "left_on" in kw_map or "right_on" in kw_map:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    "join(...) cannot specify both 'on' and 'left_on'/'right_on'",
                    call,
                )
            left_on = self._extract_str_list(kw_map["on"])
            right_on = left_on
        else:
            if "left_on" not in kw_map or "right_on" not in kw_map:
                raise self._err_parse(
                    "POLARS_INVALID_JOIN",
                    "join(...) requires 'on' or both 'left_on' and 'right_on'",
                    call,
                )
            left_on = self._extract_str_list(kw_map["left_on"])
            right_on = self._extract_str_list(kw_map["right_on"])

        how: JoinKind = "inner"
        if "how" in kw_map:
            how_str = self._extract_str(kw_map["how"])
            if how_str not in _VALID_JOIN_KINDS:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_JOIN_KIND",
                    f"Unsupported join kind '{how_str}'",
                    kw_map["how"],
                )
            how = how_str  # type: ignore[assignment]

        right_columns: tuple[str, ...] | None = None
        if selected_right is not None:
            right_on_set = set(right_on)
            right_columns = tuple(c for c in selected_right if c not in right_on_set)

        return JoinStep(
            op="join",
            right_pipeline=right_pipeline,
            left_on=left_on,
            right_on=right_on,
            how=how,
            right_columns=right_columns,
        )

    def _parse_group_by(self, group_call: ast.Call, agg_call: ast.Call) -> GroupByStep:
        self._check_call_args(group_call)
        self._check_call_args(agg_call)
        if len(group_call.args) == 1 and isinstance(group_call.args[0], (ast.List, ast.Tuple)):
            keys = self._extract_str_list(group_call.args[0])
        else:
            keys = tuple(self._extract_str(a) for a in group_call.args)

        agg_nodes: list[ast.expr] = []
        for arg in agg_call.args:
            if isinstance(arg, (ast.List, ast.Tuple)):
                agg_nodes.extend(arg.elts)
            else:
                agg_nodes.append(arg)

        aggs: list[AggregationSpec] = []
        for node in agg_nodes:
            aggs.append(self._parse_agg_spec(node))
        return GroupByStep(op="group_by", keys=keys, aggregations=tuple(aggs))

    def _parse_agg_spec(self, node: ast.expr) -> AggregationSpec:
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "alias"
        ):
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_AGG",
                "Aggregation expressions must end with .alias('name')",
                node,
            )
        self._check_call_args(node, max_pos=1)
        if len(node.args) != 1:
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_AGG",
                "Aggregation .alias(...) requires exactly one string argument",
                node,
            )
        alias = self._extract_str(node.args[0])
        inner = node.func.value
        if isinstance(inner, ast.Call) and self._is_pl_attr(inner.func, "len"):
            self._check_call_args(inner, max_pos=0)
            return AggregationSpec(alias=alias, func="count", column=None)
        if (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr in _POLARS_AGG_MAP
        ):
            self._check_call_args(inner, max_pos=0)
            col_expr = self._parse_pl_col(inner.func.value)
            return AggregationSpec(
                alias=alias, func=_POLARS_AGG_MAP[inner.func.attr], column=col_expr.name
            )
        raise self._err_unsupported(
            "POLARS_UNSUPPORTED_AGG",
            "Unsupported Polars aggregation expression",
            inner,
        )

    def _parse_sort(self, call: ast.Call) -> SortStep:
        kw_map = self._check_call_args(call, allowed_kwargs=frozenset({"by", "descending"}))
        if "by" in kw_map:
            if call.args:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    "sort(...) cannot specify both positional columns and 'by'",
                    call,
                )
            cols = self._extract_str_list(kw_map["by"])
        else:
            if not call.args:
                raise self._err_parse(
                    "POLARS_MISSING_ARG", "sort(...) requires at least one sort column", call
                )
            if len(call.args) == 1 and isinstance(call.args[0], (ast.List, ast.Tuple)):
                cols = self._extract_str_list(call.args[0])
            else:
                cols = tuple(self._extract_str(a) for a in call.args)

        descending_flags: tuple[bool, ...] = tuple(False for _ in cols)
        if "descending" in kw_map:
            desc_val = kw_map["descending"]
            if isinstance(desc_val, ast.Constant) and isinstance(desc_val.value, bool):
                descending_flags = tuple(desc_val.value for _ in cols)
            elif isinstance(desc_val, (ast.List, ast.Tuple)):
                flags: list[bool] = []
                for el in desc_val.elts:
                    if isinstance(el, ast.Constant) and isinstance(el.value, bool):
                        flags.append(el.value)
                    else:
                        raise self._err_parse(
                            "POLARS_EXPECTED_BOOL",
                            "Expected boolean in sort descending list",
                            el,
                        )
                descending_flags = tuple(flags)
            else:
                raise self._err_parse(
                    "POLARS_EXPECTED_BOOL",
                    "Expected boolean or list of booleans for 'descending'",
                    desc_val,
                )
        if len(descending_flags) != len(cols):
            raise self._err_parse(
                "POLARS_SORT_LENGTH_MISMATCH",
                "Length of 'descending' must match number of sort columns",
                call,
            )
        return SortStep(
            op="sort",
            by=tuple(
                SortKey(column=c, descending=d) for c, d in zip(cols, descending_flags, strict=True)
            ),
        )

    def _parse_rename(self, call: ast.Call) -> RenameColumnsStep:
        self._check_call_args(call, max_pos=1)
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Dict):
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_RENAME",
                "rename(...) requires a dict literal mapping old names to new names",
                call,
            )
        pairs: list[ColumnRename] = []
        seen_old: set[str] = set()
        for k_node, v_node in zip(call.args[0].keys, call.args[0].values, strict=True):
            if k_node is None:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_RENAME", "Dict unpacking in rename is unsupported", call
                )
            old_name = self._extract_str(k_node)
            if old_name in seen_old:
                raise self._err_parse(
                    "POLARS_DUPLICATE_COLUMN",
                    f"Duplicate source column '{old_name}' in rename(...)",
                    k_node,
                )
            seen_old.add(old_name)
            pairs.append(
                ColumnRename(
                    old_name=old_name,
                    new_name=self._extract_str(v_node),
                )
            )
        return RenameColumnsStep(op="rename", mapping=tuple(pairs))

    def _parse_drop(self, call: ast.Call) -> DropColumnsStep:
        self._check_call_args(call)
        if len(call.args) == 1 and isinstance(call.args[0], (ast.List, ast.Tuple)):
            cols = self._extract_str_list(call.args[0])
        else:
            cols = tuple(self._extract_str(a) for a in call.args)
        return DropColumnsStep(op="drop", columns=cols)

    def _parse_unique(self, call: ast.Call) -> DistinctStep:
        kw_map = self._check_call_args(
            call, max_pos=1, allowed_kwargs=frozenset({"subset", "keep"})
        )
        if call.args and "subset" in kw_map:
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_ARG",
                "unique(...) cannot specify both positional subset and keyword 'subset'",
                call,
            )
        if "keep" in kw_map:
            keep_val = self._extract_str(kw_map["keep"])
            if keep_val != "any":
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_ARG",
                    f"Only keep='any' is supported in unique(...), got {keep_val!r}",
                    kw_map["keep"],
                )
        cols: tuple[str, ...] | None = None
        subset_node: ast.expr | None = call.args[0] if call.args else kw_map.get("subset")
        if subset_node is not None:
            if isinstance(subset_node, ast.Constant) and subset_node.value is None:
                cols = None
            else:
                cols = self._extract_str_list(subset_node)
                if not cols:
                    raise self._err_unsupported(
                        "POLARS_EMPTY_UNIQUE",
                        "unique(subset=[]) cannot have an empty column list",
                        subset_node,
                    )
        return DistinctStep(op="distinct", columns=cols)

    def _parse_pl_col(self, node: ast.expr) -> ColumnRefExpr:
        if isinstance(node, ast.Call) and self._is_pl_attr(node.func, "col"):
            self._check_call_args(node, max_pos=1)
            if len(node.args) == 1:
                return ColumnRefExpr(kind="column", name=self._extract_str(node.args[0]))
        raise self._err_unsupported("POLARS_EXPECTED_COL", "Expected pl.col('name')", node)

    def _match_cast_to_string(self, node: ast.expr) -> ast.expr | None:
        """If ``node`` is ``<inner>.cast(pl.String)`` (or Utf8), return ``<inner>``."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "cast"
            and len(node.args) == 1
            and not node.keywords
        ):
            return None
        try:
            if self._parse_dtype(node.args[0]) == "string":
                return node.func.value
        except (ParseError, UnsupportedSemanticsError):
            return None
        return None

    def _try_parse_safe_cast(self, node: ast.Call) -> CastExpr | None:
        """Recognize Polars 2.x canonical safe casts for date, datetime, and bool."""
        if not isinstance(node.func, ast.Attribute):
            return None
        method = node.func.attr

        # <expr>.cast(pl.String).str.slice(0, 10).str.to_date()
        if (
            method == "to_date"
            and not node.args
            and not node.keywords
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "str"
        ):
            slice_call = node.func.value.value
            if (
                isinstance(slice_call, ast.Call)
                and isinstance(slice_call.func, ast.Attribute)
                and slice_call.func.attr == "slice"
                and len(slice_call.args) == 2
                and not slice_call.keywords
                and isinstance(slice_call.args[0], ast.Constant)
                and type(slice_call.args[0].value) is int
                and slice_call.args[0].value == 0
                and isinstance(slice_call.args[1], ast.Constant)
                and type(slice_call.args[1].value) is int
                and slice_call.args[1].value == 10
                and isinstance(slice_call.func.value, ast.Attribute)
                and slice_call.func.value.attr == "str"
            ):
                inner = self._match_cast_to_string(slice_call.func.value.value)
                if inner is not None:
                    return CastExpr(kind="cast", expr=self._parse_expr(inner), data_type="date")

        # <expr>.cast(pl.String).str.to_datetime()
        if (
            method == "to_datetime"
            and not node.args
            and not node.keywords
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "str"
        ):
            inner = self._match_cast_to_string(node.func.value.value)
            if inner is not None:
                return CastExpr(kind="cast", expr=self._parse_expr(inner), data_type="datetime")

        # <expr>.cast(pl.String).str.to_lowercase().replace_strict(
        #     {'true': True, 'false': False, '1': True, '0': False},
        #     return_dtype=pl.Boolean,
        # )
        if (
            method == "replace_strict"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Dict)
            and len(node.keywords) == 1
            and node.keywords[0].arg == "return_dtype"
        ):
            try:
                ret_dtype = self._parse_dtype(node.keywords[0].value)
            except (ParseError, UnsupportedSemanticsError):
                return None
            if ret_dtype != "bool":
                return None
            mapping: dict[str, bool] = {}
            for k_node, v_node in zip(node.args[0].keys, node.args[0].values, strict=True):
                if (
                    isinstance(k_node, ast.Constant)
                    and isinstance(k_node.value, str)
                    and isinstance(v_node, ast.Constant)
                    and type(v_node.value) is bool
                ):
                    mapping[k_node.value] = v_node.value
                else:
                    return None
            if mapping != _BOOL_CAST_MAP:
                return None
            lower_call = node.func.value
            if (
                isinstance(lower_call, ast.Call)
                and isinstance(lower_call.func, ast.Attribute)
                and lower_call.func.attr == "to_lowercase"
                and not lower_call.args
                and not lower_call.keywords
                and isinstance(lower_call.func.value, ast.Attribute)
                and lower_call.func.value.attr == "str"
            ):
                inner = self._match_cast_to_string(lower_call.func.value.value)
                if inner is not None:
                    return CastExpr(kind="cast", expr=self._parse_expr(inner), data_type="bool")

        return None

    def _parse_expr(self, node: ast.expr) -> EtlExpr:
        self._expr_depth += 1
        if self._expr_depth > _MAX_EXPR_DEPTH:
            self._expr_depth -= 1
            raise self._err_parse(
                "POLARS_EXPRESSION_TOO_DEEP",
                f"Expression nesting exceeds maximum depth of {_MAX_EXPR_DEPTH}",
                node,
            )
        try:
            return self._parse_expr_inner(node)
        finally:
            self._expr_depth -= 1

    def _parse_expr_inner(self, node: ast.expr) -> EtlExpr:
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, float) and not math.isfinite(val):
                raise self._err_parse(
                    "POLARS_INVALID_NUMBER",
                    f"Non-finite float literal {val!r} is not supported",
                    node,
                )
            if val is None or isinstance(val, (bool, int, float, str)):
                return LiteralExpr(kind="literal", value=val)
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_LITERAL",
                f"Unsupported literal value {val!r}",
                node,
            )
        if isinstance(node, ast.Call):
            if self._is_pl_attr(node.func, "col"):
                self._check_call_args(node, max_pos=1)
                if len(node.args) != 1:
                    raise self._err_unsupported(
                        "POLARS_EXPECTED_COL", "Expected pl.col('name')", node
                    )
                return ColumnRefExpr(kind="column", name=self._extract_str(node.args[0]))
            if self._is_pl_attr(node.func, "lit"):
                self._check_call_args(node, max_pos=1)
                if len(node.args) != 1:
                    raise self._err_unsupported(
                        "POLARS_UNSUPPORTED_EXPR_CALL",
                        "pl.lit(...) requires exactly one argument",
                        node,
                    )
                return self._parse_expr(node.args[0])
            if self._is_pl_attr(node.func, "concat_str"):
                kw_map = self._check_call_args(
                    node, max_pos=1, allowed_kwargs=frozenset({"ignore_nulls", "separator"})
                )
                if "ignore_nulls" in kw_map:
                    ign = kw_map["ignore_nulls"]
                    if not (isinstance(ign, ast.Constant) and ign.value is True):
                        raise self._err_unsupported(
                            "POLARS_UNSUPPORTED_ARG",
                            "pl.concat_str(...) only supports ignore_nulls=True",
                            ign,
                        )
                if "separator" in kw_map:
                    sep = kw_map["separator"]
                    if not (isinstance(sep, ast.Constant) and sep.value == ""):
                        raise self._err_unsupported(
                            "POLARS_UNSUPPORTED_ARG",
                            "pl.concat_str(...) with non-empty separator is not supported",
                            sep,
                        )
                if len(node.args) != 1 or not isinstance(node.args[0], (ast.List, ast.Tuple)):
                    raise self._err_parse(
                        "POLARS_INVALID_CONCAT_STR",
                        "pl.concat_str(...) requires a list of expressions",
                        node,
                    )
                if not node.args[0].elts:
                    raise self._err_unsupported(
                        "POLARS_EMPTY_CONCAT_STR",
                        "pl.concat_str(...) requires at least one expression",
                        node,
                    )
                return FuncCallExpr(
                    kind="func_call",
                    func="concat",
                    args=tuple(self._parse_expr(el) for el in node.args[0].elts),
                )
            safe_cast = self._try_parse_safe_cast(node)
            if safe_cast is not None:
                return safe_cast
            if isinstance(node.func, ast.Attribute):
                method = node.func.attr
                if isinstance(node.func.value, ast.Attribute):
                    ns_attr = node.func.value.attr
                    str_map: dict[str, EtlFuncName] = {
                        "to_uppercase": "upper",
                        "to_lowercase": "lower",
                        "strip_chars": "trim",
                    }
                    if ns_attr == "str" and method in str_map:
                        self._check_call_args(node, max_pos=0)
                        return FuncCallExpr(
                            kind="func_call",
                            func=str_map[method],
                            args=(self._parse_expr(node.func.value.value),),
                        )
                    if ns_attr == "dt" and method in _DT_FUNCS:
                        self._check_call_args(node, max_pos=0)
                        return FuncCallExpr(
                            kind="func_call",
                            func=_DT_FUNCS[method],
                            args=(self._parse_expr(node.func.value.value),),
                        )
                if method == "is_null":
                    self._check_call_args(node, max_pos=0)
                    return IsNullExpr(
                        kind="is_null", expr=self._parse_expr(node.func.value), negated=False
                    )
                if method == "is_not_null":
                    self._check_call_args(node, max_pos=0)
                    return IsNullExpr(
                        kind="is_null", expr=self._parse_expr(node.func.value), negated=True
                    )
                if method == "cast":
                    kw_map = self._check_call_args(
                        node, max_pos=1, allowed_kwargs=frozenset({"strict"})
                    )
                    if "strict" in kw_map:
                        strict_val = kw_map["strict"]
                        if not (isinstance(strict_val, ast.Constant) and strict_val.value is True):
                            raise self._err_unsupported(
                                "POLARS_UNSUPPORTED_ARG",
                                "cast(..., strict=False) is not supported",
                                strict_val,
                            )
                    if len(node.args) != 1:
                        raise self._err_unsupported(
                            "POLARS_UNSUPPORTED_CAST",
                            "cast(...) requires exactly one dtype argument",
                            node,
                        )
                    dtype = self._parse_dtype(node.args[0])
                    # Recognize <expr>.dt.{year,month,day}().cast(pl.Int64)
                    inner_val = node.func.value
                    if (
                        dtype == "int64"
                        and isinstance(inner_val, ast.Call)
                        and isinstance(inner_val.func, ast.Attribute)
                        and inner_val.func.attr in _DT_FUNCS
                        and isinstance(inner_val.func.value, ast.Attribute)
                        and inner_val.func.value.attr == "dt"
                    ):
                        self._check_call_args(inner_val, max_pos=0)
                        return FuncCallExpr(
                            kind="func_call",
                            func=_DT_FUNCS[inner_val.func.attr],
                            args=(self._parse_expr(inner_val.func.value.value),),
                        )
                    return CastExpr(
                        kind="cast",
                        expr=self._parse_expr(inner_val),
                        data_type=dtype,
                    )
                if method == "otherwise":
                    self._check_call_args(node, max_pos=1)
                    if len(node.args) == 1:
                        then_call = node.func.value
                        if (
                            isinstance(then_call, ast.Call)
                            and isinstance(then_call.func, ast.Attribute)
                            and then_call.func.attr == "then"
                        ):
                            self._check_call_args(then_call, max_pos=1)
                            when_call = then_call.func.value
                            if (
                                len(then_call.args) == 1
                                and isinstance(when_call, ast.Call)
                                and self._is_pl_attr(when_call.func, "when")
                            ):
                                self._check_call_args(when_call, max_pos=1)
                                if len(when_call.args) == 1:
                                    return IfExpr(
                                        kind="if",
                                        condition=self._parse_expr(when_call.args[0]),
                                        then_expr=self._parse_expr(then_call.args[0]),
                                        else_expr=self._parse_expr(node.args[0]),
                                    )
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_EXPR_CALL",
                "Unsupported function/method call in Polars expression",
                node,
            )
        if isinstance(node, ast.BinOp):
            op_map: dict[type[ast.operator], BinaryOp] = {
                ast.Add: "add",
                ast.Sub: "sub",
                ast.Mult: "mul",
                ast.Div: "div",
                ast.BitAnd: "and",
                ast.BitOr: "or",
            }
            op_type = type(node.op)
            if op_type not in op_map:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_BINOP",
                    f"Unsupported binary operator '{op_type.__name__}'",
                    node,
                )
            return BinaryExpr(
                kind="binary",
                op=op_map[op_type],
                left=self._parse_expr(node.left),
                right=self._parse_expr(node.right),
            )
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return UnaryExpr(kind="unary", op="neg", operand=self._parse_expr(node.operand))
            if isinstance(node.op, ast.Invert):
                return UnaryExpr(kind="unary", op="not", operand=self._parse_expr(node.operand))
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_UNARYOP",
                f"Unsupported unary operator '{type(node.op).__name__}'",
                node,
            )
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            cmp_map: dict[type[ast.cmpop], BinaryOp] = {
                ast.Eq: "eq",
                ast.NotEq: "ne",
                ast.Lt: "lt",
                ast.LtE: "le",
                ast.Gt: "gt",
                ast.GtE: "ge",
            }
            cmp_type = type(node.ops[0])
            if cmp_type not in cmp_map:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_CMP",
                    f"Unsupported comparison operator '{cmp_type.__name__}'",
                    node,
                )
            left_expr = self._parse_expr(node.left)
            right_expr = self._parse_expr(node.comparators[0])
            if cmp_type in (ast.Eq, ast.NotEq) and (
                (isinstance(left_expr, LiteralExpr) and left_expr.value is None)
                or (isinstance(right_expr, LiteralExpr) and right_expr.value is None)
            ):
                raise self._err_unsupported(
                    "POLARS_NULL_COMPARISON",
                    "Comparing against None with == or != is not supported in Polars",
                    node,
                    hint="Use .is_null() or .is_not_null()",
                )
            return BinaryExpr(
                kind="binary",
                op=cmp_map[cmp_type],
                left=left_expr,
                right=right_expr,
            )
        raise self._err_unsupported(
            "POLARS_UNSUPPORTED_EXPR",
            f"Unsupported AST node '{type(node).__name__}' in Polars expression",
            node,
        )


def parse_polars(source: str, *, source_name: str = "<polars>") -> EtlIR:
    """Parse a safe-subset Polars LazyFrame Python script into canonical EtlIR."""
    return _PolarsParser(source_name).parse(source)
