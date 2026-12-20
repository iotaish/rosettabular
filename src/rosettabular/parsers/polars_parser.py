"""Polars LazyFrame pipeline parser converting safe-subset Python into EtlIR."""

from __future__ import annotations

import ast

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


class _PolarsParser:
    def __init__(self, source_name: str) -> None:
        self._source_name = source_name
        self._name_map: dict[str, str] = {}

    def _span(self, node: ast.AST) -> tuple[int, int]:
        return (getattr(node, "lineno", 1), getattr(node, "col_offset", 0) + 1)

    def _err_parse(self, code: str, message: str, node: ast.AST) -> ParseError:
        line, col = self._span(node)
        return ParseError(
            make_diagnostic(code, message, source=self._source_name, line=line, column=col)
        )

    def _err_unsupported(self, code: str, message: str, node: ast.AST) -> UnsupportedSemanticsError:
        line, col = self._span(node)
        return UnsupportedSemanticsError(
            make_diagnostic(code, message, source=self._source_name, line=line, column=col)
        )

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
                steps = self._parse_chain(stmt.value)
                pipelines.append(
                    EtlPipeline(name=self._name_map.get(target_id, target_id), steps=steps)
                )
            elif isinstance(stmt, ast.Expr):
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
        for stmt in tree.body:
            if not (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == _REGISTRY_VAR
            ):
                continue
            if name_map:
                raise self._err_parse(
                    "POLARS_DUPLICATE_REGISTRY",
                    "Duplicate pipeline-name registry assignment",
                    stmt,
                )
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
            return ConcatStep(op="concat", pipelines=tuple(names))
        if self._is_pl_attr(call.func, "scan_parquet"):
            path = (
                self._extract_str(call.args[0])
                if call.args
                else self._extract_kw_str(call, "source")
            )
            return SourceStep(op="source", format="parquet", path=path)
        if self._is_pl_attr(call.func, "scan_csv"):
            path = (
                self._extract_str(call.args[0])
                if call.args
                else self._extract_kw_str(call, "source")
            )
            return SourceStep(op="source", format="csv", path=path)
        if self._is_pl_attr(call.func, "read_excel"):
            path = (
                self._extract_str(call.args[0])
                if call.args
                else self._extract_kw_str(call, "source")
            )
            sheet: str | None = None
            for kw in call.keywords:
                if kw.arg == "sheet_name":
                    sheet = self._extract_str(kw.value)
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
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Dict):
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_LITERAL_TABLE",
                "pl.LazyFrame(...) head requires a single dict literal "
                "mapping column names to lists of literal values",
                call,
            )
        columns: list[str] = []
        col_values: list[list[LiteralValue]] = []
        for k_node, v_node in zip(call.args[0].keys, call.args[0].values, strict=True):
            if k_node is None:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_LITERAL_TABLE",
                    "Dict unpacking in pl.LazyFrame is unsupported",
                    call,
                )
            columns.append(self._extract_str(k_node))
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
            return -node.operand.value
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
            return _POLARS_TYPE_MAP[node.func.attr]
        raise self._err_unsupported("POLARS_UNSUPPORTED_TYPE", "Unsupported Polars data type", node)

    def _parse_select(self, call: ast.Call) -> SelectColumnsStep:
        if len(call.args) == 1 and isinstance(call.args[0], (ast.List, ast.Tuple)):
            cols = self._extract_str_list(call.args[0])
        else:
            cols = tuple(self._extract_str(arg) for arg in call.args)
        return SelectColumnsStep(op="select", columns=cols)

    def _parse_filter(self, call: ast.Call) -> FilterRowsStep:
        if len(call.args) != 1:
            raise self._err_parse(
                "POLARS_INVALID_FILTER",
                "filter(...) requires exactly one predicate expression",
                call,
            )
        return FilterRowsStep(op="filter", predicate=self._parse_expr(call.args[0]))

    def _parse_cast(self, call: ast.Call) -> CastColumnsStep:
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Dict):
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_CAST",
                "cast(...) requires a dict literal mapping column names to Polars dtypes",
                call,
            )
        casts: list[ColumnCast] = []
        for k_node, v_node in zip(call.args[0].keys, call.args[0].values, strict=True):
            if k_node is None:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_CAST", "Dict unpacking in cast is unsupported", call
                )
            casts.append(
                ColumnCast(column=self._extract_str(k_node), data_type=self._parse_dtype(v_node))
            )
        return CastColumnsStep(op="cast", casts=tuple(casts))

    def _parse_with_columns(self, call: ast.Call) -> list[EtlStep]:
        items: list[tuple[str, ast.expr]] = []
        raw_exprs: list[ast.expr] = []
        for arg in call.args:
            if isinstance(arg, (ast.List, ast.Tuple)):
                raw_exprs.extend(arg.elts)
            else:
                raw_exprs.append(arg)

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
                    and len(raw.args) == 1
                ):
                    target_name = self._extract_str(raw.args[0])
                    expr_node = raw.func.value
                if (
                    isinstance(expr_node, ast.Call)
                    and isinstance(expr_node.func, ast.Attribute)
                    and expr_node.func.attr == "fill_null"
                    and len(expr_node.args) == 1
                    and isinstance(expr_node.func.value, ast.Call)
                    and self._is_pl_attr(expr_node.func.value.func, "col")
                    and len(expr_node.func.value.args) == 1
                ):
                    col_name = self._extract_str(expr_node.func.value.args[0])
                    if target_name is not None and target_name != col_name:
                        all_fill_null = False
                        break
                    val_expr = self._parse_expr(expr_node.args[0])
                    if not isinstance(val_expr, LiteralExpr):
                        all_fill_null = False
                        break
                    if not fill_val_set:
                        fill_val = val_expr.value
                        fill_val_set = True
                    elif type(val_expr.value) is not type(fill_val) or val_expr.value != fill_val:
                        all_fill_null = False
                        break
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
                and len(raw.args) == 1
            ):
                items.append((self._extract_str(raw.args[0]), raw.func.value))
            else:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_WITH_COLUMNS",
                    "with_columns expressions must use .alias('name') or keyword arguments",
                    raw,
                )
        for kw in call.keywords:
            if kw.arg is None:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_WITH_COLUMNS",
                    "**kwargs unpacking is unsupported in with_columns",
                    call,
                )
            items.append((kw.arg, kw.value))

        # Check if all items are simple same-column casts -> normalize to CastColumnsStep.
        casts: list[ColumnCast] = []
        all_casts = bool(items)
        for name, val in items:
            parsed = self._parse_expr(val)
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
            AddColumnStep(op="add_column", name=name, expr=self._parse_expr(val))
            for name, val in items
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

        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
        if "on" in kw_map:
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

        how: JoinKind = "left"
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
            and len(node.args) == 1
        ):
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_AGG",
                "Aggregation expressions must end with .alias('name')",
                node,
            )
        alias = self._extract_str(node.args[0])
        inner = node.func.value
        if isinstance(inner, ast.Call) and self._is_pl_attr(inner.func, "len"):
            return AggregationSpec(alias=alias, func="count", column=None)
        if (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr in _POLARS_AGG_MAP
            and not inner.args
        ):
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
        if len(call.args) == 1 and isinstance(call.args[0], (ast.List, ast.Tuple)):
            cols = self._extract_str_list(call.args[0])
        else:
            cols = tuple(self._extract_str(a) for a in call.args)

        descending_flags: tuple[bool, ...] = tuple(False for _ in cols)
        for kw in call.keywords:
            if kw.arg == "descending":
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                    descending_flags = tuple(kw.value.value for _ in cols)
                elif isinstance(kw.value, (ast.List, ast.Tuple)):
                    flags: list[bool] = []
                    for el in kw.value.elts:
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
                        kw.value,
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
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Dict):
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_RENAME",
                "rename(...) requires a dict literal mapping old names to new names",
                call,
            )
        pairs: list[ColumnRename] = []
        for k_node, v_node in zip(call.args[0].keys, call.args[0].values, strict=True):
            if k_node is None:
                raise self._err_unsupported(
                    "POLARS_UNSUPPORTED_RENAME", "Dict unpacking in rename is unsupported", call
                )
            pairs.append(
                ColumnRename(
                    old_name=self._extract_str(k_node),
                    new_name=self._extract_str(v_node),
                )
            )
        return RenameColumnsStep(op="rename", mapping=tuple(pairs))

    def _parse_drop(self, call: ast.Call) -> DropColumnsStep:
        if len(call.args) == 1 and isinstance(call.args[0], (ast.List, ast.Tuple)):
            cols = self._extract_str_list(call.args[0])
        else:
            cols = tuple(self._extract_str(a) for a in call.args)
        return DropColumnsStep(op="drop", columns=cols)

    def _parse_unique(self, call: ast.Call) -> DistinctStep:
        cols: tuple[str, ...] | None = None
        if call.args:
            cols = self._extract_str_list(call.args[0])
        for kw in call.keywords:
            if kw.arg == "subset":
                cols = self._extract_str_list(kw.value)
        return DistinctStep(op="distinct", columns=cols)

    def _parse_pl_col(self, node: ast.expr) -> ColumnRefExpr:
        if (
            isinstance(node, ast.Call)
            and self._is_pl_attr(node.func, "col")
            and len(node.args) == 1
        ):
            return ColumnRefExpr(kind="column", name=self._extract_str(node.args[0]))
        raise self._err_unsupported("POLARS_EXPECTED_COL", "Expected pl.col('name')", node)

    def _parse_expr(self, node: ast.expr) -> EtlExpr:
        if isinstance(node, ast.Constant):
            val = node.value
            if val is None or isinstance(val, (bool, int, float, str)):
                return LiteralExpr(kind="literal", value=val)
            raise self._err_unsupported(
                "POLARS_UNSUPPORTED_LITERAL",
                f"Unsupported literal value {val!r}",
                node,
            )
        if isinstance(node, ast.Call):
            if self._is_pl_attr(node.func, "col") and len(node.args) == 1:
                return ColumnRefExpr(kind="column", name=self._extract_str(node.args[0]))
            if self._is_pl_attr(node.func, "lit") and len(node.args) == 1:
                return self._parse_expr(node.args[0])
            if self._is_pl_attr(node.func, "concat_str") and len(node.args) == 1:
                arg0 = node.args[0]
                if not isinstance(arg0, (ast.List, ast.Tuple)):
                    raise self._err_parse(
                        "POLARS_INVALID_CONCAT_STR",
                        "pl.concat_str(...) requires a list of expressions",
                        node,
                    )
                return FuncCallExpr(
                    kind="func_call",
                    func="concat",
                    args=tuple(self._parse_expr(el) for el in arg0.elts),
                )
            if isinstance(node.func, ast.Attribute):
                method = node.func.attr
                if isinstance(node.func.value, ast.Attribute) and not node.args:
                    ns_attr = node.func.value.attr
                    str_map: dict[str, EtlFuncName] = {
                        "to_uppercase": "upper",
                        "to_lowercase": "lower",
                        "strip_chars": "trim",
                    }
                    dt_map: dict[str, EtlFuncName] = {
                        "year": "year",
                        "month": "month",
                        "day": "day",
                    }
                    if ns_attr == "str" and method in str_map:
                        return FuncCallExpr(
                            kind="func_call",
                            func=str_map[method],
                            args=(self._parse_expr(node.func.value.value),),
                        )
                    if ns_attr == "dt" and method in dt_map:
                        return FuncCallExpr(
                            kind="func_call",
                            func=dt_map[method],
                            args=(self._parse_expr(node.func.value.value),),
                        )
                if method == "is_null" and not node.args:
                    return IsNullExpr(
                        kind="is_null", expr=self._parse_expr(node.func.value), negated=False
                    )
                if method == "is_not_null" and not node.args:
                    return IsNullExpr(
                        kind="is_null", expr=self._parse_expr(node.func.value), negated=True
                    )
                if method == "cast" and len(node.args) == 1:
                    return CastExpr(
                        kind="cast",
                        expr=self._parse_expr(node.func.value),
                        data_type=self._parse_dtype(node.args[0]),
                    )
                if method == "otherwise" and len(node.args) == 1:
                    then_call = node.func.value
                    if (
                        isinstance(then_call, ast.Call)
                        and isinstance(then_call.func, ast.Attribute)
                        and then_call.func.attr == "then"
                        and len(then_call.args) == 1
                    ):
                        when_call = then_call.func.value
                        if (
                            isinstance(when_call, ast.Call)
                            and self._is_pl_attr(when_call.func, "when")
                            and len(when_call.args) == 1
                        ):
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
            return BinaryExpr(
                kind="binary",
                op=cmp_map[cmp_type],
                left=self._parse_expr(node.left),
                right=self._parse_expr(node.comparators[0]),
            )
        raise self._err_unsupported(
            "POLARS_UNSUPPORTED_EXPR",
            f"Unsupported AST node '{type(node).__name__}' in Polars expression",
            node,
        )


def parse_polars(source: str, *, source_name: str = "<polars>") -> EtlIR:
    """Parse a safe-subset Polars LazyFrame Python script into canonical EtlIR."""
    return _PolarsParser(source_name).parse(source)
