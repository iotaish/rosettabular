# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2027-01-01

### Added

- English `README.md` with PyPI / Python / CI / MIT badges, Japanese `README.ja.md`, and `CHANGELOG.md` (#15).
- Python 3.13 and 3.14 support in CI matrix and package classifiers (#15).
- `.pbix` embedding for calculated columns (`DimensionIR`, including single-hop and multi-hop cross-table `RELATED(...)` lookups along unique many-to-one paths, materialized in table/column dependency order and re-stamped as `Type = 2` DAX columns) and explicit ETL M partition queries (`Partition.QueryDefinition` via `emit_m`, with auxiliary pipelines stored in the model `Expression` table, `PBIX_AUXILIARY_M_EMBEDDED_AS_EXPRESSION` warning, and symmetric read/audit support via `m_parameters` excluding `IsParameterQuery` scalar parameters) (#16, #17).
- Power Query M `#table(...)` literal table parsing (both column-list and `type table [...]` schema forms) (#17).
- Excel formula safe-subset expansion: `AVERAGEIFS`, `AND`, `OR`, `NOT`, `ISBLANK` (with `NOT(ISBLANK(...))` negation folding) in both aggregate and row contexts, row scalar functions `UPPER`, `LOWER`, `TRIM`, `CONCATENATE`, `YEAR`, `MONTH`, `DAY`, arity validation (`EXCEL_FORMULA_INVALID_ARITY` / `EXCEL_EMIT_INVALID_ARITY`), and expression nesting depth guards (`EXCEL_FORMULA_EXPRESSION_TOO_DEEP`) (#18).

### Fixed

- Self-table qualified `ColumnExpr(table=table_name, ...)` now emits `table[column]` instead of invalid `RELATED(table[column])` in DAX row context (#17).
- Rounded sub-microsecond residual nanoseconds when converting pandas `Timestamp` values in `.pbix` import, eliminating `UserWarning: Discarding nonzero nanoseconds in conversion` (#17).

## [0.5.0] - 2026-12-21

### Added

- `.pbix` writing via the optional `rosettabular[pbix]` extra (`pbix-mcp`), embedding data tables across all seven canonical types (`Decimal` precision preserved, `date` mapped to `DateTime`), DAX measures, and many-to-one relationships with atomic file replacement (#8, #9).
- Cross-validation test suite comparing M and DAX parsers against `pbi-parsers` (dev-only dependency), plus documentation of `datamashup.py` design boundaries (#10).
- GitHub Actions release workflow with PyPI Trusted Publishing (OIDC), wheel metadata checks, and isolated clean-venv CLI smoke tests (#14).
- MIT `LICENSE`, `src/rosettabular/py.typed` marker, `Typing :: Typed` classifier, and `Changelog` project URL (#13, #14).

### Fixed

- ETL / M / Polars soundness and roundtrip fidelity: 3-argument `Table.TransformColumnTypes`, linear `let` dataflow validation, `not` precedence, Polars `.join()` defaulting to `inner`, Polars 2.x safe casts, `Int64` date functions, identifier/reserved-word escaping, and recursion-depth guards (#12).
- Semantic / TMDL / DAX / Malloy / Excel formula soundness: `pick` parenthesization, `DIVIDE` `is null` guards, non-destructive `compile_malloy` temp files, reserved-word quoting, rejection of unknown clauses / cross-table aggregations / `isActive: false`, multiline TMDL DAX/M fences, and cross-table `SUMIFS`/`COUNTIFS` guards (#11).
- Projects / Excel I/O / audit / CLI soundness: `safe_child_path` traversal protection, `IsActive = 0` relationship skip fix, empty-table type preservation, Excel mixed-type / totals-row / `"="` string handling, live Excel formula auditing, PBIP UTF-8 BOM / `expressions.tmdl` / `LiteralTableStep` loading, parameterized DuckDB queries in generated `main.py`, numeric Excel sheet names, `validate --format malloy` working-directory resolution, and stderr diagnostic formatting (#13).

### Removed

- Unused runtime dependency `xlsxwriter` (#13).

## [0.4.0] - 2026-12-20

### Added

- Real-world Power Query M syntax support: `Table.FromRows` (literal and embedded base64/deflate/JSON), `Table.ReplaceValue` with `Replacer.ReplaceText`, `Excel.Workbook` navigation syntax, referenced `Table.PromoteHeaders`, M string escapes, and `M_UNSUPPORTED_CLOUD_SOURCE` diagnostics (#6).
- Bidirectional Excel structured-reference formulas (`SUM`, `AVERAGE`, `COUNT`, `COUNTA`, `MIN`, `MAX`, `SUMIFS`, `COUNTIFS`, `IF`, arithmetic/comparisons, `Table[col]`, `Table[[#This Row],[col]]`) with real Excel Tables and live `Summary` sheets (#5).
- Project-wide bidirectional conversion across PBIP, `.pbit`, `.pbix` (read), `.xlsx`, and runnable `uv` Python projects (#3).
- Safe-subset expansion, Malloy `is not null` conformance, and `audit` coverage diagnostics (#4).
- Initial canonical IR, parsers, emitters, Excel-to-Parquet helper, CLI, and CI workflow (#2).

### Fixed

- Deterministic sanitization and roundtrip name restoration for non-identifier Polars pipeline names (#7).

[Unreleased]: https://github.com/iotaish/rosettabular/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/iotaish/rosettabular/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/iotaish/rosettabular/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/iotaish/rosettabular/releases/tag/v0.4.0
