# rosettabular

[![PyPI version](https://img.shields.io/pypi/v/rosettabular.svg)](https://pypi.org/project/rosettabular/)
[![Python versions](https://img.shields.io/pypi/pyversions/rosettabular.svg)](https://pypi.org/project/rosettabular/)
[![CI](https://github.com/iotaish/rosettabular/actions/workflows/ci.yml/badge.svg)](https://github.com/iotaish/rosettabular/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/iotaish/rosettabular/blob/main/LICENSE)

**English** | [日本語](https://github.com/iotaish/rosettabular/blob/main/README.ja.md) | [Changelog](https://github.com/iotaish/rosettabular/blob/main/CHANGELOG.md)

`rosettabular` is a CLI tool and Python library for bidirectional transpilation between Excel / Power BI (`PBIP`, `.pbit`, `.pbix`, `.xlsx`) and runnable `uv` Python projects (Parquet, Polars, Malloy / DuckDB) through a **canonical intermediate representation (IR)**.

## Table of Contents <!-- omit in toc -->

- [1. Architecture](#1-architecture)
- [2. Supported Project Formats](#2-supported-project-formats)
- [3. Generated Python Project Layout](#3-generated-python-project-layout)
- [4. Safe Subsets](#4-safe-subsets)
   - [4.1. ETL Track (M <=> Polars)](#41-etl-track-m--polars)
   - [4.2. Semantic Track (TMDL / DAX <=> Malloy)](#42-semantic-track-tmdl--dax--malloy)
   - [4.3. Excel Formula Track (Structured References <=> IR)](#43-excel-formula-track-structured-references--ir)
- [5. Installation & Setup](#5-installation--setup)
- [6. CLI Usage](#6-cli-usage)
- [7. Development & Verification](#7-development--verification)

## 1. Architecture

`rosettabular` never translates directly between languages or file formats. Every conversion passes through `Parser -> Canonical IR (ProjectIR / ProjectBundle) -> Emitter`. `ProjectIR` combines the ETL layer (`EtlIR`) and the semantic layer (`SemanticIR`); project-level conversions bundle table data alongside the IR in `ProjectBundle`.

```text
[Excel (.xlsx) / Power BI (PBIP, .pbit, .pbix)]
                    │  ▲
               Parser  Emitter
                    ▼  │
           [ProjectBundle / ProjectIR]
           ├── data_tables (Polars DataFrame)
           ├── EtlIR       (M ⇔ Polars LazyFrame)
           └── SemanticIR  (TMDL/DAX ⇔ Malloy)
                    │  ▲
              Emitter  Parser
                    ▼  │
[uv Python Project (data/*.parquet, etl/pipeline.py, semantic/model.malloy, main.py)]
```

## 2. Supported Project Formats

| Format | Read (-> Python project) | Write (Python project ->) |
| :--- | :--- | :--- |
| **PBIP folder** (`*.pbip` + TMDL) | Supported (multiline DAX, M partitions, relationships, bundled data) | Supported (Power BI Desktop-compatible layout) |
| **`.pbit`** (template) | Supported (`DataModelSchema` JSON + `DataMashup`) | Supported (UTF-16 LE `DataModelSchema` + `DataMashup` ZIP) |
| **`.pbix`** (single binary) | Supported (extracts data, M, DAX, and relationships via `pbixray`) | Supported (via optional extra `rosettabular[pbix]` / `pbix-mcp`; embeds data tables, calculated columns, measures, relationships, and ETL M partitions; auxiliary ETL pipelines are stored as model `Expression` entries with a warning) |
| **`.xlsx`** (Excel) | Supported (multi-sheet data + embedded Power Query M + PowerPivot model + table and `Summary` live formulas) | Supported (real Excel Tables / ListObjects + live `Summary` formula sheet + calculated-column formulas + embedded `DataMashup` M) |

## 3. Generated Python Project Layout

```text
<output_dir>/
├── pyproject.toml         # uv project definition (polars, duckdb)
├── .python-version        # 3.12
├── data/
│   └── <table>.parquet    # Table data
├── etl/
│   ├── __init__.py
│   └── pipeline.py        # Polars LazyFrame pipelines
├── semantic/
│   └── model.malloy       # Malloy / DuckDB semantic model
└── main.py                # Entry point executing ETL and DuckDB checks
```

## 4. Safe Subsets

Instead of silently emitting inaccurate translations, unsupported syntax produces structured `Diagnostic` errors with source location (line/column or cell address) and rationale.

### 4.1. ETL Track (M <=> Polars)

1. Supported steps: source reads (Parquet / CSV / Excel), vertical concat (`Table.Combine` / `pl.concat`), select (`Table.SelectColumns` / `select`), rename (`Table.RenameColumns` / `rename`), drop (`Table.RemoveColumns` / `drop`), distinct (`Table.Distinct` / `unique`), fill null (`Table.ReplaceValue` / `fill_null`), filter (`Table.SelectRows` / `filter`), cast (`Table.TransformColumnTypes` / `cast`), add column (`Table.AddColumn` / `with_columns`), join (`Table.NestedJoin` + `Table.ExpandTableColumn` / `join`), group/aggregate (`Table.Group` / `group_by().agg()`), and sort (`Table.Sort` / `sort`).
1. Supported scalar functions: string (`Text.Upper` / `to_uppercase`, `Text.Lower` / `to_lowercase`, `Text.Trim` / `strip_chars`, `Text.Combine` / `concat_str`) and date (`Date.Year` / `dt.year`, `Date.Month` / `dt.month`, `Date.Day` / `dt.day`).
1. Supported Polars roots: declarative chains starting from `pl.scan_parquet(...)`, `pl.scan_csv(...)`, `pl.read_excel(...).lazy()`, `pl.concat([...])`, or `pl.LazyFrame({...})`.
1. Real-world Power Query M patterns: literal and embedded `Table.FromRows` (`Json.Document(Binary.Decompress(Binary.FromText(...)))`), `#table(...)` (column list or `type table [...]` schema), `Table.ReplaceValue(..., Replacer.ReplaceText, ...)` <=> `str.replace_all(literal=True)`, `Excel.Workbook` navigation `Source{[Item="...",Kind="Sheet"]}[Data]`, referenced `Table.PromoteHeaders`, and M string escapes `#(lf)` / `#(cr)` / `#(tab)`.
1. Cloud/external sources (such as `AzureStorage.BlobContents`, `Web.Contents`, `SharePoint.Files`, and `Sql.Database`) cannot be mapped to local files and emit `M_UNSUPPORTED_CLOUD_SOURCE`.
1. Non-identifier pipeline names (spaces, leading digits, keywords, etc.) are deterministically sanitized when emitting Polars code, with a `_rosettabular_pipeline_names` registry assignment preserving exact names on roundtrip. Output is byte-identical when all names are valid identifiers.

### 4.2. Semantic Track (TMDL / DAX <=> Malloy)

1. Model elements: tables, typed columns, many-to-one relationships (`many_to_one`), calculated dimensions, and measures.
1. Supported DAX / Malloy constructs:
   - Simple aggregations: `SUM`, `AVERAGE`, `COUNT`, `COUNTROWS`, `DISTINCTCOUNT`, `MIN`, `MAX` (non-null counts emit Malloy `is not null` and also parse `!= null`).
   - Arithmetic, branching, and null checks: `+`, `-`, `*`, `/`, `DIVIDE`, `IF`, `SWITCH` (chained `pick ... when ... else ...`), `ISBLANK` / `NOT(ISBLANK(...))` (`is null` / `is not null`).
   - String and date functions: `UPPER`, `LOWER`, `TRIM`, `CONCATENATE`, `YEAR`, `MONTH`, `DAY`.
   - Additive filters: `CALCULATE(expr, KEEPFILTERS(cond))` <=> Malloy `where: cond` (AND-combined).
1. Explicitly rejected with `UnsupportedSemanticsError`:
   - `CALCULATE` filter overrides not wrapped in `KEEPFILTERS`.
   - `ALL`, `ALLEXCEPT`, `ALLSELECTED`, `ALLNOBLANKROW`, `REMOVEFILTERS`.
   - Iterators and context-transition functions (`SUMX`, `AVERAGEX`, `FILTER`, `EARLIER`, etc.).
   - Bidirectional cross-filtering (`bothDirections`), `join_many`, and `join_cross`.

### 4.3. Excel Formula Track (Structured References <=> IR)

Added in `v0.5.0`. Roundtrips live Excel formulas through the canonical IR so generated workbooks recalculate when users edit data in Excel. Out-of-subset formulas emit cell-addressed `Diagnostic` messages (warnings collected in `ProjectIR.diagnostics` on read; static-value fallback notes on write).

1. **Structured references**: `Table[Column]` (column range) and `Table[@Column]` / `[@Column]` / `Table[[#This Row],[Column]]` (row reference). `#All` specifiers, A1-style references, and named ranges are rejected.
1. **Aggregate context** (`Summary` sheet value cells -> `SemanticIR` measures):
   - `SUM`, `AVERAGE`, `MIN`, `MAX`, `COUNT`, and `COUNTA(Table[Column])` -> `AggExpr` (`COUNT` and `COUNTA` share IR `count`; writing chooses `COUNT` for numeric/date columns and `COUNTA` for string/bool).
   - `SUMIFS(sum_col, crit_col, crit, ...)` and `AVERAGEIFS(avg_col, crit_col, crit, ...)` -> `FilteredExpr(AggExpr(sum | avg, ...), filters)` with literal or operator-prefixed string criteria (e.g. `">=100"`).
   - `COUNTIFS(crit_col, crit, ...)` -> `FilteredExpr(AggExpr(count, None), filters)`.
   - `IF`, `AND`, `OR`, `NOT`, `ISBLANK`, `+ - * /`, `= <> < <= > >=`, parentheses, and scalar literals.
1. **Row context** (calculated table columns -> `EtlIR` `AddColumnStep`): `IF`, `AND`, `OR`, `NOT`, `ISBLANK`, `UPPER`, `LOWER`, `TRIM`, `CONCATENATE`, `YEAR`, `MONTH`, `DAY`, arithmetic, comparisons, parentheses, literals, and same-row references. Emitted as fully qualified `Table[[#This Row],[Column]]` for Excel and LibreOffice compatibility.
1. **Write behavior**: Data sheets are real Excel Tables (`ListObject`, `TableStyleMedium9`). Supported `Summary` measures emit live formulas (e.g. `=SUM(sales[amount])`); unsupported expressions (`DivideExpr`, `DISTINCTCOUNT`, measure references, etc.) fall back to DuckDB/Malloy-evaluated static values with an `EXCEL_MEASURE_STATIC_FALLBACK` diagnostic.
1. **Read behavior**: Table columns where every data cell shares the same formula are imported as `AddColumnStep` and excluded from the data DataFrame. Live `Summary` formulas become measures; static-only fallback cells are skipped. Unparseable or mixed formulas emit warning diagnostics without aborting the load.

## 5. Installation & Setup

Requires Python 3.12 or later. Install from PyPI:

```sh
pip install rosettabular
# Add to a uv project
uv add rosettabular
# Install as a global CLI tool
uv tool install rosettabular
```

To enable `.pbix` writing (`--to pbix`), install the optional `pbix` extra powered by `pbix-mcp` (pure-Python PBIX/VertiPaq writer):

```sh
pip install 'rosettabular[pbix]'
# Add to a uv project
uv add 'rosettabular[pbix]'
```

Running `--to pbix` without this extra raises `PBIX_WRITE_DEPS_MISSING`. `.pbix` output embeds data tables (all 7 canonical types; `date` maps to `DateTime`), calculated columns (`DimensionIR`, including single-hop and multi-hop `RELATED(...)` lookups along unique many-to-one paths), DAX measures, many-to-one relationships, and ETL M partitions matching semantic tables. Unsupported or failing calculated columns emit `PBIX_DIMENSIONS_NOT_EMBEDDED` warnings without dropping valid siblings; auxiliary ETL pipelines without a matching table are stored in the model `Expression` table with `PBIX_AUXILIARY_M_EMBEDDED_AS_EXPRESSION` and are read back and audited on import (scalar `IsParameterQuery` parameters are skipped). Generated `.pbix` files are verified programmatically via `pbixray` and `pbix-mcp`'s `ModelReader`; opening them in Power BI Desktop on Windows remains a manual check (issue #8).

For Malloy compilation checks (`validate --format malloy` and tests), install `@malloydata/cli`:

```sh
npm install -g @malloydata/cli
```

For local development from source:

```sh
uv sync
```

## 6. CLI Usage

When installed via `pip` or `uv tool`, invoke `rosettabular ...` directly instead of `uv run rosettabular ...`.

```sh
# Project-level bidirectional conversion (--from is auto-detected from extension/layout)
uv run rosettabular project --input path/to/model.pbix --to python --output out/py_project
uv run rosettabular project --from pbip --input path/to/MyProject.pbip --to python --output out/py_project
uv run rosettabular project --from python --input out/py_project --to pbip --output out/MyProject_pbip
uv run rosettabular project --from python --input out/py_project --to pbit --output out/MyProject.pbit
uv run rosettabular project --from python --input out/py_project --to pbix --output out/MyProject.pbix
uv run rosettabular project --from excel --input path/to/workbook.xlsx --to python --output out/py_project
uv run rosettabular project --from python --input out/py_project --to excel --output out/workbook.xlsx

# Convert a single Excel worksheet to Parquet (inferred or explicit schema)
uv run rosettabular excel-to-parquet tests/fixtures/sales.xlsx out/sales.parquet --sheet Sales
uv run rosettabular excel-to-parquet tests/fixtures/sales.xlsx out/sales.parquet --schema "order_id:int64,amount:float64"

# Single-file transpilation (M <=> Polars / TMDL <=> Malloy)
uv run rosettabular transpile --from m --to polars --input tests/fixtures/etl_pipeline.m --output out/pipeline.py
uv run rosettabular transpile --from tmdl --to malloy --input tests/fixtures/semantic_model.tmdl --output out/model.malloy

# Migration coverage and safe-subset audit diagnostics (text or JSON)
uv run rosettabular audit --input path/to/model.pbix
uv run rosettabular audit --input path/to/model.pbix --json --output out/audit.json

# Canonical IR JSON dump, output validation, and version check
uv run rosettabular inspect-ir --from tmdl --input tests/fixtures/semantic_model.tmdl
uv run rosettabular validate --format polars --input out/pipeline.py
uv run rosettabular validate --format malloy --input out/model.malloy
uv run rosettabular --version
```

## 7. Development & Verification

```sh
uv run ruff check
uv run ruff format --check
uv run mypy --strict src tests
uv run pyright
uv run pytest -v
```
