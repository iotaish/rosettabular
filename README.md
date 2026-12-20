# rosettabular

`rosettabular` は、Excel / Power BI（`PBIP`・`.pbit`・`.pbix` 読込・`.xlsx`）と、実行可能な `uv` Python プロジェクト（Parquet・Polars・Malloy / DuckDB）を**共通中間表現（IR）**経由で丸ごと双方向トランスパイルする CLI ツールおよびライブラリである。

## 目次 <!-- omit in toc -->

- [1. アーキテクチャ](#1-アーキテクチャ)
- [2. プロジェクト単位の対応形式](#2-プロジェクト単位の対応形式)
- [3. 生成 Python プロジェクト構成](#3-生成-python-プロジェクト構成)
- [4. 安全サブセット](#4-安全サブセット)
   - [4.1. ETL トラック（M ⇔ Polars）](#41-etl-トラックm--polars)
   - [4.2. セマンティックトラック（TMDL / DAX ⇔ Malloy）](#42-セマンティックトラックtmdl--dax--malloy)
- [5. セットアップ](#5-セットアップ)
- [6. CLI 使用例](#6-cli-使用例)
- [7. 開発・検証コマンド](#7-開発検証コマンド)

## 1. アーキテクチャ

言語間・形式間の直接変換は行わず、必ず `Parser → Canonical IR（ProjectIR / ProjectBundle） → Emitter` の 3 層を経由する。IR は ETL 層（`EtlIR`）とセマンティック層（`SemanticIR`）を `ProjectIR` で束ね、プロジェクト単位の変換時はテーブルデータとともに `ProjectBundle` として受け渡す。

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

## 2. プロジェクト単位の対応形式

| 形式 | 読み込み（→ Python プロジェクト） | 書き出し（Python プロジェクト →） |
| :--- | :--- | :--- |
| **PBIP フォルダ**（`*.pbip` + TMDL） | 対応（複数行 DAX・M パーティション・リレーション・同梱データ） | 対応（Power BI Desktop 互換のディレクトリ構成） |
| **`.pbit`**（テンプレート） | 対応（`DataModelSchema` JSON + `DataMashup`） | 対応（UTF-16 LE `DataModelSchema` + `DataMashup` ZIP） |
| **`.pbix`**（単一バイナリ） | 対応（`pbixray` で実データ・M・DAX・リレーションを抽出） | 非対応（`PBIX_WRITE_UNSUPPORTED` 診断を返却。`--to pbip` または `--to pbit` を利用） |
| **`.xlsx`**（Excel） | 対応（複数シート + 埋め込み Power Query M + PowerPivot モデル） | 対応（データシート + Malloy/DuckDB 計算 `Summary` シート + `DataMashup` M 埋め込み） |

## 3. 生成 Python プロジェクト構成

```text
<output_dir>/
├── pyproject.toml         # polars, duckdb 依存の uv プロジェクト定義
├── .python-version        # 3.12
├── data/
│   └── <table>.parquet    # テーブルデータ
├── etl/
│   ├── __init__.py
│   └── pipeline.py        # Polars LazyFrame パイプライン
├── semantic/
│   └── model.malloy       # Malloy / DuckDB セマンティックモデル
└── main.py                # ETL 収集と DuckDB 確認を実行するエントリポイント
```

## 4. 安全サブセット

サブセット外の構文に遭遇した場合は黙って不正確なコードを出力せず、行・列番号と理由を含む `Diagnostic` エラーを返す。

### 4.1. ETL トラック（M ⇔ Polars）

1. 対応操作はソース読込（Parquet / CSV / Excel）、縦結合（`Table.Combine` / `pl.concat`）、列選択（`Table.SelectColumns` / `select`）、列名変更（`Table.RenameColumns` / `rename`）、列削除（`Table.RemoveColumns` / `drop`）、重複除去（`Table.Distinct` / `unique`）、NULL 置換（`Table.ReplaceValue` / `fill_null`）、行フィルタ（`Table.SelectRows` / `filter`）、型変換（`Table.TransformColumnTypes` / `cast`）、計算列追加（`Table.AddColumn` / `with_columns`）、結合（`Table.NestedJoin` + `Table.ExpandTableColumn` / `join`）、グループ集計（`Table.Group` / `group_by().agg()`）、ソート（`Table.Sort` / `sort`）である。
1. 対応スカラー関数は文字列（`Text.Upper` / `to_uppercase`, `Text.Lower` / `to_lowercase`, `Text.Trim` / `strip_chars`, `Text.Combine` / `concat_str`）および日付（`Date.Year` / `dt.year`, `Date.Month` / `dt.month`, `Date.Day` / `dt.day`）である。
1. Polars 側の入力は `pl.scan_parquet(...)`、`pl.scan_csv(...)`、`pl.read_excel(...).lazy()`、`pl.concat([...])` から始まる宣言的メソッドチェーンを対象とする。

### 4.2. セマンティックトラック（TMDL / DAX ⇔ Malloy）

1. モデル構造はテーブル定義、カラム型、1 対多リレーションシップ（`many_to_one`）、ディメンション（計算列）、メジャーをサポートする。
1. 対応する DAX / Malloy 構文は次の通り。
   - 単純集計: `SUM`, `AVERAGE`, `COUNT`, `COUNTROWS`, `DISTINCTCOUNT`, `MIN`, `MAX`（非 NULL カウントは Malloy `is not null` 構文を出力し、`!= null` も互換パース）
   - 四則演算・条件分岐・NULL 判定: `+`, `-`, `*`, `/`, `DIVIDE`, `IF`, `SWITCH`（多段 `pick ... when ... else ...`）, `ISBLANK` / `NOT(ISBLANK(...))`（Malloy `is null` / `is not null`）
   - 文字列・日付関数: `UPPER`, `LOWER`, `TRIM`, `CONCATENATE`, `YEAR`, `MONTH`, `DAY`
   - フィルタ合成: `CALCULATE(expr, KEEPFILTERS(cond))` ⇔ Malloy `where: cond`（AND 合成）
1. 次の構文は意味論の安全な保存が不可能なため、`UnsupportedSemanticsError` を送出する。
   - `KEEPFILTERS` でラップされていないフィルタ上書きを伴う `CALCULATE`
   - `ALL`, `ALLEXCEPT`, `ALLSELECTED`, `ALLNOBLANKROW`, `REMOVEFILTERS`
   - イテレータ関数・コンテキスト遷移関数（`SUMX`, `AVERAGEX`, `FILTER`, `EARLIER` 等）
   - 双方向クロスフィルタ（`bothDirections`）および `join_many` / `join_cross`

## 5. セットアップ

Python 3.12 以上と `uv`、および Malloy コンパイル検証用の `@malloydata/cli` を用意する。

```sh
uv sync
npm install -g @malloydata/cli
```

## 6. CLI 使用例

プロジェクト丸ごとの双方向変換および単体変換の主なコマンドは次の通り。

```sh
# プロジェクト単位の双方向変換（--from は拡張子やディレクトリ構成から自動判別可）
uv run rosettabular project --input path/to/model.pbix --to python --output out/py_project
uv run rosettabular project --from pbip --input path/to/MyProject.pbip --to python --output out/py_project
uv run rosettabular project --from python --input out/py_project --to pbip --output out/MyProject_pbip
uv run rosettabular project --from python --input out/py_project --to pbit --output out/MyProject.pbit
uv run rosettabular project --from excel --input path/to/workbook.xlsx --to python --output out/py_project
uv run rosettabular project --from python --input out/py_project --to excel --output out/workbook.xlsx

# Excel 単体シートを Parquet へ変換（型推論または明示スキーマ）
uv run rosettabular excel-to-parquet tests/fixtures/sales.xlsx out/sales.parquet --sheet Sales
uv run rosettabular excel-to-parquet tests/fixtures/sales.xlsx out/sales.parquet --schema "order_id:int64,amount:float64"

# 単体ファイル変換（M ⇔ Polars / TMDL ⇔ Malloy）
uv run rosettabular transpile --from m --to polars --input tests/fixtures/etl_pipeline.m --output out/pipeline.py
uv run rosettabular transpile --from tmdl --to malloy --input tests/fixtures/semantic_model.tmdl --output out/model.malloy

# 移行カバレッジ・非対応構文診断（テキストまたは JSON）
uv run rosettabular audit --input path/to/model.pbix
uv run rosettabular audit --input path/to/model.pbix --json --output out/audit.json

# Canonical IR の JSON ダンプ・生成物検証・バージョン確認
uv run rosettabular inspect-ir --from tmdl --input tests/fixtures/semantic_model.tmdl
uv run rosettabular validate --format polars --input out/pipeline.py
uv run rosettabular validate --format malloy --input out/model.malloy
uv run rosettabular --version
```

## 7. 開発・検証コマンド

```sh
uv run ruff check
uv run ruff format --check
uv run mypy --strict src tests
uv run pyright
uv run pytest -v
```
