# rosettabular

[![PyPI version](https://img.shields.io/pypi/v/rosettabular.svg)](https://pypi.org/project/rosettabular/)
[![Python versions](https://img.shields.io/pypi/pyversions/rosettabular.svg)](https://pypi.org/project/rosettabular/)
[![CI](https://github.com/iotaish/rosettabular/actions/workflows/ci.yml/badge.svg)](https://github.com/iotaish/rosettabular/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/iotaish/rosettabular/blob/main/LICENSE)

[English](README.md) | **日本語** | [Changelog](CHANGELOG.md)

`rosettabular` は、Excel / Power BI（`PBIP`・`.pbit`・`.pbix`・`.xlsx`）と、実行可能な `uv` Python プロジェクト（Parquet・Polars・Malloy / DuckDB）を**共通中間表現（IR）**経由で丸ごと双方向トランスパイルする CLI ツールおよびライブラリである。

## 目次 <!-- omit in toc -->

- [1. アーキテクチャ](#1-アーキテクチャ)
- [2. プロジェクト単位の対応形式](#2-プロジェクト単位の対応形式)
- [3. 生成 Python プロジェクト構成](#3-生成-python-プロジェクト構成)
- [4. 安全サブセット](#4-安全サブセット)
   - [4.1. ETL トラック（M ⇔ Polars）](#41-etl-トラックm--polars)
   - [4.2. セマンティックトラック（TMDL / DAX ⇔ Malloy）](#42-セマンティックトラックtmdl--dax--malloy)
   - [4.3. Excel 数式トラック（構造化参照 ⇔ IR）](#43-excel-数式トラック構造化参照--ir)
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
| **`.pbix`**（単一バイナリ） | 対応（`pbixray` で実データ・M・DAX・リレーションを抽出） | 対応（optional extra `rosettabular[pbix]` の `pbix-mcp` 経由。データ・計算列・メジャー・リレーション・ETL M パーティションを出力。補助 ETL クエリはモデル `Expression` として格納し警告診断を出力） |
| **`.xlsx`**（Excel） | 対応（複数シート + 埋め込み Power Query M + PowerPivot モデル + テーブル内数式・`Summary` 数式の IR 取込） | 対応（データシートを実 Excel テーブル（ListObject）として定義 + ライブ数式 `Summary` シート + 計算列数式セル + `DataMashup` M 埋め込み） |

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
1. Polars 側の入力は `pl.scan_parquet(...)`、`pl.scan_csv(...)`、`pl.read_excel(...).lazy()`、`pl.concat([...])`、`pl.LazyFrame({...})` から始まる宣言的メソッドチェーンを対象とする。
1. 実務ファイルで頻出する構文にも対応する: `Table.FromRows`（リテラル形式および Power BI Desktop の埋め込み形式 `Json.Document(Binary.Decompress(Binary.FromText(...)))` をデコード）、`#table(...)`（列名リスト形式・`type table [...]` スキーマ形式）、`Table.ReplaceValue(..., Replacer.ReplaceText, ...)`（文字列置換 ⇔ `str.replace_all(literal=True)`）、`Excel.Workbook` 直後の `Source{[Item="...",Kind="Sheet"]}[Data]` ナビゲーション、`Table.PromoteHeaders` の参照形式、M 文字列エスケープ `#(lf)` / `#(cr)` / `#(tab)`。
1. クラウド・外部ソース（`AzureStorage.BlobContents`, `Web.Contents`, `SharePoint.Files`, `Sql.Database` 等）はローカルファイルへ変換できないため `M_UNSUPPORTED_CLOUD_SOURCE` 診断を返す（手動ダウンロード後に `File.Contents` で参照する運用を案内）。
1. Polars 出力時、パイプライン名が Python 識別子として無効な場合（スペース・先頭数字・キーワード等）は決定論的にサニタイズし、`_rosettabular_pipeline_names` レジストリ代入を先頭に出力して元の名前をパース時に復元する。有効な識別子のみの場合は従来とバイト単位で同一の出力となる。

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

### 4.3. Excel 数式トラック（構造化参照 ⇔ IR）

v0.5.0 で追加。Excel のライブ数式を IR 経由で往復させ、Excel 上でデータを編集しても再計算されるワークブックを生成する。サブセット外の数式は黙って誤訳せず、セルアドレス（例: `Summary!C2`）を持つ `Diagnostic`（読込時は warning として `ProjectIR.diagnostics` に収集しスキップ、書込時は静的値フォールバックの注記）を返す。

1. **構造化参照**: `Table[Column]`（列全体）、`Table[@Column]` / `[@Column]` / `Table[[#This Row],[Column]]`（この行）。`#All` 等の項目指定子・A1 形式参照・名前付き範囲は対象外。テーブル名・コラム名はエスケープ不要な安全な文字集合に限定する。
1. **集計コンテキスト**（`Summary` シートの値セルなど）→ `SemanticIR` のメジャー:
   - `SUM` / `AVERAGE` / `MIN` / `MAX` / `COUNT` / `COUNTA(Table[Column])` → `AggExpr`（`COUNT` と `COUNTA` は IR の非 NULL カウント `count` に統合して読込み、書込時は列型が数値・日付なら `COUNT`、文字列・真偽値なら `COUNTA` を出力する）
   - `SUMIFS(合計列, 条件列, 条件, ...)` / `AVERAGEIFS(平均列, 条件列, 条件, ...)` → `FilteredExpr(AggExpr(sum | avg, ...), filters)`（DAX の `CALCULATE`/`KEEPFILTERS` と同じフィルタ表現）。条件はリテラルまたは `">=100"` 形式の演算子付き文字列のみ
   - `COUNTIFS(条件列, 条件, ...)` → `FilteredExpr(AggExpr(count, None), filters)`
   - `IF(条件, 真, 偽)`（偽省略時は `FALSE`）、`AND`、`OR`、`NOT`、`ISBLANK`、四則演算 `+ - * /`、比較 `= <> < <= > >=`、括弧、数値・文字列・真偽値リテラル → 既存の `SemanticExpr` ノード
   - 集計関数でラップされていない裸の列参照（暗黙的交差）は対象外
1. **この行コンテキスト**（テーブル内の計算列）→ `EtlIR` の `AddColumnStep` 式: `IF`・`AND`・`OR`・`NOT`・`ISBLANK`・`UPPER`・`LOWER`・`TRIM`・`CONCATENATE`・`YEAR`・`MONTH`・`DAY`・四則演算・比較・括弧・リテラル・この行参照。書込時は Excel と LibreOffice の双方が解釈できる完全修飾形式 `Table[[#This Row],[Column]]` で出力する。
1. **書込側の挙動**: データシートを実 Excel テーブル（ListObject、`TableStyleMedium9`）として定義し、構造化参照が解決できるようにする。`Summary` シートのメジャーはサブセット内ならライブ数式（例: `=SUM(sales[amount])`）で出力し、対象外（`DIVIDE` 由来の `DivideExpr`、`DISTINCTCOUNT`、メジャー参照等）は Malloy/DuckDB で計算した静的値にフォールバックし `EXCEL_MEASURE_STATIC_FALLBACK` の注記を残す（`write_excel_project(..., diagnostics=list)` で収集可能。未指定時は Python の warning）。ETL の `AddColumnStep` は計算列の数式セルとして出力する。
1. **読込側の挙動**: 実 Excel テーブル内の全データセルが同一数式である列を計算列として `AddColumnStep` に取込み、データ DataFrame からは除外する。`Summary` シートの数式セルをメジャーとして取込む。解析不能な数式・混在列・テーブル外の数式セルは warning 診断を収集してスキップし、読込自体は失敗させない。静的値のみの `Summary` セル（フォールバック値）は IR に再取込みしない。数式を持たないファイルの読込挙動は従来と同一。

## 5. セットアップ

Python 3.12 以上が必要である。PyPI からインストールできる。

```sh
pip install rosettabular
# uv プロジェクトへ追加する場合
uv add rosettabular
# CLI としてグローバル導入する場合
uv tool install rosettabular
```

`.pbix` への書き出し（`--to pbix`）には optional extra の `pbix-mcp`（Pure Python 製 PBIX/VertiPaq ライター）が必要である。

```sh
pip install 'rosettabular[pbix]'
# uv プロジェクトへ追加する場合
uv add 'rosettabular[pbix]'
```

未導入の環境で `--to pbix` を実行した場合は `PBIX_WRITE_DEPS_MISSING` 診断を返す。`.pbix` 出力はデータ表（7 型・`date` は `DateTime` に写像）・計算列（`DimensionIR`、一意な多対一パス上の単段・多段 `RELATED(...)` を含む）・DAX メジャー・多対一リレーション・テーブルに一致する ETL M パーティションを同梱する。非対応／評価失敗の計算列は `PBIX_DIMENSIONS_NOT_EMBEDDED` 警告を出してスキップし、テーブルに対応しない補助 ETL クエリはモデル `Expression` テーブルに格納して `PBIX_AUXILIARY_M_EMBEDDED_AS_EXPRESSION` 警告を出す（読込・監査時にも `Expression` の M クエリを復元・検証し、`IsParameterQuery` のスカラーパラメータは除外する）。生成ファイルの検証は `pbixray` と `pbix-mcp` の `ModelReader` で行うが、Power BI Desktop で実際に開く最終確認は Windows 実機が必要である（issue #8）。

Malloy コンパイル検証（`validate --format malloy` およびテスト実行）を行う場合は、`@malloydata/cli` も導入する。

```sh
npm install -g @malloydata/cli
```

ソースから開発・検証する場合は `uv` で依存関係を同期する。

```sh
uv sync
```

## 6. CLI 使用例

プロジェクト丸ごとの双方向変換および単体変換の主なコマンドは次の通り。`pip` や `uv tool` で導入した場合は、先頭の `uv run` を省いて `rosettabular ...` と直接実行できる。

```sh
# プロジェクト単位の双方向変換（--from は拡張子やディレクトリ構成から自動判別可）
uv run rosettabular project --input path/to/model.pbix --to python --output out/py_project
uv run rosettabular project --from pbip --input path/to/MyProject.pbip --to python --output out/py_project
uv run rosettabular project --from python --input out/py_project --to pbip --output out/MyProject_pbip
uv run rosettabular project --from python --input out/py_project --to pbit --output out/MyProject.pbit
uv run rosettabular project --from python --input out/py_project --to pbix --output out/MyProject.pbix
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
