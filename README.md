# rosettabular

`rosettabular` は、Excel / Power BI（PBIP・TMDL 形式の M 言語および DAX）と、Python モダンデータスタック（Parquet・Polars・Malloy / DuckDB）を**共通中間表現（IR）**経由で双方向トランスパイルする CLI ツールおよびライブラリである。

## 目次 <!-- omit in toc -->

- [1. アーキテクチャ](#1-アーキテクチャ)
- [2. 安全サブセット](#2-安全サブセット)
   - [2.1. ETL トラック（M ⇔ Polars）](#21-etl-トラックm--polars)
   - [2.2. セマンティックトラック（TMDL / DAX ⇔ Malloy）](#22-セマンティックトラックtmdl--dax--malloy)
- [3. セットアップ](#3-セットアップ)
- [4. CLI 使用例](#4-cli-使用例)
- [5. 開発・検証コマンド](#5-開発検証コマンド)

## 1. アーキテクチャ

言語間の直接変換は行わず、必ず `Parser → Canonical IR → Emitter` の 3 層を経由する。IR は ETL 層（`EtlIR`）とセマンティック層（`SemanticIR`）を `ProjectIR` で束ねる。

```text
[Excel / PBIP (TMDL: M + DAX)]
        │  ▲
   Parser  Emitter
        ▼  │
   [ProjectIR]
   ├── EtlIR      (M ⇔ Polars LazyFrame)
   └── SemanticIR (TMDL/DAX ⇔ Malloy)
        │  ▲
  Emitter  Parser
        ▼  │
[Parquet / Polars (.py) / Malloy (.malloy)]
```

## 2. 安全サブセット

サブセット外の構文に遭遇した場合は黙って不正確なコードを出力せず、行・列番号と理由を含む `Diagnostic` エラーを返す。

### 2.1. ETL トラック（M ⇔ Polars）

1. 対応操作はソース読込（Parquet / CSV / Excel）、列選択（`Table.SelectColumns` / `select`）、行フィルタ（`Table.SelectRows` / `filter`）、型変換（`Table.TransformColumnTypes` / `cast`）、計算列追加（`Table.AddColumn` / `with_columns`）、結合（`Table.NestedJoin` + `Table.ExpandTableColumn` / `join`）、グループ集計（`Table.Group` / `group_by().agg()`）、ソート（`Table.Sort` / `sort`）である。
1. Polars 側の入力は `pl.scan_parquet(...)`、`pl.scan_csv(...)`、`pl.read_excel(...).lazy()` から始まる宣言的メソッドチェーンを対象とする。

### 2.2. セマンティックトラック（TMDL / DAX ⇔ Malloy）

1. モデル構造はテーブル定義、カラム型、1 対多リレーションシップ（`many_to_one`）、ディメンション（計算列）、メジャーをサポートする。
1. 対応する DAX / Malloy 構文は次の通り。
   - 単純集計: `SUM`, `AVERAGE`, `COUNT`, `COUNTROWS`, `DISTINCTCOUNT`, `MIN`, `MAX`
   - 四則演算・条件分岐: `+`, `-`, `*`, `/`, `DIVIDE`, `IF`（Malloy 側は `pick ... when ... else ...`）
   - フィルタ合成: `CALCULATE(expr, KEEPFILTERS(cond))` ⇔ Malloy `where: cond`（AND 合成）
1. 次の構文は意味論の安全な保存が不可能なため、`UnsupportedSemanticsError` を送出する。
   - `KEEPFILTERS` でラップされていないフィルタ上書きを伴う `CALCULATE`
   - `ALL`, `ALLEXCEPT`, `ALLSELECTED`, `ALLNOBLANKROW`, `REMOVEFILTERS`
   - イテレータ関数・コンテキスト遷移関数（`SUMX`, `AVERAGEX`, `FILTER`, `EARLIER` 等）
   - 双方向クロスフィルタ（`bothDirections`）および `join_many` / `join_cross`

## 3. セットアップ

Python 3.12 以上と `uv`、および Malloy コンパイル検証用の `@malloydata/cli` を用意する。

```sh
uv sync
npm install -g @malloydata/cli
```

## 4. CLI 使用例

主なコマンドは次の通り。

```sh
# Excel シートを Parquet へ変換（型推論または明示スキーマ）
uv run rosettabular excel-to-parquet tests/fixtures/sales.xlsx out/sales.parquet --sheet Sales
uv run rosettabular excel-to-parquet tests/fixtures/sales.xlsx out/sales.parquet --schema "order_id:int64,amount:float64"

# ETL トランスパイル（M ⇔ Polars）
uv run rosettabular transpile --from m --to polars --input tests/fixtures/etl_pipeline.m --output out/pipeline.py
uv run rosettabular transpile --from polars --to m --input out/pipeline.py --output out/roundtrip.m

# セマンティックトランスパイル（TMDL ⇔ Malloy）
uv run rosettabular transpile --from tmdl --to malloy --input tests/fixtures/semantic_model.tmdl --output out/model.malloy
uv run rosettabular transpile --from malloy --to tmdl --input out/model.malloy --output out/roundtrip.tmdl

# Canonical IR の JSON ダンプ
uv run rosettabular inspect-ir --from tmdl --input tests/fixtures/semantic_model.tmdl

# 生成物の構文・コンパイル検証
uv run rosettabular validate --format polars --input out/pipeline.py
uv run rosettabular validate --format malloy --input out/model.malloy
```

## 5. 開発・検証コマンド

```sh
uv run ruff check
uv run ruff format --check
uv run mypy --strict src tests
uv run pyright
uv run pytest -v
```
