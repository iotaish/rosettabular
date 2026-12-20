section Section1;

shared products = let
    Source = Parquet.Document(File.Contents("tests/fixtures/products.parquet")),
    Selected = Table.SelectColumns(Source, {"product_id", "category", "unit_cost"})
in
    Selected;

shared sales_summary = let
    Source = Parquet.Document(File.Contents("tests/fixtures/sales.parquet")),
    Typed = Table.TransformColumnTypes(Source, {{"quantity", Int64.Type}, {"amount", type number}}),
    Filtered = Table.SelectRows(Typed, each ([quantity] > 0) and ([region] <> null)),
    Added = Table.AddColumn(Filtered, "tier", each if [amount] >= 100 then "High" else "Low"),
    Joined = Table.NestedJoin(Added, {"product_id"}, products, {"product_id"}, "prod", JoinKind.Inner),
    Expanded = Table.ExpandTableColumn(Joined, "prod", {"category"}, {"category"}),
    Grouped = Table.Group(Expanded, {"category", "tier"}, {
        {"total_amount", each List.Sum([amount])},
        {"avg_amount", each List.Average([amount])},
        {"row_count", each Table.RowCount(_)},
        {"non_null_orders", each List.NonNullCount([order_id])},
        {"distinct_products", each List.Count(List.Distinct([product_id]))}
    }),
    Sorted = Table.Sort(Grouped, {{"category", Order.Ascending}, {"tier", Order.Ascending}})
in
    Sorted;
