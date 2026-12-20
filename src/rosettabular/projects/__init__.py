"""Project-level bidirectional converters between Excel/Power BI and uv Python projects."""

from rosettabular.projects.bundle import (
    ProjectBundle,
    ensure_bundle_layers,
    infer_table_ir_from_df,
    ir_dtype_to_polars,
    normalize_bundle_for_data_dir,
    polars_dtype_to_ir,
)
from rosettabular.projects.datamashup import (
    decode_datamashup_bytes,
    embed_m_into_xlsx,
    encode_datamashup_bytes,
    extract_m_from_xlsx,
)
from rosettabular.projects.excel_project import read_excel_project, write_excel_project
from rosettabular.projects.pbip_project import read_pbip_project, write_pbip_project
from rosettabular.projects.pbit_project import read_pbit, write_pbit
from rosettabular.projects.pbix_project import extract_from_pbixray_model, read_pbix
from rosettabular.projects.python_project import read_python_project, write_python_project

__all__ = [
    "ProjectBundle",
    "decode_datamashup_bytes",
    "embed_m_into_xlsx",
    "encode_datamashup_bytes",
    "ensure_bundle_layers",
    "extract_from_pbixray_model",
    "extract_m_from_xlsx",
    "infer_table_ir_from_df",
    "ir_dtype_to_polars",
    "normalize_bundle_for_data_dir",
    "polars_dtype_to_ir",
    "read_excel_project",
    "read_pbip_project",
    "read_pbit",
    "read_pbix",
    "read_python_project",
    "write_excel_project",
    "write_pbip_project",
    "write_pbit",
    "write_python_project",
]
