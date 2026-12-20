"""Top-level ProjectIR bundling ETL and Semantic canonical representations."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from rosettabular.ir.diagnostics import Diagnostic
from rosettabular.ir.etl_ir import EtlIR
from rosettabular.ir.semantic_ir import SemanticIR


class ProjectIR(BaseModel):
    """Complete canonical intermediate representation of a rosettabular project."""

    model_config = ConfigDict(frozen=True)

    name: str = "project"
    etl: EtlIR = Field(default_factory=EtlIR)
    semantic: SemanticIR = Field(default_factory=SemanticIR)
    diagnostics: tuple[Diagnostic, ...] = ()
