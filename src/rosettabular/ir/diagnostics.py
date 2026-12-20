"""Diagnostics and exception types for rosettabular."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["error", "warning", "info"]


class SourceSpan(BaseModel):
    """1-indexed source code location for diagnostics."""

    model_config = ConfigDict(frozen=True)

    source: str = ""
    line: int = Field(ge=1)
    column: int = Field(ge=1)
    end_line: int | None = None
    end_column: int | None = None


class Diagnostic(BaseModel):
    """Structured diagnostic message emitted by parsers, validators, and emitters."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    severity: Severity = "error"
    span: SourceSpan | None = None
    hint: str | None = None


def make_diagnostic(
    code: str,
    message: str,
    *,
    severity: Severity = "error",
    source: str = "",
    line: int | None = None,
    column: int | None = None,
    end_line: int | None = None,
    end_column: int | None = None,
    hint: str | None = None,
) -> Diagnostic:
    """Create a Diagnostic with an optional SourceSpan."""
    span: SourceSpan | None = None
    if line is not None and column is not None:
        span = SourceSpan(
            source=source,
            line=max(1, line),
            column=max(1, column),
            end_line=end_line,
            end_column=end_column,
        )
    return Diagnostic(
        code=code,
        message=message,
        severity=severity,
        span=span,
        hint=hint,
    )


class RosettabularError(Exception):
    """Base exception carrying a structured Diagnostic."""

    diagnostic: Diagnostic

    def __init__(self, diagnostic: Diagnostic) -> None:
        self.diagnostic = diagnostic
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        diag = self.diagnostic
        if diag.span is not None:
            src = f"{diag.span.source}:" if diag.span.source else ""
            loc = f"{src}{diag.span.line}:{diag.span.column}"
            base = f"[{diag.code}] {loc}: {diag.message}"
        else:
            base = f"[{diag.code}] {diag.message}"
        if diag.hint:
            return f"{base} (hint: {diag.hint})"
        return base


class ParseError(RosettabularError):
    """Raised when input syntax cannot be parsed."""


class UnsupportedSemanticsError(RosettabularError):
    """Raised when input uses syntax outside the semantics-preserving safe subset."""


class EmitError(RosettabularError):
    """Raised when emitting or compiling target output fails."""
