"""Compiler diagnostics."""


class CompilerError(ValueError):
    """Raised when a DSL program, IR object, or schedule is invalid."""
