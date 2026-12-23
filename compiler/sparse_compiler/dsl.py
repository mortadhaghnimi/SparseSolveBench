"""Textual DSL parser for CSR SpMV compilation."""

from __future__ import annotations

from pathlib import Path

from sparse_compiler.api import SpmvSpec, compile_spmv
from sparse_compiler.errors import CompilerError

REQUIRED_KEYS = ("operation", "scalar", "index", "format", "schedule")
OPTIONAL_KEYS = (
    "lanes_per_row",
    "reduction",
    "block_size",
    "index_base",
    "assume_sorted_columns",
    "assume_unique_columns",
    "kernel_name",
    "nrows",
    "ncols",
)
KNOWN_KEYS = REQUIRED_KEYS + OPTIONAL_KEYS


def parse_bool(value: str, key: str) -> bool:
    lowered = value.lower()
    if lowered in {"1", "true", "yes"}:
        return True
    if lowered in {"0", "false", "no"}:
        return False
    raise CompilerError(f"{key} must be true or false")


def parse_int(value: str, key: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise CompilerError(f"{key} must be an integer") from exc


def parse_dsl(text: str) -> SpmvSpec:
    values: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" in line:
            key, value = line.split("=", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise CompilerError(f"line {lineno}: expected 'key value' or 'key=value'")
            key, value = parts
        key = key.strip()
        value = value.strip()
        if key not in KNOWN_KEYS:
            raise CompilerError(f"line {lineno}: unknown key '{key}'")
        if key in values:
            raise CompilerError(f"line {lineno}: duplicate key '{key}'")
        values[key] = value

    missing = [key for key in REQUIRED_KEYS if key not in values]
    if missing:
        raise CompilerError("missing required keys: " + ", ".join(missing))

    kwargs: dict[str, object] = {
        "operation": values["operation"],
        "scalar": values["scalar"],
        "index": values["index"],
        "fmt": values["format"],
        "schedule": values["schedule"],
    }
    if "lanes_per_row" in values:
        kwargs["lanes_per_row"] = parse_int(values["lanes_per_row"], "lanes_per_row")
    if "reduction" in values:
        kwargs["reduction"] = values["reduction"]
    if "block_size" in values:
        kwargs["block_size"] = parse_int(values["block_size"], "block_size")
    if "index_base" in values:
        kwargs["index_base"] = parse_int(values["index_base"], "index_base")
    if "assume_sorted_columns" in values:
        kwargs["assume_sorted_columns"] = parse_bool(
            values["assume_sorted_columns"], "assume_sorted_columns"
        )
    if "assume_unique_columns" in values:
        kwargs["assume_unique_columns"] = parse_bool(
            values["assume_unique_columns"], "assume_unique_columns"
        )
    if "kernel_name" in values:
        kwargs["kernel_name"] = values["kernel_name"]
    if "nrows" in values:
        kwargs["nrows"] = parse_int(values["nrows"], "nrows")
    if "ncols" in values:
        kwargs["ncols"] = parse_int(values["ncols"], "ncols")
    return SpmvSpec(**kwargs)  # type: ignore[arg-type]


def compile_dsl_file(path: str | Path):
    text = Path(path).read_text(encoding="utf-8")
    return compile_spmv(parse_dsl(text))
