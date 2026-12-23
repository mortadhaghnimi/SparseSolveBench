#!/usr/bin/env python3
"""Summarize ptxas verbose logs from a compiler-option study."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REG = re.compile(r"Used (\d+) registers")
SPILL_STORE = re.compile(r"(\d+) bytes spill stores")
SPILL_LOAD = re.compile(r"(\d+) bytes spill loads")
SMEM = re.compile(r"(\d+) bytes smem")


def parse_log(text: str) -> dict[str, int | None]:
    def first(pattern: re.Pattern[str]) -> int | None:
        match = pattern.search(text)
        return int(match.group(1)) if match else None

    return {
        "registers": first(REG),
        "spill_stores_bytes": first(SPILL_STORE),
        "spill_loads_bytes": first(SPILL_LOAD),
        "shared_memory_bytes": first(SMEM),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.input_dir.glob("*.ptxas.txt")):
        rows.append({"log": path.name, **parse_log(path.read_text(encoding="utf-8", errors="replace"))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
