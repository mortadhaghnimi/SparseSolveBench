"""CLI: python -m sparse_compiler ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python -m sparse_compiler` from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sparse_compiler import COMPILER_VERSION  # noqa: E402
from sparse_compiler.api import SpmvSpec, compile_spmv, library_ir_modules  # noqa: E402
from sparse_compiler.dsl import compile_dsl_file, parse_dsl  # noqa: E402
from sparse_compiler.emit import emit_from_ir, sha256_text  # noqa: E402
from sparse_compiler.errors import CompilerError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compile a CSR SpMV DSL program to CUDA")
    sub = parser.add_subparsers(dest="command", required=True)

    compile_p = sub.add_parser("compile", help="Compile one textual DSL file")
    compile_p.add_argument("input")
    compile_p.add_argument("--emit-cuda", help="Write generated CUDA source")
    compile_p.add_argument("--dump-ir", action="store_true")

    api_p = sub.add_parser("api", help="Compile from explicit flags")
    api_p.add_argument("--scalar", required=True)
    api_p.add_argument("--schedule", required=True)
    api_p.add_argument("--lanes-per-row", type=int)
    api_p.add_argument("--reduction")
    api_p.add_argument("--block-size", type=int)
    api_p.add_argument("--nrows", type=int)
    api_p.add_argument("--ncols", type=int)
    api_p.add_argument("--dump-ir", action="store_true")
    api_p.add_argument("--emit-cuda")

    lib_p = sub.add_parser("emit-library", help="Emit the checked-in DSL kernel header")
    lib_p.add_argument(
        "--output",
        default="cpp/cuda/src/dsl_generated_spmv.cuh",
    )
    lib_p.add_argument("--check", action="store_true")
    return parser


def emit_library(path: Path, check: bool) -> int:
    text = emit_from_ir(library_ir_modules(), COMPILER_VERSION)
    digest = sha256_text(text)
    if check:
        if not path.is_file():
            raise SystemExit(f"generated file is missing: {path}")
        existing = path.read_bytes()
        if existing != text.encode("utf-8"):
            raise SystemExit(f"generated file is stale: {path}")
        print(f"generated file matches compiler {COMPILER_VERSION} sha256={digest}")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path} compiler={COMPILER_VERSION} sha256={digest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "emit-library":
            return emit_library(Path(args.output), args.check)
        if args.command == "compile":
            result = compile_dsl_file(args.input)
        else:
            result = compile_spmv(
                SpmvSpec(
                    scalar=args.scalar,
                    schedule=args.schedule,
                    lanes_per_row=args.lanes_per_row,
                    reduction=args.reduction,
                    block_size=args.block_size,
                    nrows=args.nrows,
                    ncols=args.ncols,
                )
            )
        if args.dump_ir:
            sys.stdout.write(result.ir_dump)
        if getattr(args, "emit_cuda", None):
            Path(args.emit_cuda).write_text(result.cuda_source, encoding="utf-8", newline="\n")
        elif not args.dump_ir:
            sys.stdout.write(result.cuda_source)
        return 0
    except CompilerError as exc:
        print(f"compiler error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
