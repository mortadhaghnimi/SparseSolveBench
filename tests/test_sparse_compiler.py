from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "compiler"))

from sparse_compiler.api import SpmvSpec, compile_spmv
from sparse_compiler.dsl import compile_dsl_file, parse_dsl
from sparse_compiler.errors import CompilerError


def test_compile_warp_fp64_example_is_deterministic():
    first = compile_dsl_file(ROOT / "examples" / "dsl" / "warp_fp64.dsl")
    second = compile_dsl_file(ROOT / "examples" / "dsl" / "warp_fp64.dsl")
    assert first.cuda_source == second.cuda_source
    assert first.ir_dump == second.ir_dump
    assert first.sha256 == second.sha256
    assert "schedule warp_per_row" in first.ir_dump or '"kind": "warp_per_row"' in first.ir_dump
    assert "dsl_spmv_warp_per_row_lpr32_b128_fp64" in first.cuda_source
    assert "__shfl_down_sync" in first.cuda_source
    assert first.ir.schedule.lanes_per_row == 32
    assert first.ir.semantics.nrows == 1806
    assert first.ir.semantics.ncols == 1806
    assert '"nrows": 1806' in first.ir_dump


def test_python_api_subwarp_and_thread_schedules():
    thread = compile_spmv(SpmvSpec(scalar="fp32", schedule="thread_per_row"))
    assert thread.ir.schedule.reduction == "sequential"
    assert "for (Index k = start; k < end; ++k)" in thread.cuda.source
    sub = compile_spmv(
        SpmvSpec(scalar="fp64", schedule="subwarp_per_row", lanes_per_row=16)
    )
    assert sub.ir.schedule.lanes_per_row == 16
    assert "k += 16ull" in sub.cuda.source


@pytest.mark.parametrize(
    "spec, fragment",
    [
        (SpmvSpec(scalar="fp16", schedule="warp_per_row"), "unsupported scalar"),
        (SpmvSpec(scalar="fp64", schedule="warp_per_row", lanes_per_row=16), "lanes_per_row=32"),
        (SpmvSpec(scalar="fp64", schedule="subwarp_per_row", lanes_per_row=3), "invalid lane count"),
        (SpmvSpec(scalar="fp64", schedule="thread_per_row", block_size=30), "invalid block size"),
        (
            SpmvSpec(scalar="fp64", schedule="warp_per_row", reduction="sequential"),
            "incompatible reduction",
        ),
        (SpmvSpec(scalar="fp64", schedule="warp_per_row", fmt="coo"), "unsupported storage format"),
        (SpmvSpec(scalar="fp64", schedule="warp_per_row", index_base=1), "zero-based"),
        (SpmvSpec(scalar="fp64", schedule="warp_per_row", index="int64"), "unsupported index type"),
        (SpmvSpec(scalar="fp64", schedule="block_csr"), "unsupported schedule"),
        (SpmvSpec(scalar="fp64", schedule="warp_per_row", nrows=8), "both nrows and ncols"),
        (
            SpmvSpec(scalar="fp64", schedule="warp_per_row", nrows=-1, ncols=4),
            "nonnegative",
        ),
    ],
)
def test_invalid_configurations_are_rejected(spec, fragment):
    with pytest.raises(CompilerError, match=fragment):
        compile_spmv(spec)


def test_textual_dsl_rejects_unknown_and_missing_keys():
    with pytest.raises(CompilerError, match="unknown key"):
        parse_dsl("operation spmv\nfoo bar\n")
    with pytest.raises(CompilerError, match="missing required keys"):
        parse_dsl("operation spmv\nscalar fp64\n")
    with pytest.raises(CompilerError, match="lanes_per_row must be an integer"):
        parse_dsl(
            "operation spmv\nscalar fp64\nindex int32\nformat csr\n"
            "schedule warp_per_row\nlanes_per_row eight\n"
        )


def test_library_header_matches_compiler(tmp_path):
    script = ROOT / "scripts" / "generate_dsl_kernels.py"
    first = tmp_path / "a.cuh"
    second = tmp_path / "b.cuh"
    subprocess.check_call([sys.executable, str(script), "--output", str(first)])
    subprocess.check_call([sys.executable, str(script), "--output", str(second)])
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
    committed = ROOT / "cpp" / "cuda" / "src" / "dsl_generated_spmv.cuh"
    subprocess.check_call(
        [sys.executable, str(script), "--output", str(committed), "--check"]
    )


def test_cli_dump_ir():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "sparse_compiler",
            "compile",
            str(ROOT / "examples" / "dsl" / "thread_fp64.dsl"),
            "--dump-ir",
        ],
        cwd=ROOT / "compiler",
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"operation"' in completed.stdout
    assert '"kind": "thread_per_row"' in completed.stdout


@pytest.mark.parametrize(
    ("example", "library_kernel"),
    [("thread_fp64", "dsl_spmv_thread"), ("subwarp_fp32", "dsl_spmv_lpr8"), ("warp_fp64", "dsl_spmv_warp")],
)
def test_examples_emit_the_kernels_compiled_into_the_library(example, library_kernel):
    """The GPU tests run the library header, so the examples must lower to the same code."""

    def kernel(text: str, name: str) -> str:
        start = text.index(f"__global__ void {name}(")
        return text[start : text.index("\n}\n", start)].replace(name, "KERNEL")

    result = compile_dsl_file(ROOT / "examples" / "dsl" / f"{example}.dsl")
    header = (ROOT / "cpp/cuda/src/dsl_generated_spmv.cuh").read_text(encoding="utf-8")
    emitted_name = result.cuda_source.split("__global__ void ")[1].split("(")[0]
    assert kernel(result.cuda_source, emitted_name) == kernel(header, library_kernel)
