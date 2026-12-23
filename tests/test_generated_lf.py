from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_generated_headers_are_lf_and_match_generators(tmp_path):
    dsl_out = tmp_path / "dsl_generated_spmv.cuh"
    spmv_out = tmp_path / "generated_spmv.cuh"
    subprocess.check_call(
        [sys.executable, str(ROOT / "scripts" / "generate_dsl_kernels.py"), "--output", str(dsl_out)]
    )
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_spmv_kernels.py"),
            "--output",
            str(spmv_out),
        ]
    )
    for generated, committed in (
        (dsl_out, ROOT / "cpp" / "cuda" / "src" / "dsl_generated_spmv.cuh"),
        (spmv_out, ROOT / "cpp" / "cuda" / "src" / "generated_spmv.cuh"),
    ):
        data = generated.read_bytes()
        committed_data = committed.read_bytes()
        assert b"\r" not in data
        assert b"\r" not in committed_data
        assert sha256_bytes(data) == sha256_bytes(committed_data)
        assert data.endswith(b"\n")


def test_shell_and_slurm_scripts_use_lf():
    paths = list((ROOT / "scripts").glob("*.sh")) + list((ROOT / "scripts").glob("*.sbatch"))
    assert paths
    for path in paths:
        assert b"\r" not in path.read_bytes(), path.name
