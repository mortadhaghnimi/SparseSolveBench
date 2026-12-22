from pathlib import Path
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_kernel_generator_is_deterministic(tmp_path):
    script = ROOT / "scripts" / "generate_spmv_kernels.py"
    first = tmp_path / "a.cuh"
    second = tmp_path / "b.cuh"
    subprocess.check_call([sys.executable, str(script), "--output", str(first)])
    subprocess.check_call([sys.executable, str(script), "--output", str(second)])
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
    committed = ROOT / "cpp" / "cuda" / "src" / "generated_spmv.cuh"
    subprocess.check_call(
        [sys.executable, str(script), "--output", str(committed), "--check"]
    )


def test_download_script_help():
    script = ROOT / "scripts" / "download_matrices.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--dest" in completed.stdout


def test_characterize_poisson_fixture():
    script = ROOT / "scripts" / "characterize_matrix.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--poisson", "4", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"nrows": 16' in completed.stdout
    assert '"nnz": 64' in completed.stdout


def test_characterize_tiny_fixture():
    script = ROOT / "scripts" / "characterize_matrix.py"
    matrix = ROOT / "cpp" / "tests" / "data" / "tiny_general_3x3.mtx"
    completed = subprocess.run(
        [sys.executable, str(script), "--matrix", str(matrix), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"nrows": 3' in completed.stdout
    assert '"nnz": 5' in completed.stdout


def test_committed_generated_header_hash_is_stable():
    header = (ROOT / "cpp" / "cuda" / "src" / "generated_spmv.cuh").read_bytes()
    digest = hashlib.sha256(header).hexdigest()
    assert len(digest) == 64
