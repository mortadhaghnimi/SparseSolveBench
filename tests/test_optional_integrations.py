from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_taco_integration_skips_or_passes():
    script = ROOT / "integrations" / "taco" / "run_taco_spmv.py"
    completed = subprocess.run(
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode in {0, 77}
    if completed.returncode == 77:
        assert "skipped" in completed.stdout
    else:
        assert '"correctness_passed": true' in completed.stdout


def test_cutile_env_check_skips_or_reports():
    script = ROOT / "experiments" / "cutile" / "check_cutile_env.py"
    completed = subprocess.run(
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode in {0, 77}
    assert "cuda_tile_imported" in completed.stdout


def test_cutile_kernel_skips_or_passes():
    script = ROOT / "experiments" / "cutile" / "csr_spmv_gather.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--poisson", "4", "--warmup", "1", "--repeats", "1"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode in {0, 77}
    if completed.returncode == 77:
        assert "SKIPPED" in completed.stdout
    else:
        assert '"correctness_passed": true' in completed.stdout
