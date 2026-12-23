from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def find_binary(name: str) -> Path | None:
    candidates = [
        ROOT / "build-ext" / "cpp" / f"{name}.exe",
        ROOT / "build-ext" / "cpp" / name,
        ROOT / "build" / "cpp" / f"{name}.exe",
        ROOT / "build" / "cpp" / name,
    ]
    return next((path for path in candidates if path.is_file()), None)


def bash_path() -> str | None:
    for candidate in (
        r"C:\Program Files\Git\bin\bash.exe",
        shutil.which("bash"),
        "/bin/bash",
    ):
        if not candidate or not Path(candidate).is_file():
            continue
        lowered = candidate.lower()
        if "system32" in lowered or "windowsapps" in lowered:
            continue
        return candidate
    return None


def test_compiler_docs_distinguish_host_and_device_flags():
    report = read("reports/compiler_optimization.md")
    readme = read("README.md")
    query = read("scripts/query_cuda_compiler_flags.py")
    study = read("scripts/run_compiler_opt_study.py")
    for text in (report, query):
        assert "host" in text.lower()
        assert "nvcc -O" in text
        assert "-Xptxas" in text
        assert "Device optimization is controlled by nvcc -O" not in text
        assert "controlled by `nvcc -O`" not in text
    assert "nvcc -O" in readme
    assert "host_nvcc_O3" in study
    assert "device_ptxas_O0" in study
    assert "host_O2_device_O3" not in study
    assert '"role": "device"' in study


def test_profile_nsight_output_names_match_docs():
    script = read("scripts/profile_nsight.sh")
    report = read("reports/compiler_optimization.md")
    clipper = read("reports/compiler_extensions_clipper.md")
    readme = read("README.md")
    assert "ncu_query_metrics.txt" in script
    assert "--export \"${OUTPUT_DIR}/ncu_${IMPL}\"" in script
    assert "ncu_${IMPL}.ncu-rep" in script
    assert "profile_smoke.csv" in script
    assert "environment.txt" in script
    assert "--benchmark spmm" in script
    for text in (report, clipper, readme):
        assert "ncu_query_metrics.txt" in text or "ncu_<impl>.ncu-rep" in text
        assert "ncu_report.ncu-rep" not in text
    assert "ncu_cuda_warp_per_row.ncu-rep" in report
    assert "ncu_cuda_warp.ncu-rep" in clipper
    assert "--mode metrics" in report
    assert "does not launch a kernel" in report


def test_slurm_and_sanitizer_scripts_encode_gpu_and_backend_rules():
    slurm = read("scripts/slurm_compiler_extensions.sbatch")
    sanitizer = read("scripts/run_spmm_sanitizer.sh")
    gpu_tests = read("cpp/tests/test_spmm_gpu.cpp")
    assert "require_cuda_gpu" in slurm
    assert "CPU-only fallback is not accepted" in slurm
    assert "SKIPPED" in slurm
    assert "Refusing to overwrite" in slurm
    assert "SPARSE_ENABLE_SM70=ON" in slurm
    assert 'run_tool memcheck custom' in sanitizer
    assert 'run_tool racecheck custom' in sanitizer
    assert 'run_tool memcheck cusparse' in sanitizer
    assert 'run_tool racecheck cusparse' in sanitizer
    assert '--backends "${group}"' in sanitizer
    assert "custom_memcheck" in sanitizer
    assert "not treated as a pass" in sanitizer
    assert "--backends all|custom|cusparse" in gpu_tests
    assert "zero_nnz" in gpu_tests


def test_spmm_gpu_help_and_backend_rejection():
    binary = find_binary("sparse_spmm_gpu_tests")
    if binary is None:
        return
    help_run = subprocess.run(
        [str(binary), "--help"], check=False, capture_output=True, text=True
    )
    assert help_run.returncode == 0
    assert "--backends all|custom|cusparse" in help_run.stdout
    bad = subprocess.run(
        [str(binary), "--backends", "not-a-backend"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 1
    assert "backends must be all, custom or cusparse" in bad.stderr


def test_spmm_gpu_skip_without_cuda_or_device():
    binary = find_binary("sparse_spmm_gpu_tests")
    if binary is None:
        return
    completed = subprocess.run(
        [str(binary), "--backends", "custom"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode == 77:
        assert "SKIPPED" in completed.stdout
    else:
        assert completed.returncode == 0
        assert "Backend group: custom" in completed.stdout


def test_cpu_spmm_zero_nnz_still_passes():
    binary = find_binary("sparse_spmm_tests")
    if binary is None:
        return
    completed = subprocess.run(
        [str(binary)], check=False, capture_output=True, text=True
    )
    assert completed.returncode == 0
    assert "CPU SpMM tests:" in completed.stdout
    assert "0 failures" in completed.stdout
    source = read("cpp/tests/test_spmm.cpp")
    assert "zero nnz" in source or "CsrMatrix<T> zero(3, 3, {0, 0, 0, 0}" in source


def test_spmm_sanitizer_script_fails_without_gpu_binary_or_tool(tmp_path):
    bash = bash_path()
    if bash is None:
        return
    env = os.environ.copy()
    env["BUILD_DIR"] = str(tmp_path / "missing-build")
    env["LOG_DIR"] = str(tmp_path / "logs")
    completed = subprocess.run(
        [bash, "scripts/run_spmm_sanitizer.sh"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )
    assert completed.returncode != 0
    combined = completed.stdout + completed.stderr
    assert "compute-sanitizer was not found" in combined or "Missing" in combined


def test_modified_shell_scripts_pass_bash_syntax_check():
    bash = bash_path()
    if bash is None:
        return
    for script in (
        "scripts/profile_nsight.sh",
        "scripts/run_spmm_sanitizer.sh",
        "scripts/slurm_compiler_extensions.sbatch",
    ):
        completed = subprocess.run(
            [bash, "-n", script],
            check=False,
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        assert completed.returncode == 0, completed.stderr


def run_sanitizer_with_failing_group(tmp_path, group: str):
    """Run the real script with stub binaries; racecheck fails for one group."""
    bash = bash_path()
    if bash is None:
        return None
    binary = tmp_path / "build" / "cpp" / "sparse_spmm_gpu_tests"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"#!/bin/sh\nexit 0\n")
    sanitizer = tmp_path / "fake-sanitizer"
    sanitizer.write_bytes(
        f'#!/bin/sh\ncase "$*" in *racecheck*"--backends {group}"*) exit 1;; esac\n'.encode()
    )
    binary.chmod(0o755)
    sanitizer.chmod(0o755)
    env = os.environ.copy()
    env["BUILD_DIR"] = (tmp_path / "build").as_posix()
    env["LOG_DIR"] = (tmp_path / "logs").as_posix()
    env["COMPUTE_SANITIZER"] = sanitizer.as_posix()
    completed = subprocess.run(
        [bash, "scripts/run_spmm_sanitizer.sh"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )
    return completed, (tmp_path / "logs" / "status.txt")


def test_cusparse_finding_is_recorded_without_failing_the_sanitizer_script(tmp_path):
    result = run_sanitizer_with_failing_group(tmp_path, "cusparse")
    if result is None:
        return
    completed, status = result
    assert completed.returncode == 0, completed.stderr
    assert "cusparse_racecheck_exit=1" in status.read_text(encoding="utf-8")
    assert "not treated as a pass" in completed.stderr


def test_custom_kernel_finding_fails_after_all_groups_are_recorded(tmp_path):
    result = run_sanitizer_with_failing_group(tmp_path, "custom")
    if result is None:
        return
    completed, status = result
    assert completed.returncode == 1
    text = status.read_text(encoding="utf-8")
    assert "custom_racecheck_exit=1" in text
    assert "cusparse_racecheck_exit=0" in text
