from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_compiler_opt_study as study  # noqa: E402
from query_cuda_compiler_flags import flag_mentioned  # noqa: E402


def run_script(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def test_compiler_flag_query_skips_without_nvcc(tmp_path):
    output = tmp_path / "flags.json"
    completed = run_script("query_cuda_compiler_flags.py", "--output", str(output))
    payload = json.loads(output.read_text(encoding="utf-8"))
    if completed.returncode == 77:
        assert payload["status"] == "skipped"
        assert "nvcc" in payload["reason"]
    else:
        assert completed.returncode == 0
        assert payload["status"] == "queried"
        assert payload["flags"]


def test_compiler_opt_study_skips_without_nvcc(tmp_path):
    completed = run_script("run_compiler_opt_study.py", "--output-dir", str(tmp_path))
    payload = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    if completed.returncode == 77:
        assert payload["status"] == "skipped"
    else:
        assert completed.returncode in {0, 1}
        assert payload["status"] in {"completed", "completed_with_failures"}
        assert payload["cases"]
        assert payload["measurements"] == ["smoke_3x3", "poisson16", "poisson32"]


def test_ncu_metric_query_skips_without_ncu(tmp_path):
    output = tmp_path / "ncu.json"
    completed = run_script("query_ncu_metrics.py", "--output", str(output))
    payload = json.loads(output.read_text(encoding="utf-8"))
    if completed.returncode == 77:
        assert payload["status"] == "skipped"
    else:
        assert completed.returncode in {0, 1}
        assert "candidates" in payload


def test_ncu_summarizer_keeps_missing_metrics_null(tmp_path):
    csv_path = tmp_path / "ncu.csv"
    csv_path.write_text(
        "Kernel Name,gpu__time_duration.sum\nprobe,1.25\n", encoding="utf-8"
    )
    output = tmp_path / "summary.json"
    completed = run_script(
        "summarize_ncu.py", "--csv", str(csv_path), "--output", str(output)
    )
    assert completed.returncode == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["format"] == "ncu_raw_or_wide"
    assert "gpu__time_duration.sum" in payload["columns_present"]
    assert "dram__bytes.sum" in payload["columns_missing"]
    assert payload["rows"][0]["gpu__time_duration.sum"] == "1.25"
    assert payload["rows"][0]["dram__bytes.sum"] is None


def test_ncu_summarizer_reads_raw_page_units_row(tmp_path):
    csv_path = tmp_path / "ncu_raw.csv"
    csv_path.write_text(
        "==PROF== Connected to process\n"
        '"ID","Kernel Name","gpu__time_duration.sum","dram__bytes.sum"\n'
        '"","","ns","byte"\n'
        '"0","probe","12.5","1,024"\n',
        encoding="utf-8",
    )
    output = tmp_path / "summary.json"
    completed = run_script(
        "summarize_ncu.py", "--csv", str(csv_path), "--output", str(output)
    )
    assert completed.returncode == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["rows"][0]["Kernel Name"] == "probe"
    assert payload["rows"][0]["gpu__time_duration.sum"] == "12.5"
    assert payload["rows"][0]["dram__bytes.sum"] == "1,024"
    assert payload["rows"][0]["launch__registers_per_thread"] is None


def test_ncu_summarizer_reads_long_metric_rows(tmp_path):
    csv_path = tmp_path / "ncu_long.csv"
    csv_path.write_text(
        '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","probe","Duration","ns","97600"\n'
        '"0","probe","Memory Throughput","%","38.38"\n',
        encoding="utf-8",
    )
    output = tmp_path / "summary.json"
    completed = run_script(
        "summarize_ncu.py", "--csv", str(csv_path), "--output", str(output)
    )
    assert completed.returncode == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["format"] == "ncu_long"
    assert payload["rows"][0]["Duration"] == "97600"
    assert payload["rows"][0]["Memory Throughput"] == "38.38"
    assert payload["rows"][0]["Achieved Occupancy"] is None
    assert "dram__bytes.sum" in payload["columns_missing"]


NVCC_HELP_EXCERPT = """
--optimize <level>                                  (-O)
        Specify optimization level for host code.
--ptxas-options <options>,...                       (-Xptxas)
--maxrregcount <amount>                             (-maxrregcount)
"""


def test_optimization_levels_are_recognized_in_real_nvcc_help():
    for flag in ("-O0", "-O2", "-O3", "-Xptxas=-O0", "--maxrregcount=32"):
        assert flag_mentioned(flag, NVCC_HELP_EXCERPT), flag
    assert not flag_mentioned("--no-such-flag", NVCC_HELP_EXCERPT)
    assert not flag_mentioned("-O3", "--ptxas-options (-Xptxas)")


def test_study_that_skips_every_case_is_not_reported_as_completed(tmp_path, monkeypatch):
    monkeypatch.setattr(study.shutil, "which", lambda name: name if name == "nvcc" else None)
    monkeypatch.setattr(
        study, "run", lambda cmd: subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    )
    monkeypatch.setattr(sys, "argv", ["study", "--output-dir", str(tmp_path)])
    assert study.main() == 1
    payload = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert {case["status"] for case in payload["cases"]} == {"skipped"}
    assert payload["status"] == "no_cases_ran"
