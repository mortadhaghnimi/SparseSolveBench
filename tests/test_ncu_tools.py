from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "ncu"
sys.path.insert(0, str(ROOT / "scripts"))

import query_ncu_metrics as query  # noqa: E402
import summarize_ncu  # noqa: E402
from ncu_metrics import CANDIDATES, base_name, is_launch_attribute  # noqa: E402

BASE = (DATA / "query_base_gh100.txt").read_text(encoding="utf-8")
SUFFIX = (DATA / "query_suffix_gh100.txt").read_text(encoding="utf-8")
LAUNCH = (DATA / "query_launch_gh100.txt").read_text(encoding="utf-8")


def fake_ncu(monkeypatch, base=(0, BASE), suffix=(0, SUFFIX), launch=(0, LAUNCH)):
    calls = []

    def run(command, **_kwargs):
        calls.append(command[1:])
        if "--version" in command:
            code, text = 0, "Version 2025.2.1.0"
        elif "--query-metrics-mode" in command:
            code, text = suffix
        elif "--query-metrics-collection" in command:
            code, text = launch
        else:
            code, text = base
        return subprocess.CompletedProcess(command, code, stdout=text, stderr="")

    monkeypatch.setattr(query.shutil, "which", lambda _name: "ncu")
    monkeypatch.setattr(query.subprocess, "run", run)
    return calls


def run_main(monkeypatch, tmp_path) -> tuple[int, dict]:
    output = tmp_path / "ncu.json"
    monkeypatch.setattr(sys, "argv", ["query_ncu_metrics.py", "--output", str(output)])
    code = query.main()
    return code, json.loads(output.read_text(encoding="utf-8"))


def test_parser_reads_names_and_skips_headers_and_wrapped_text():
    names = query.parse_metric_names(BASE)
    assert "dram__bytes" in names
    assert "FBSP.TriageCompute.dramc__throughput" in names
    assert not {"Device", "Metric", "equals", "across"} & set(names)
    assert "dram__bytes.sum" in query.parse_metric_names(SUFFIX)
    assert "launch__registers_per_thread" in query.parse_metric_names(LAUNCH)


def test_real_query_output_resolves_every_candidate(monkeypatch, tmp_path):
    calls = fake_ncu(monkeypatch)
    code, report = run_main(monkeypatch, tmp_path)
    assert code == 0
    assert report["status"] == "queried"
    assert report["candidates_present"] == list(CANDIDATES)
    assert report["candidates_missing"] == []
    assert report["ncu_metrics_argument"].split(",") == list(CANDIDATES)
    suffix_call = next(call for call in calls if "--query-metrics-mode" in call)
    requested = suffix_call[suffix_call.index("--metrics") + 1].split(",")
    assert all("." not in name and not is_launch_attribute(name) for name in requested)


def test_missing_metric_and_missing_suffix_are_distinct():
    status = query.classify(
        ["dram__bytes.sum", "dram__bytes.pct", "nvlrx__bytes.sum", "launch__block_size", "launch__x"],
        base={"dram__bytes"},
        suffixed={"dram__bytes.sum"},
        launch={"launch__block_size"},
    )
    assert status == {
        "dram__bytes.sum": "available",
        "dram__bytes.pct": "unsupported_suffix",
        "nvlrx__bytes.sum": "unavailable",
        "launch__block_size": "available",
        "launch__x": "unavailable",
    }


def test_base_name_match_is_exact_not_substring():
    status = query.classify(
        ["dram__bytes.sum"], base={"dram__bytes_read"}, suffixed=set(), launch=set()
    )
    assert status["dram__bytes.sum"] == "unavailable"


@pytest.mark.parametrize("failed", ["base", "suffix", "launch"])
def test_failed_query_is_unverified_not_missing(monkeypatch, tmp_path, failed):
    fake_ncu(monkeypatch, **{failed: (1, "==ERROR== query failed\n")})
    code, report = run_main(monkeypatch, tmp_path)
    assert code == 1
    assert report["status"] == "query_failed"
    assert report["candidates_unverified"]
    assert report["candidates_missing"] == []
    assert not set(report["candidates_unverified"]) & set(report["candidates_present"])


def test_empty_listing_with_exit_zero_is_a_failed_query(monkeypatch, tmp_path):
    fake_ncu(monkeypatch, base=(0, "No devices found\n"))
    code, report = run_main(monkeypatch, tmp_path)
    assert code == 1
    assert report["base_metrics_listed"] is None
    assert report["candidates_missing"] == []


def summarize(monkeypatch, tmp_path, csv_path) -> dict:
    output = tmp_path / "summary.json"
    monkeypatch.setattr(
        sys, "argv", ["summarize_ncu.py", "--csv", str(csv_path), "--output", str(output)]
    )
    assert summarize_ncu.main() == 0
    return json.loads(output.read_text(encoding="utf-8"))


def test_summary_covers_every_queried_metric():
    assert set(CANDIDATES) <= set(summarize_ncu.WANTED)
    assert all(base_name(name) == name for name in CANDIDATES if is_launch_attribute(name))


def test_summary_of_real_export_keeps_units_and_nulls(monkeypatch, tmp_path):
    summary = summarize(monkeypatch, tmp_path, DATA / "raw_page_gh100.csv")
    assert summary["format"] == "ncu_raw_or_wide"
    assert len(summary["rows"]) == 2
    row = summary["rows"][0]
    assert row["dram__bytes_read.sum"] == "1.958536"
    assert summary["units"]["dram__bytes_read.sum"] == "Gbyte"
    assert summary["units"]["dram__bytes_write.sum"] == "Mbyte"
    assert row["launch__registers_per_thread"] == "32"
    assert row["dram__bytes.sum"] is None
    assert "dram__bytes.sum" in summary["columns_missing"]


def test_summary_does_not_turn_na_into_a_value(monkeypatch, tmp_path):
    csv_path = tmp_path / "raw.csv"
    csv_path.write_text(
        '"ID","Kernel Name","dram__bytes.sum"\n"","","byte"\n"0","probe","n/a"\n',
        encoding="utf-8",
    )
    assert summarize(monkeypatch, tmp_path, csv_path)["rows"][0]["dram__bytes.sum"] is None


@pytest.mark.parametrize(
    ("keep", "kernel_rows", "truncated"),
    [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 1, 0), (3.5, 2, 1)],
    ids=["empty", "header", "units", "one-launch", "cut-row"],
)
def test_incomplete_exports_are_reported(monkeypatch, tmp_path, keep, kernel_rows, truncated):
    lines = (DATA / "raw_page_gh100.csv").read_text(encoding="utf-8").splitlines()
    lines = [line for line in lines if not line.startswith("==")]
    text = "\n".join(lines[: int(keep)])
    if keep != int(keep):
        text += "\n" + ",".join(lines[int(keep)].split(",")[:3])
    csv_path, output = tmp_path / "raw.csv", tmp_path / "summary.json"
    csv_path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["summarize_ncu.py", "--csv", str(csv_path), "--output", str(output)]
    )
    code = summarize_ncu.main()
    summary = json.loads(output.read_text(encoding="utf-8"))
    complete = kernel_rows > 0 and truncated == 0
    assert (code == 0) is complete
    assert summary["complete"] is complete
    assert len(summary["rows"]) == kernel_rows
    assert summary["truncated_rows"] == truncated
