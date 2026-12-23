from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import download_matrices as dl  # noqa: E402

MTX = b"%%MatrixMarket matrix coordinate real general\n2 2 1\n1 2 3.0\n"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tar_gz(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def entry(payload: bytes, suffix: str = ".tar.gz", **extra) -> dict:
    return {
        "name": "toy",
        "download_url": f"https://example.invalid/toy{suffix}",
        "archive_member": "toy/toy.mtx",
        "local_filename": "toy.mtx",
        "sha256_archive": digest(payload),
        "sha256_mtx": digest(MTX),
        **extra,
    }


def test_tar_archive_extracts_only_the_named_member(monkeypatch, tmp_path):
    payload = tar_gz({"toy/toy_b.mtx": b"rhs", "../evil.mtx": b"x", "toy/toy.mtx": MTX})
    monkeypatch.setattr(dl, "download", lambda _url: payload)
    dest = tmp_path / "dest"
    dl.prepare_matrix(entry(payload), dest, force=False)
    assert [path.name for path in tmp_path.rglob("*") if path.is_file()] == ["toy.mtx"]
    assert (dest / "toy.mtx").read_bytes() == MTX


def test_gz_manifest_entries_still_work(monkeypatch, tmp_path):
    payload = gzip.compress(MTX)
    item = entry(payload, ".mtx.gz")
    item["sha256_mtx_gz"] = item.pop("sha256_archive")
    monkeypatch.setattr(dl, "download", lambda _url: payload)
    dl.prepare_matrix(item, tmp_path, force=False)
    assert (tmp_path / "toy.mtx").read_bytes() == MTX


@pytest.mark.parametrize("field", ["sha256_archive", "sha256_mtx"])
def test_checksum_mismatch_writes_nothing(monkeypatch, tmp_path, field):
    payload = tar_gz({"toy/toy.mtx": MTX})
    monkeypatch.setattr(dl, "download", lambda _url: payload)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        dl.prepare_matrix(entry(payload, **{field: "0" * 64}), tmp_path, force=False)
    assert not (tmp_path / "toy.mtx").exists()


def test_cached_archive_is_reused_and_still_verified(monkeypatch, tmp_path):
    payload = tar_gz({"toy/toy.mtx": MTX})
    calls = []
    monkeypatch.setattr(dl, "download", lambda url: calls.append(url) or payload)
    cache = tmp_path / "cache"
    dl.prepare_matrix(entry(payload), tmp_path / "a", False, cache)
    dl.prepare_matrix(entry(payload), tmp_path / "b", False, cache)
    assert len(calls) == 1
    (cache / "toy.tar.gz").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        dl.prepare_matrix(entry(payload), tmp_path / "c", False, cache)


def test_missing_member_is_an_error(monkeypatch, tmp_path):
    payload = tar_gz({"toy/other.mtx": MTX})
    monkeypatch.setattr(dl, "download", lambda _url: payload)
    with pytest.raises(RuntimeError, match="failed to unpack"):
        dl.prepare_matrix(entry(payload), tmp_path, force=False)


def test_suite_matches_manifest_and_keeps_splits_apart():
    manifest = json.loads(
        (ROOT / "data/matrices/suitesparse_manifest.json").read_text(encoding="utf-8")
    )
    suite = json.loads(
        (ROOT / "data/experiments/suitesparse_suite.json").read_text(encoding="utf-8")
    )
    roles = {item["name"]: item["suite_role"] for item in manifest["matrices"]}
    split = {role: {case["id"] for case in suite[role]} for role in ("tuning", "heldout")}
    assert not split["tuning"] & split["heldout"]
    assert {name for name, role in roles.items() if role == "heldout"} == split["heldout"]
    assert {name for name, role in roles.items() if role == "tuning"} | {"poisson512"} == split[
        "tuning"
    ]
    for item in manifest["matrices"]:
        assert len(item["sha256_archive"]) == len(item["sha256_mtx"]) == 64
        assert item["download_url"].startswith("https://sparse.tamu.edu/MM/")


def test_spmm_suite_dry_run_covers_every_case(monkeypatch, tmp_path):
    import run_spmm_suite as runner

    out = tmp_path / "spmm"
    argv = ["run_spmm_suite.py", "--benchmark", "bench", "--output-dir", str(out), "--dry-run"]
    monkeypatch.setattr(sys, "argv", argv)
    assert runner.main() == 0
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    suite = json.loads(runner.DEFAULT_SUITE.read_text(encoding="utf-8"))
    cases = len(suite["tuning"]) + len(suite["heldout"])
    assert len(manifest["cases"]) == cases * suite["spmm_protocol"]["independent_runs"]
    assert manifest["failures"] == []
    with pytest.raises(SystemExit, match="refusing to mix"):
        runner.main()


def test_spmm_suite_reports_a_failing_benchmark(monkeypatch, tmp_path):
    import run_spmm_suite as runner

    class Failed:
        returncode = 1

    out = tmp_path / "spmm"
    argv = ["run_spmm_suite.py", "--benchmark", "bench", "--output-dir", str(out), "--runs", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(runner.subprocess, "run", lambda *_a, **_k: Failed())
    monkeypatch.setattr(runner, "git_text", lambda _args: "unknown")
    assert runner.main() == 1
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["failures"]) == len(manifest["cases"]) > 0


def test_analysis_selects_tiles_from_tuning_rows_only():
    import analyze_suitesparse as analysis

    def key(role, matrix, name):
        return ("spmm", "h100", role, matrix, "fp64", 32, name, "kernel_event")

    medians = {
        key("tuning", "a", "cuda_tiled1"): 3.0,
        key("tuning", "a", "cuda_tiled4"): 2.0,
        key("tuning", "a", "cuda_tiled8"): 4.0,
        # tiled8 is best on the held-out matrix, which must not change the choice.
        key("heldout", "b", "cuda_tiled4"): 6.0,
        key("heldout", "b", "cuda_tiled8"): 1.0,
        key("heldout", "b", "cuda_thread"): 9.0,
        key("heldout", "b", "cusparse"): 3.0,
    }
    tiles = analysis.select_tiles(medians)
    assert tiles == {("h100", "fp64", 32): "cuda_tiled4"}
    row = next(r for r in analysis.comparison_rows(medians, tiles) if r["matrix"] == "b")
    assert row["chosen_kernel_ms"] == 6.0
    assert row["chosen_over_cusparse"] == 2.0
    assert row["cusparse_wins"] is True
    assert row["cusparse_beats_all_custom"] is False
    group = analysis.summarize_group(("spmm", "h100", "heldout", "fp64", 32), [row])
    assert group["geomean_kernel_chosen_over_cusparse"] == 2.0
    assert group["geomean_kernel_other_custom_over_chosen"] == 1.5
    assert group["cusparse_wins_kernel"] == ["b"]
    assert group["cusparse_beats_every_custom_kernel"] == []


def test_archive_keeps_hashes_and_removes_user_paths(tmp_path):
    import gzip
    import hashlib

    import archive_suitesparse_run as archiver

    source = tmp_path / "raw"
    (source / "spmm" / "run1").mkdir(parents=True)
    log = b"wrote /mnt/home/someone/out/a.csv from /dev/shm/someone-ssmc-Ab12/build\n"
    (source / "spmm.log").write_bytes(log)
    (source / "spmm" / "run1" / "a.csv.run1.meta.jsonl").write_bytes(b'{"width": 8}\n')
    destination = tmp_path / "archive"
    provenance: dict = {}
    archiver.archive(source, destination, provenance)

    assert (destination / "spmm.log").read_text() == "wrote $HOME/out/a.csv from $WORK_DIR/build\n"
    assert provenance["archive"]["rewritten_files"] == ["spmm.log"]
    assert provenance["archive"]["original_sha256"]["spmm.log"] == hashlib.sha256(log).hexdigest()
    assert gzip.decompress((destination / "spmm_meta.jsonl.gz").read_bytes()) == b'{"width": 8}\n'
    with pytest.raises(SystemExit):
        archiver.archive(source, destination, provenance)


def test_sanitizer_summary_separates_backends(tmp_path):
    import archive_suitesparse_run as archiver

    (tmp_path / "custom_racecheck.log").write_text(
        "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n")
    (tmp_path / "custom_racecheck.exitcode").write_text("0\n")
    (tmp_path / "cusparse_racecheck.log").write_text(
        "Error: Race reported between Write access at void cusparse::csrmv_v3_kernel<int>(int)\n"
        "========= RACECHECK SUMMARY: 6 hazards displayed (5 errors, 1 warning)\n")
    (tmp_path / "cusparse_racecheck.exitcode").write_text("1\n")
    summary = archiver.sanitizer_summary(tmp_path)
    assert summary["custom_racecheck"]["errors"] == 0
    assert summary["cusparse_racecheck"] == {
        "exit_code": 1, "hazards": 6, "errors": 5, "warnings": 1,
        "kernels": ["cusparse::csrmv_v3_kernel"],
    }
    # A missing log is unknown, not clean.
    assert summary["custom_memcheck"] == {"exit_code": None, "errors": None}


def test_profile_check_rejects_scaled_units_and_missing_counters(tmp_path):
    import archive_suitesparse_run as archiver

    header = '"ID","Kernel Name","gpu__time_duration.sum","dram__bytes_read.sum","smsp__inst_executed.sum"\n'
    good = header + '"","","ns","byte","inst"\n"0","spmm_warp_per_row_kernel<double>(int)","5","6","7"\n'
    path = tmp_path / "cant_w32_cuda_warp.csv"

    def result() -> list[str]:
        return [p for p in archiver.check_profiles(tmp_path) if "cant_w32_cuda_warp" in p]

    assert result() == ["ncu cant_w32_cuda_warp: missing"]
    path.write_text(good)
    assert result() == []
    path.write_text(good.replace('"byte"', '"Mbyte"'))
    assert result() == ["ncu cant_w32_cuda_warp: not in base units"]
    path.write_text(good.replace('"6"', '"n/a"'))
    assert result() == ["ncu cant_w32_cuda_warp: required counter missing"]
    path.write_text(good.replace(',"7"\n', "\n"))
    assert result() == ["ncu cant_w32_cuda_warp: incomplete export"]
    path.write_text(good.replace("warp_per_row", "thread_per_row"))
    assert result() == ["ncu cant_w32_cuda_warp: unexpected kernel"]
