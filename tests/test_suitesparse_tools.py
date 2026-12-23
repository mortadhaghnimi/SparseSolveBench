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
