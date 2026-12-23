#!/usr/bin/env python3
"""Download the matrices listed in a manifest and verify their SHA-256 checksums.

manifest.json lists small NIST files (.mtx.gz). suitesparse_manifest.json lists
larger SuiteSparse archives (.tar.gz); only the named .mtx member is extracted.

Existing destination files are left untouched. The script never deletes user files.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

USER_AGENT = "matrix-downloader/1.0"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            if getattr(response, "status", 200) != 200:
                raise RuntimeError(f"download failed with HTTP {response.status}: {url}")
            return response.read()
    except Exception as exc:  # noqa: BLE001 - surface the original network error
        raise RuntimeError(f"failed to download {url}: {exc}") from exc


def fetch_archive(entry: dict, archive_dir: Path | None) -> bytes:
    """Return the archive, using archive_dir as a cache when it is given."""
    cached = archive_dir / entry["download_url"].rsplit("/", 1)[1] if archive_dir else None
    if cached is not None and cached.is_file():
        return cached.read_bytes()
    payload = download(entry["download_url"])
    if cached is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cached.with_suffix(cached.suffix + ".tmp")
        tmp_path.write_bytes(payload)
        tmp_path.replace(cached)
    return payload


def unpack(entry: dict, payload: bytes) -> bytes:
    url = entry["download_url"]
    try:
        if url.endswith(".tar.gz"):
            with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
                member = archive.extractfile(entry["archive_member"])
                if member is None:
                    raise RuntimeError(f"{entry['archive_member']} is not a regular file")
                return member.read()
        if url.endswith(".gz"):
            return gzip.decompress(payload)
    except (OSError, KeyError, tarfile.TarError) as exc:
        raise RuntimeError(f"failed to unpack {entry['name']}: {exc}") from exc
    raise RuntimeError("expected a .mtx.gz or .tar.gz download URL")


def prepare_matrix(
    entry: dict, dest_dir: Path, force: bool, archive_dir: Path | None = None
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    mtx_path = dest_dir / entry["local_filename"]
    expected_mtx = entry.get("sha256_mtx")
    expected_archive = entry.get("sha256_archive") or entry.get("sha256_mtx_gz")

    if mtx_path.exists() and not force:
        if expected_mtx and sha256_file(mtx_path) != expected_mtx:
            raise RuntimeError(
                f"{mtx_path} exists but its SHA-256 does not match the manifest. "
                "The existing file was left unchanged."
            )
        print(f"already present: {mtx_path}")
        return mtx_path

    payload = fetch_archive(entry, archive_dir)
    if expected_archive and sha256_bytes(payload) != expected_archive:
        raise RuntimeError(f"SHA-256 mismatch for the archive of {entry['name']}")
    mtx_bytes = unpack(entry, payload)
    if expected_mtx and sha256_bytes(mtx_bytes) != expected_mtx:
        raise RuntimeError(f"SHA-256 mismatch for decompressed {entry['name']}")

    tmp_path = mtx_path.with_suffix(mtx_path.suffix + ".tmp")
    tmp_path.write_bytes(mtx_bytes)
    tmp_path.replace(mtx_path)
    print(f"wrote {mtx_path}")
    return mtx_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default="data/matrices/manifest.json",
        help="Matrix manifest path",
    )
    parser.add_argument(
        "--dest",
        required=True,
        help="Destination directory for decompressed .mtx files",
    )
    parser.add_argument("--name", action="append", help="Download only this matrix name")
    parser.add_argument(
        "--archive-dir",
        type=Path,
        help="Keep archives here and reuse them, still verified, instead of downloading again",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing destination file after checksum verification of the download",
    )
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    selected = manifest["matrices"]
    if args.name:
        wanted = set(args.name)
        selected = [entry for entry in selected if entry["name"] in wanted]
        missing = wanted.difference({entry["name"] for entry in selected})
        if missing:
            raise SystemExit(f"unknown matrix name(s): {', '.join(sorted(missing))}")

    dest = Path(args.dest)
    for entry in selected:
        prepare_matrix(entry, dest, args.force, args.archive_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
