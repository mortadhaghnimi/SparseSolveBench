#!/usr/bin/env python3
"""Download SuiteSparse/NIST matrices listed in data/matrices/manifest.json.

Existing destination files are left untouched. The script never deletes user files.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

USER_AGENT = "SparseSolveBench/1.0 (research matrix download)"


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


def prepare_matrix(entry: dict, dest_dir: Path, force: bool) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    mtx_path = dest_dir / entry["local_filename"]
    expected_mtx = entry.get("sha256_mtx")
    expected_gz = entry.get("sha256_mtx_gz")

    if mtx_path.exists() and not force:
        if expected_mtx and sha256_file(mtx_path) != expected_mtx:
            raise RuntimeError(
                f"{mtx_path} exists but its SHA-256 does not match the manifest. "
                "The existing file was left unchanged."
            )
        print(f"already present: {mtx_path}")
        return mtx_path

    payload = download(entry["download_url"])
    if expected_gz and sha256_bytes(payload) != expected_gz:
        raise RuntimeError(f"SHA-256 mismatch for downloaded archive of {entry['name']}")

    if entry["download_url"].endswith(".gz"):
        try:
            mtx_bytes = gzip.decompress(payload)
        except OSError as exc:
            raise RuntimeError(f"failed to decompress {entry['name']}: {exc}") from exc
    else:
        raise RuntimeError("this script currently expects a .mtx.gz download URL")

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
        prepare_matrix(entry, dest, args.force)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
