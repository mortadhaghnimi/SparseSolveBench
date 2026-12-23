#!/usr/bin/env python3
"""Verify one slurm_suitesparse_eval.sbatch output directory and archive it.

Nothing is archived unless every check passes. cuSPARSE sanitizer findings are
recorded in provenance.json and do not fail verification; findings in the custom
kernels do. Archived text replaces the user's home directory with $HOME and the
node-local work directory with $WORK_DIR. provenance.json keeps the SHA-256 of
each original file and lists the files that were rewritten.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPUS = {
    "h100": ("NVIDIA H100 NVL", "9.0"),
    "v100s": ("Tesla V100S-PCIE-32GB", "7.0"),
    "rtx8000": ("Quadro RTX 8000", "7.5"),
}
TESTS = ("sparse_cpu_tests", "sparse_gpu_tests", "sparse_spmm_tests", "sparse_spmm_gpu_tests")
STEPS = ("tests", "sanitizer", "spmv", "spmm", "ptxas", "ncu")
SPMV_NAMES = {
    "cpu_reference", "cpu_serial_compute", "cpu_openmp_compute", "cuda_thread_per_row",
    "cuda_warp_per_row", "cuda_short_rows", "cuda_adaptive", "cuda_generated_lpr8",
    "cuda_generated_lpr16", "cusparse",
}
GPU_SCOPES = {"kernel_event", "resident_wall", "per_call_wall", "oneshot_wall"}
SPMM_GPU_NAMES = ("cuda_thread", "cuda_warp", "cuda_tiled1", "cuda_tiled4", "cuda_tiled8", "cusparse")
NCU_CASES = tuple(("poisson512", width) for width in (8, 32, 128)) + tuple(
    (name, 32) for name in ("cant", "webbase-1M", "cop20k_A"))
NCU_REQUIRED = ("gpu__time_duration.sum", "dram__bytes_read.sum", "smsp__inst_executed.sum")
NCU_KERNEL = {"cuda_thread": "spmm_thread_per_row_kernel", "cuda_warp": "spmm_warp_per_row_kernel"}
PATHS = (
    (re.compile(r"/(?:mnt/)?home/[A-Za-z0-9._-]+"), "$HOME"),
    (re.compile(r"/(?:tmp|dev/shm)/[A-Za-z0-9._]+-ssmc-[A-Za-z0-9]+"), "$WORK_DIR"),
)


class Verifier:
    def __init__(self) -> None:
        self.problems: list[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.problems.append(message)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def rows_of(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sanitizer_summary(directory: Path) -> dict[str, dict]:
    result = {}
    for group in ("custom", "cusparse"):
        for tool in ("memcheck", "racecheck"):
            text = read(directory / f"{group}_{tool}.log")
            code = read(directory / f"{group}_{tool}.exitcode").strip()
            entry: dict = {"exit_code": int(code) if code else None}
            if tool == "memcheck":
                match = re.search(r"ERROR SUMMARY: (\d+) error", text)
                entry["errors"] = int(match.group(1)) if match else None
            else:
                match = re.search(
                    r"RACECHECK SUMMARY: (\d+) hazards? displayed \((\d+) errors?, (\d+) warnings?\)",
                    text,
                )
                for index, key in enumerate(("hazards", "errors", "warnings"), 1):
                    entry[key] = int(match.group(index)) if match else None
                entry["kernels"] = sorted(set(re.findall(r"access at void ([\w:]+)", text)))
            result[f"{group}_{tool}"] = entry
    return result


def check_profiles(directory: Path) -> list[str]:
    """Every expected export must hold kernel rows with numeric counters in base units."""
    problems = []
    for name, width in NCU_CASES:
        for impl in SPMM_GPU_NAMES:
            stem = f"{name}_w{width}_{impl}"
            path = directory / f"{stem}.csv"
            if not path.is_file():
                problems.append(f"ncu {stem}: missing")
                continue
            lines = [line for line in read(path).splitlines() if line and not line.startswith("==")]
            records = list(csv.reader(lines))
            if len(records) < 3 or any(len(row) != len(records[0]) for row in records):
                problems.append(f"ncu {stem}: incomplete export")
                continue
            units = dict(zip(records[0], records[1]))
            rows = [dict(zip(records[0], row)) for row in records[2:]]
            if units.get("gpu__time_duration.sum") != "ns" or units.get("dram__bytes_read.sum") != "byte":
                problems.append(f"ncu {stem}: not in base units")
            try:
                for row in rows:
                    for metric in NCU_REQUIRED:
                        float(row[metric].replace(",", ""))
            except (KeyError, ValueError):
                problems.append(f"ncu {stem}: required counter missing")
            kernel = NCU_KERNEL.get(impl, "spmm_tiled_columns_kernel")
            if impl != "cusparse" and not all(kernel in row["Kernel Name"] for row in rows):
                problems.append(f"ncu {stem}: unexpected kernel")
    return problems


def verify(source: Path, label: str, commit: str) -> tuple[list[str], dict]:
    v = Verifier()
    gpu, capability = GPUS[label]
    environment = read(source / "environment.txt")
    fields = dict(re.findall(r"^(\w+)=(.*)$", environment, re.MULTILINE))
    v.check(fields.get("git_commit") == commit, f"commit is {fields.get('git_commit')}")
    v.check(fields.get("git_status") == "0", "worktree was not clean")
    v.check(fields.get("gpu_label") == label, "GPU label mismatch")
    device = re.search(rf"^{re.escape(gpu)}, {re.escape(capability)}, ([\d.]+),", environment, re.M)
    v.check(device is not None, f"environment.txt does not name {gpu}")
    cuda = re.search(r"release [\d.]+, V([\d.]+)", environment)
    v.check(cuda is not None, "CUDA compiler version missing")

    status = dict(re.findall(r"^(\w+)_exit=(\S+)$", read(source / "status.txt"), re.M))
    for step in STEPS:
        v.check(status.get(step) == "0", f"step {step} exit is {status.get(step)}")

    tests = {}
    for name in TESTS:
        match = re.search(r"(\d+) checks, (\d+) failures\s*$", read(source / f"{name}.log"))
        tests[name] = {"checks": int(match.group(1)), "failures": int(match.group(2))} if match else None
        v.check(match is not None and match.group(2) == "0", f"{name} did not pass")

    sanitizer = sanitizer_summary(source / "sanitizer_spmm")
    for tool in ("memcheck", "racecheck"):
        entry = sanitizer[f"custom_{tool}"]
        v.check(entry["exit_code"] == 0 and entry["errors"] == 0, f"custom {tool} is not clean")
        v.check(sanitizer[f"cusparse_{tool}"]["errors"] is not None, f"cuSPARSE {tool} log incomplete")
    v.check(sanitizer["custom_racecheck"].get("warnings") == 0, "custom racecheck has warnings")

    manifest = json.loads(read(ROOT / "data/matrices/suitesparse_manifest.json"))
    expected_sha = {entry["name"]: entry["sha256_mtx"] for entry in manifest["matrices"]}
    recorded = {
        Path(name).stem: digest
        for digest, name in re.findall(r"^([0-9a-f]{64})\s+(\S+)$", read(source / "matrix_sha256.txt"), re.M)
    }
    for name, digest in expected_sha.items():
        v.check(recorded.get(name) == digest, f"matrix checksum mismatch: {name}")

    fingerprints: dict[str, set[str]] = {}
    counts = {"spmv_rows": 0, "spmm_rows": 0}
    cases = set(expected_sha) | {"poisson512"}
    for operation in ("spmv", "spmm"):
        text = read(source / operation / "run_manifest.json")
        if not text:
            v.check(False, f"{operation} manifest missing")
            continue
        run = json.loads(text)
        v.check(run["git_commit"] == commit and run["git_worktree"] == "clean", f"{operation} source")
        seen = {(case["run_id"], case["id"]) for case in run["cases"]}
        v.check(len({r for r, _ in seen}) == 3 and len(seen) == 3 * len(cases), f"{operation} case count")
        for run_id, name in sorted(seen):
            stem = source / operation / run_id / f"{name}.csv"
            rows = rows_of(stem)
            where = f"{operation} {run_id} {name}"
            v.check(all(row["correctness_passed"] == "1" for row in rows), f"{where}: failed result")
            counts[f"{operation}_rows"] += len(rows)
            if operation == "spmv":
                present = {(row["implementation"].split(":")[0], row["precision"]) for row in rows}
                expected = {(impl, p) for impl in SPMV_NAMES for p in ("fp32", "fp64")}
                v.check(present == expected, f"{where}: rows missing")
                metas = [json.loads(read(Path(f"{stem}.meta.json")) or "{}")]
                for precision in ("fp32", "fp64"):
                    fingerprints.setdefault(f"{name}/{precision}", set()).add(
                        str(metas[0].get(f"csr_fingerprint_{precision}")))
            else:
                present = {
                    (r["implementation"], r["precision"], int(r["width"]), r["timing_scope"]) for r in rows
                }
                expected = {
                    (impl, p, width, scope)
                    for p in ("fp32", "fp64") for width in (8, 32, 128)
                    for impl in SPMM_GPU_NAMES
                    for scope in GPU_SCOPES
                } | {("cpu_openmp", p, w, "cpu_compute") for p in ("fp32", "fp64") for w in (8, 32, 128)}
                v.check(present == expected, f"{where}: rows missing")
                v.check(all(r["git_commit"] == commit and r["git_worktree"] == "clean" for r in rows),
                        f"{where}: row provenance")
                metas = [
                    json.loads(line)
                    for path in sorted(stem.parent.glob(f"{name}.csv.*.meta.jsonl"))
                    for line in read(path).splitlines()
                ]
                v.check(len(metas) == 42, f"{where}: {len(metas)} metadata records")
                for meta in metas:
                    fingerprints.setdefault(f"{name}/{meta['precision']}", set()).add(meta["csr_fingerprint"])
            for meta in metas:
                v.check(meta.get("git_commit") == commit and meta.get("git_worktree") == "clean",
                        f"{where}: metadata source")
                v.check(meta.get("gpu") == gpu, f"{where}: metadata GPU is {meta.get('gpu')}")
                if name in expected_sha:
                    v.check(meta.get("matrix_file_sha256") == expected_sha[name], f"{where}: matrix SHA-256")
    for key, values in fingerprints.items():
        v.check(len(values) == 1, f"{key}: inconsistent CSR fingerprints")

    v.problems.extend(check_profiles(source / "ncu"))
    provenance = {
        "gpu_label": label,
        "gpu": gpu,
        "compute_capability": capability,
        "driver": device.group(1) if device else None,
        "cuda_compiler": cuda.group(1) if cuda else None,
        "slurm_job_id": fields.get("job_id"),
        "started_utc": fields.get("timestamp_utc"),
        "measured_commit": fields.get("git_commit"),
        "worktree": "clean" if fields.get("git_status") == "0" else "dirty",
        "step_exit_codes": status,
        "tests": tests,
        "sanitizer": sanitizer,
        "result_rows": counts,
        "nsight_profiles": len(list((source / "ncu").glob("*_w*.csv"))),
        "matrix_sha256": {name: recorded.get(name) for name in sorted(expected_sha)},
        "csr_fingerprints": {key: sorted(values)[0] for key, values in sorted(fingerprints.items())},
    }
    return v.problems, provenance


def archive(source: Path, destination: Path, provenance: dict) -> None:
    if destination.exists():
        raise SystemExit(f"refusing to overwrite {destination}")
    destination.mkdir(parents=True)
    hashes, rewritten, metadata = {}, [], []
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        relative = path.relative_to(source)
        data = path.read_bytes()
        hashes[relative.as_posix()] = hashlib.sha256(data).hexdigest()
        text = data.decode("utf-8", errors="surrogateescape")
        clean = text
        for pattern, replacement in PATHS:
            clean = pattern.sub(replacement.replace("\\", r"\\"), clean)
        if clean != text:
            rewritten.append(relative.as_posix())
        if relative.name.endswith(".meta.jsonl"):
            metadata.append(clean)
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(clean.encode("utf-8", errors="surrogateescape"))
    # The SpMM metadata is one record per measurement; mtime=0 keeps the file reproducible.
    (destination / "spmm_meta.jsonl.gz").write_bytes(gzip.compress("".join(metadata).encode(), mtime=0))
    provenance["archive"] = {
        "path_substitutions": ["home directory -> $HOME", "node-local work directory -> $WORK_DIR"],
        "rewritten_files": rewritten,
        "merged_files": "spmm/*/*.meta.jsonl -> spmm_meta.jsonl.gz",
        "original_sha256": hashes,
    }
    (destination / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gpu-label", choices=sorted(GPUS), required=True)
    parser.add_argument("--commit", required=True, help="Full SHA that must have been measured")
    parser.add_argument("--archive", type=Path, help="Destination; omit to verify only")
    args = parser.parse_args()
    problems, provenance = verify(args.input, args.gpu_label, args.commit)
    print(json.dumps({k: v for k, v in provenance.items()
                      if k not in ("matrix_sha256", "csr_fingerprints")}, indent=2))
    if problems:
        print(f"{len(problems)} problems:", *problems[:40], sep="\n  ")
        return 1
    print("verified")
    if args.archive:
        archive(args.input, args.archive, provenance)
        print(f"archived to {args.archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
