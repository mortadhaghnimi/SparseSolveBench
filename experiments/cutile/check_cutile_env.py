#!/usr/bin/env python3
"""Report cuTile package, driver, and GPU support without claiming execution."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys


def gpu_info() -> dict[str, str]:
    if shutil.which("nvidia-smi") is None:
        return {"available": "false", "reason": "nvidia-smi not found"}
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,driver_version",
            "--format=csv,noheader",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return {"available": "false", "reason": completed.stderr.strip()}
    name, compute_cap, driver = [part.strip() for part in completed.stdout.split(",")]
    return {
        "available": "true",
        "name": name,
        "compute_capability": compute_cap,
        "driver_version": driver,
    }


def main() -> int:
    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "gpu": gpu_info(),
        "cuda_tile_imported": False,
        "cupy_imported": False,
    }
    try:
        import cuda.tile as ct

        report["cuda_tile_imported"] = True
        report["cuda_tile_version"] = getattr(ct, "__version__", "unknown")
    except ImportError as exc:
        report["cuda_tile_error"] = str(exc)
    try:
        import cupy as cp

        report["cupy_imported"] = True
        report["cupy_version"] = cp.__version__
        report["cupy_device_count"] = int(cp.cuda.runtime.getDeviceCount())
    except ImportError as exc:
        report["cupy_error"] = str(exc)
    print(json.dumps(report, indent=2))
    gpu = report["gpu"]
    assert isinstance(gpu, dict)
    if not report["cuda_tile_imported"] or not report["cupy_imported"]:
        return 77
    if gpu.get("available") != "true":
        return 77
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
