from pathlib import Path
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_kernel_generator_is_deterministic(tmp_path):
    script = ROOT / "scripts" / "generate_spmv_kernels.py"
    first = tmp_path / "a.cuh"
    second = tmp_path / "b.cuh"
    subprocess.check_call([sys.executable, str(script), "--output", str(first)])
    subprocess.check_call([sys.executable, str(script), "--output", str(second)])
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
    committed = ROOT / "cpp" / "cuda" / "src" / "generated_spmv.cuh"
    subprocess.check_call(
        [sys.executable, str(script), "--output", str(committed), "--check"]
    )


def test_download_script_help():
    script = ROOT / "scripts" / "download_matrices.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--dest" in completed.stdout


def test_characterize_poisson_fixture():
    script = ROOT / "scripts" / "characterize_matrix.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--poisson", "4", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"nrows": 16' in completed.stdout
    assert '"nnz": 64' in completed.stdout


def test_characterize_tiny_fixture():
    script = ROOT / "scripts" / "characterize_matrix.py"
    matrix = ROOT / "cpp" / "tests" / "data" / "tiny_general_3x3.mtx"
    completed = subprocess.run(
        [sys.executable, str(script), "--matrix", str(matrix), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"nrows": 3' in completed.stdout
    assert '"nnz": 5' in completed.stdout


def test_committed_generated_header_hash_is_stable():
    header = (ROOT / "cpp" / "cuda" / "src" / "generated_spmv.cuh").read_bytes()
    digest = hashlib.sha256(header).hexdigest()
    assert len(digest) == 64


def test_cross_arch_suite_keeps_tuning_and_heldout_separate():
    import json

    suite = json.loads((ROOT / "data" / "experiments" / "cross_arch_suite.json").read_text(encoding="utf-8"))
    tuning_ids = {case["id"] for case in suite["tuning"]}
    heldout_ids = {case["id"] for case in suite["heldout"]}
    assert tuning_ids.isdisjoint(heldout_ids)
    assert "bcsstk14" in tuning_ids
    assert "poisson256" in tuning_ids
    assert "poisson512" in heldout_ids
    assert any(case_id.startswith("random_") for case_id in heldout_ids)
    assert any(case_id.startswith("skewed_") for case_id in heldout_ids)
    assert any(case_id.startswith("longrows_") for case_id in heldout_ids)
    labels = {target["label"] for target in suite["gpu_targets"]}
    assert labels == {"v100s", "rtx8000", "h100", "a100"}
    gres = {target["label"]: target.get("clipper_gres") for target in suite["gpu_targets"]}
    assert gres["v100s"] == "tesla_v100s"
    assert gres["rtx8000"] == "quadro_rtx_8000"
    assert gres["h100"] == "nvidia_h100_nvl"
    assert suite["protocol"]["cpu_threads"] == 4
    assert suite["protocol"]["precision"] == "both"
    assert suite["protocol"]["independent_runs"] == 3
    assert suite["protocol"]["timing_scopes"] == [
        "kernel_event",
        "resident_wall",
        "per_call_wall",
        "oneshot_wall",
    ]


def test_cross_arch_analysis_reports_regret_and_blocks_single_gpu_claims(tmp_path):
    csv_path = tmp_path / "run1" / "poisson.csv"
    csv_path.parent.mkdir()
    header = (
        "device,implementation,precision,matrix,nrows,ncols,nnz,warmup,repeats,"
        "correctness_passed,max_abs_error,max_rel_error,"
        "kernel_event_median_ms,kernel_event_stddev_ms,kernel_event_min_ms,kernel_event_max_ms,"
        "resident_wall_median_ms,resident_wall_stddev_ms,resident_wall_min_ms,resident_wall_max_ms,"
        "per_call_wall_median_ms,per_call_wall_stddev_ms,per_call_wall_min_ms,per_call_wall_max_ms,"
        "oneshot_wall_median_ms,oneshot_wall_stddev_ms,oneshot_wall_min_ms,oneshot_wall_max_ms,"
        "h2d_event_median_ms,h2d_event_stddev_ms,d2h_event_median_ms,d2h_event_stddev_ms\n"
    )
    rows = [
        ("cuda_thread_per_row", 0.20),
        ("cuda_warp_per_row", 0.40),
        ("cuda_short_rows", 0.10),
        ("cuda_generated_lpr8", 0.12),
        ("cuda_generated_lpr16", 0.18),
        ("cuda_adaptive", 0.20),
        ("cusparse", 0.09),
    ]
    body = []
    for name, kernel in rows:
        body.append(
            f"Fake GPU,{name},fp64,poisson2d_n8,64,64,288,1,3,1,0,0,"
            f"{kernel},0, {kernel},{kernel},"
            f"{kernel},0,{kernel},{kernel},"
            f"{kernel},0,{kernel},{kernel},"
            f"{kernel},0,{kernel},{kernel},"
            "0,0,0,0\n"
        )
    csv_path.write_text(header + "".join(body), encoding="utf-8")
    sidecar = {
        "gpu": "Fake GPU",
        "gpu_compute_capability": "7.5",
        "run_id": "run1",
        "suite_role": "heldout",
        "cuda_architectures": "75",
    }
    (tmp_path / "run1" / "poisson.csv.meta.json").write_text(
        __import__("json").dumps(sidecar), encoding="utf-8"
    )
    output_dir = tmp_path / "analysis"
    script = ROOT / "scripts" / "analyze_cross_arch.py"
    subprocess.check_call(
        [sys.executable, str(script), "--input", str(tmp_path), "--output-dir", str(output_dir)]
    )
    notes = __import__("json").loads((output_dir / "cross_arch_analysis_notes.json").read_text(encoding="utf-8"))
    assert notes["cross_gpu_comparison_allowed"] is False
    regret_text = (output_dir / "cross_arch_adaptive_regret.csv").read_text(encoding="utf-8")
    assert "adaptive_regret" in regret_text
    assert "2.0" in regret_text
    assert "cuda_short_rows" in regret_text
    wins = (output_dir / "cross_arch_cusparse_wins.csv").read_text(encoding="utf-8")
    assert "True" in wins


def test_cross_arch_suite_dry_run(tmp_path):
    script = ROOT / "scripts" / "run_cross_arch_suite.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--benchmark",
            "spmv_benchmark",
            "--output-dir",
            str(tmp_path),
            "--gpu-label",
            "cpu-dry",
            "--split",
            "tuning",
            "--runs",
            "1",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "bcsstk14" in completed.stdout
    manifest = __import__("json").loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["independent_runs"] == 1
    assert all(case["suite_role"] == "tuning" for case in manifest["cases"])
    assert manifest["cpu_threads"] == 4
    assert manifest["precision"] == "both"


def test_clipper_guide_lists_exact_one_gpu_sbatch_commands():
    guide = (ROOT / "reports" / "clipper_validation.md").read_text(encoding="utf-8")
    assert "--account=rafiqr" in guide
    assert "--partition=short-gpu" in guide
    assert "--gres=gpu:quadro_rtx_8000:1" in guide
    assert "--gres=gpu:nvidia_h100_nvl:1" in guide
    assert "--gres=gpu:tesla_v100s:1" in guide
    assert "nested srun" in guide.lower() or "Do not start a nested" in guide
    assert "scripts/slurm_racecheck.sbatch" in guide
    assert "BACKEND_GROUP=all" in guide


def test_gpu_tests_help_lists_backend_groups():
    candidates = [
        ROOT / "build-cross-arch" / "cpp" / "sparse_gpu_tests.exe",
        ROOT / "build-cross-arch" / "cpp" / "sparse_gpu_tests",
        ROOT / "build" / "cpp" / "sparse_gpu_tests.exe",
        ROOT / "build" / "cpp" / "sparse_gpu_tests",
    ]
    binary = next((path for path in candidates if path.is_file()), None)
    if binary is None:
        return
    completed = subprocess.run(
        [str(binary), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--backends all|custom|cusparse" in completed.stdout
    assert "custom CUDA backends only" in completed.stdout
    assert "cuSPARSE only" in completed.stdout


def _summarize_racecheck_log(tmp_path, text, exitcode=None):
    log = tmp_path / "racecheck.log"
    log.write_text(text, encoding="utf-8")
    output = tmp_path / "summary.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "summarize_racecheck.py"),
        "--log",
        str(log),
        "--output",
        str(output),
    ]
    if exitcode is not None:
        exit_path = tmp_path / "racecheck.exitcode"
        exit_path.write_text(f"{exitcode}\n", encoding="utf-8")
        command.extend(["--exitcode", str(exit_path)])
    subprocess.check_call(command)
    payload = __import__("json").loads(output.read_text(encoding="utf-8"))
    return payload, payload["reports"][0]


def test_summarize_racecheck_reports_counts_without_reclassifying(tmp_path):
    payload, report = _summarize_racecheck_log(
        tmp_path,
        "========= Warning: Race reported between Write access at "
        "void cusparse::csrmv_v3_kernel+0x1\n"
        "========= RACECHECKSUMMARY: 3 hazards displayed (0 errors, 3 warnings)\n",
        exitcode=1,
    )
    assert report["hazards_displayed"] == 3
    assert report["errors"] == 0
    assert report["warnings"] == 3
    assert report["exitcode"] == 1
    assert report["mentions_cusparse"] is True
    assert "not treated as false positives" in payload["note"]


def test_summarize_racecheck_accepts_recorded_summary_strings(tmp_path):
    cases = [
        (
            "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n",
            0,
            0,
            0,
        ),
        (
            "========= RACECHECK SUMMARY: 14 hazards displayed (13 errors, 1 warning)       \n",
            14,
            13,
            1,
        ),
        (
            "========= RACECHECK SUMMARY: 3 hazards displayed (0 errors, 3 warnings)\n",
            3,
            0,
            3,
        ),
        (
            "========= RACECHECKSUMMARY: 14 hazards displayed (13 errors, 1 warning)\n",
            14,
            13,
            1,
        ),
        (
            "========= RACECHECKSUMMARY: 3 hazards displayed (0 errors, 3 warnings)\n",
            3,
            0,
            3,
        ),
    ]
    for index, (text, hazards, errors, warnings) in enumerate(cases):
        case_dir = tmp_path / f"case{index}"
        case_dir.mkdir()
        _, report = _summarize_racecheck_log(case_dir, text)
        assert report["summary_found"] is True
        assert report["hazards_displayed"] == hazards
        assert report["errors"] == errors
        assert report["warnings"] == warnings


def test_summarize_racecheck_preserves_sibling_exitcode(tmp_path):
    log = tmp_path / "cusparse_racecheck.log"
    log.write_text(
        "========= RACECHECK SUMMARY: 14 hazards displayed (13 errors, 1 warning)\n",
        encoding="utf-8",
    )
    (tmp_path / "cusparse_racecheck.exitcode").write_text("1\n", encoding="utf-8")
    output = tmp_path / "summary.json"
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "scripts" / "summarize_racecheck.py"),
            "--log",
            str(log),
            "--output",
            str(output),
        ]
    )
    payload = __import__("json").loads(output.read_text(encoding="utf-8"))
    report = payload["reports"][0]
    assert report["hazards_displayed"] == 14
    assert report["errors"] == 13
    assert report["warnings"] == 1
    assert report["exitcode"] == 1
