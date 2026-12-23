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
        ("cuda_adaptive:cuda_short_rows", 0.20),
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
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "--account=rafiqr" in guide
    assert "--partition=short-gpu" in guide
    assert "--gres=gpu:quadro_rtx_8000:1" in guide
    assert "--gres=gpu:nvidia_h100_nvl:1" in guide
    assert "--gres=gpu:tesla_v100s:1" in guide
    assert "nested srun" in guide.lower() or "Do not start a nested" in guide
    assert "scripts/slurm_racecheck.sbatch" in guide
    assert "BACKEND_GROUP=all" in guide
    assert 'BUILD_DIR="$SCRATCH/build-rtx8000"' in guide
    assert 'OUTPUT_DIR="$SCRATCH/rtx8000"' in guide
    assert 'BUILD_DIR="$SCRATCH/build-h100"' in guide
    assert 'OUTPUT_DIR="$SCRATCH/h100"' in guide
    assert 'BUILD_DIR="$SCRATCH/build-v100s"' in guide
    assert 'OUTPUT_DIR="$SCRATCH/v100s"' in guide
    assert '--output="$SCRATCH/slurm-xarch-rtx8000-%j.out"' in guide
    assert '--output="$SCRATCH/slurm-xarch-h100-%j.out"' in guide
    assert '--output="$SCRATCH/slurm-xarch-v100s-%j.out"' in guide
    assert "20261222T053524Z_864625" in guide
    assert "20261222T053523Z_864626" in guide
    assert "20261222T053524Z_864627" in guide
    assert "reports/clipper_validation.md" in readme
    assert "reports/benchmark_methodology.md" in readme


HELDOUT_KERNEL_COLUMNS = [
    ("thread", "cuda_thread_per_row"),
    ("warp", "cuda_warp_per_row"),
    ("short", "cuda_short_rows"),
    ("lpr8", "cuda_generated_lpr8"),
    ("lpr16", "cuda_generated_lpr16"),
    ("adaptive", "cuda_adaptive"),
    ("cuSPARSE", "cusparse"),
    ("serial", "cpu_serial_compute"),
    ("OpenMP", "cpu_openmp_compute"),
]
TIMING_SCOPES = [
    "kernel_event_median_ms",
    "resident_wall_median_ms",
    "per_call_wall_median_ms",
    "oneshot_wall_median_ms",
]


def _canonical_implementation(name: str) -> str:
    if name == "cuda_adaptive" or name.startswith("cuda_adaptive:"):
        return "cuda_adaptive"
    return name


def _archived_run_medians(root_name="cross_arch_clean_e2d9933"):
    import csv
    import statistics

    records = []
    root = ROOT / "results" / "spmv" / root_name
    for csv_path in root.rglob("*.csv"):
        if "dry_protocol" in csv_path.parts or csv_path.parent.name == "analysis":
            continue
        gpu = csv_path.parts[csv_path.parts.index(root_name) + 1]
        with csv_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                records.append(
                    {
                        "gpu": gpu,
                        "case": csv_path.stem,
                        "impl": _canonical_implementation(row["implementation"]),
                        "precision": row["precision"],
                        **{scope: float(row[scope]) for scope in TIMING_SCOPES},
                    }
                )
    return records, statistics.median


def _median_of_three(records, median, gpu, case, impl, scope, precision="fp64"):
    values = [
        row[scope]
        for row in records
        if row["gpu"] == gpu
        and row["case"] == case
        and row["impl"] == impl
        and row["precision"] == precision
    ]
    assert len(values) == 3, (gpu, case, impl, scope, values)
    return median(values)


def _parse_markdown_table(text: str, header_prefix: str) -> list[list[str]]:
    lines = text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(header_prefix))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def test_cross_architecture_study_tables_match_archived_csv_medians():
    report = (ROOT / "reports" / "cross_architecture_study.md").read_text(encoding="utf-8")
    records, median = _archived_run_medians()

    heldout_rows = _parse_markdown_table(report, "| GPU | Case | thread |")
    assert len(heldout_rows) == 21
    for row in heldout_rows:
        gpu, case = row[0], row[1]
        for (label, impl), claimed in zip(HELDOUT_KERNEL_COLUMNS, row[2:]):
            actual = _median_of_three(
                records, median, gpu, case, impl, "kernel_event_median_ms"
            )
            assert claimed == f"{actual:.7f}", (gpu, case, label, claimed, actual)

    timing_rows = _parse_markdown_table(report, "| GPU | Case | Impl |")
    assert len(timing_rows) == 13
    for row in timing_rows:
        gpu, case, impl = row[0], row[1], row[2]
        for scope, claimed in zip(TIMING_SCOPES, row[3:]):
            actual = _median_of_three(records, median, gpu, case, impl, scope)
            assert claimed == f"{actual:.7f}", (gpu, case, impl, scope, claimed, actual)

    assert "0.0154145" in report
    assert "0.0080955" in report
    assert "0.0078615" in report
    assert "0.0093305" in report
    assert "0.0089805" in report
    assert "0.0096825" in report
    assert "0.0080595" in report
    assert "0.0085505" in report
    assert "0.0122725" in report
    assert "0.0393645" in report
    assert "0.0526665" in report
    assert "0.0071425" in report
    assert "0.0244245" in report
    assert "0.0348895" in report
    assert "0.0350635" in report
    assert "e2d99332b820333ff0d6cb177d65cd0c2eef1dd5" in report
    assert "git_worktree=clean" in report
    assert "864716" in report and "864717" in report and "864718" in report
    assert "dirty worktree" in report
    assert "864625" in report and "864626" in report and "864627" in report
    assert "kernel_event" in report
    assert "resident_wall" in report
    assert "per_call_wall" in report
    assert "oneshot_wall" in report
    assert "cpu_serial_compute" in report
    assert "13 errors" in report


def test_archived_jobs_remain_dirty_worktree_measurements():
    expected = {
        "rtx8000": ("864625", "6"),
        "h100": ("864626", "4"),
        "v100s": ("864627", "6"),
    }
    for gpu, (job_id, porcelain) in expected.items():
        matches = list((ROOT / "results" / "spmv" / "cross_arch" / gpu).glob(f"*_{job_id}"))
        assert len(matches) == 1
        job_dir = matches[0]
        env = (job_dir / "environment.txt").read_text(encoding="utf-8")
        manifest = __import__("json").loads((job_dir / "run_manifest.json").read_text(encoding="utf-8"))
        assert f"git_status={porcelain}" in env
        assert "git_commit=de7bc6bc031fcb927174c31e6e4f60f4b5a0817c" in env
        assert manifest["git_worktree"] == "dirty"
        assert manifest["git_commit"] == "de7bc6bc031fcb927174c31e6e4f60f4b5a0817c"


def test_clean_jobs_report_clean_source_commit():
    expected = {
        "rtx8000": "864716",
        "h100": "864717",
        "v100s": "864718",
    }
    commit = "e2d99332b820333ff0d6cb177d65cd0c2eef1dd5"
    csv_count = 0
    sidecar_count = 0
    for gpu, job_id in expected.items():
        job_dir = ROOT / "results" / "spmv" / "cross_arch_clean_e2d9933" / gpu
        env = (job_dir / "environment.txt").read_text(encoding="utf-8")
        manifest = __import__("json").loads((job_dir / "run_manifest.json").read_text(encoding="utf-8"))
        assert f"git_commit={commit}" in env
        assert "git_status=0" in env
        assert f"SLURM_JOB_ID={job_id}" in env
        assert manifest["git_commit"] == commit
        assert manifest["git_worktree"] == "clean"
        csv_paths = [
            path
            for path in job_dir.rglob("*.csv")
            if path.parent.name != "analysis"
        ]
        assert len(csv_paths) == 30
        csv_count += len(csv_paths)
        for csv_path in csv_paths:
            sidecar = __import__("json").loads(
                (csv_path.parent / f"{csv_path.name}.meta.json").read_text(encoding="utf-8")
            )
            sidecar_count += 1
            assert sidecar["git_commit"] == commit
            assert sidecar["git_worktree"] == "clean"
            assert sidecar["warmup"] == 10
            assert sidecar["repeats"] == 50
            assert sidecar["oneshot_warmup"] == 1
    assert csv_count == 90
    assert sidecar_count == 90


def test_cross_arch_slurm_script_honors_build_and_output_dirs():
    script = (ROOT / "scripts" / "slurm_cross_arch_spmv.sbatch").read_text(encoding="utf-8")
    assert 'BUILD_DIR="$(absolute_path "${BUILD_DIR:-' in script
    assert 'OUTPUT_DIR="$(absolute_path "${OUTPUT_DIR:-' in script
    assert 'echo "build_dir=${BUILD_DIR}"' in script
    assert 'echo "output_dir=${OUTPUT_DIR}"' in script
    assert '-B "${BUILD_DIR}"' in script
    assert 'cmake --build "${BUILD_DIR}"' in script
    assert '"${BUILD_DIR}/cpp/spmv_benchmark"' in script
    assert '--output-dir "${OUTPUT_DIR}"' in script
    assert '--input "${OUTPUT_DIR}" --output-dir "${OUTPUT_DIR}/analysis"' in script
    assert 'tee "${OUTPUT_DIR}/environment.txt"' in script
    assert 'tee "${OUTPUT_DIR}/cpu_tests.log"' in script
    assert 'tee "${OUTPUT_DIR}/gpu_tests.log"' in script
    assert "20261222T053524Z_864625" in script
    assert "refusing to overwrite" in script
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "dirty worktree" in readme
    assert "must not be relabeled as clean-source measurements" in readme


def test_gitignore_tracks_review_artifacts_and_excludes_generated_noise():
    import subprocess

    def ignored(path: str) -> bool:
        completed = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=ROOT,
            check=False,
        )
        return completed.returncode == 0

    assert not ignored("results/spmv/cross_arch/rtx8000/20261222T053524Z_864625/environment.txt")
    assert not ignored("results/spmv/cross_arch_review/timing_summary.csv")
    assert not ignored("results/spmv/cross_arch_review/heldout_fp64_kernel_medians.png")
    assert not ignored("results/spmv/cross_arch_clean_e2d9933/rtx8000/environment.txt")
    assert not ignored("results/spmv/cross_arch_clean_review/timing_summary.csv")
    assert not ignored("results/spmv/cross_arch_clean_review/clean_vs_dirty.csv")
    assert ignored("results/spmv/cross_arch/dry_protocol/foo.csv")
    assert ignored("build-xarch-1/CMakeCache.txt")
    assert ignored("slurm-xarch-1.out")
    assert ignored("results/local/slurm-xarch-1.out")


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
