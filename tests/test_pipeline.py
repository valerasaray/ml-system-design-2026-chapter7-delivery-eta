import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_quick_pipeline_runs_from_a_clean_copy(tmp_path):
    root = Path.cwd()
    if not (root / "configs" / "delivery.json").exists():
        pytest.skip("run pytest from the repository root")
    target = tmp_path / "clean"
    shutil.copytree(
        root,
        target,
        ignore=shutil.ignore_patterns(
            "orders.csv",
            "load_events.csv",
            "checksums.json",
            "artifacts",
            "reports",
            "quick",
            ".git",
            "__pycache__",
            ".mimosa",
            ".pytest_cache",
            ".ruff_cache",
        ),
    )
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    completed = subprocess.run(
        [sys.executable, "-m", "src.pipeline", "--quick"],
        cwd=target,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result = json.loads((target / "quick" / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert result["data_checksums"]["match"] is True
    assert result["release"]["healthy"]["outcome"] == "promoted"
    assert result["release"]["errors"]["outcome"] == "rolled_back"
    assert result["release"]["artifact_set_after_rollback"]["compatible"] is True
    assert result["retraining"]["decision"] in ("promote", "keep_current")
    for name in (
        "metrics.json",
        "tables.md",
        "benchmark.json",
        "benchmark_raw.csv",
        "release_healthy.jsonl",
        "release_errors.jsonl",
        "release_latency.jsonl",
    ):
        assert (target / "quick" / "reports" / name).exists()
    assert (target / "quick" / "artifacts" / "manifest.json").exists()
