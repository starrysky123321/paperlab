"""Offline positive and negative input-validation tests for eval/real_pilot."""

from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path
import shutil
import struct
import sys

from pydantic import ValidationError
import pytest

PILOT_DIR = Path(__file__).resolve().parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

from module_agent.experiments.domain import ExperimentBudget  # noqa: E402
from module_agent.experiments.mnist import build_m5_plan  # noqa: E402
from module_agent.experiments.recipe import (  # noqa: E402
    COMMIT,
    DATA,
    PATCHED_DATASET,
    SOURCES,
)
from module_agent.experiments.workspace import ExperimentWorkspace  # noqa: E402
from pilot_verify import (  # noqa: E402
    DEFAULT_CACHE,
    build_offline_nongpu_docker_command,
    stage_verified_private_copy,
    verify_cache_directory,
)


def _valid_image_ref() -> str:
    return "sha256:" + ("a" * 64)


def _valid_budget() -> ExperimentBudget:
    return ExperimentBudget(
        cpu_limit=2,
        memory_mb=4096,
        timeout_seconds=600,
        gpu_uuid="GPU-11111111-2222-3333-4444-555555555555",
    )


def _make_fake_idx_pair(count: int, image: bool) -> bytes:
    if image:
        header = struct.pack(">IIII", 2051, count, 28, 28)
        return header + bytes(count * 28 * 28)
    header = struct.pack(">II", 2049, count)
    return header + bytes(count)


def test_real_cache_positive_verification_when_present(tmp_path: Path) -> None:
    if not DEFAULT_CACHE.is_dir():
        pytest.skip("Local reviewed-m5-v1 cache is not present on this host")

    result = verify_cache_directory(DEFAULT_CACHE)
    assert result["all_verified"] is True
    assert result["commit"] == COMMIT
    assert len(result["original_sources"]) == 8
    assert len(result["patched_sources"]) == 8
    assert len(result["mnist_gzip"]) == 4
    assert len(result["mnist_extracted"]) == 4

    staged = stage_verified_private_copy(DEFAULT_CACHE, tmp_path / "private-ws")
    assert staged["staged_source_fingerprint"] == result["source_fingerprint"]
    assert staged["staged_dataset_fingerprint"] == result["dataset_fingerprint"]


def test_verify_cache_rejects_missing_or_symlinked_cache(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    with pytest.raises(ValueError, match="Cache directory must be a real directory"):
        verify_cache_directory(missing)

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    os.symlink(real_dir, link_dir)
    with pytest.raises(ValueError, match="Cache directory must be a real directory"):
        verify_cache_directory(link_dir)


def test_verify_cache_rejects_tampered_source_file(tmp_path: Path) -> None:
    if not DEFAULT_CACHE.is_dir():
        pytest.skip("Local reviewed-m5-v1 cache is not present on this host")

    bad_cache = tmp_path / "tampered-cache"
    shutil.copytree(DEFAULT_CACHE, bad_cache)
    train_file = bad_cache / "downloads" / "code" / "train.py"
    train_file.write_bytes(train_file.read_bytes() + b"\n# tampered\n")

    with pytest.raises(ValueError, match="Original source SHA256 mismatch"):
        verify_cache_directory(bad_cache)


def test_verify_cache_rejects_unpatched_np_int_in_source(tmp_path: Path) -> None:
    if not DEFAULT_CACHE.is_dir():
        pytest.skip("Local reviewed-m5-v1 cache is not present on this host")

    bad_cache = tmp_path / "unpatched-cache"
    shutil.copytree(DEFAULT_CACHE, bad_cache)
    # Overwrite patched source/code/datasets.py with original unpatched np.int version.
    shutil.copy2(
        bad_cache / "downloads" / "code" / "datasets.py",
        bad_cache / "source" / "code" / "datasets.py",
    )

    with pytest.raises(ValueError, match="verify_curated_sources"):
        verify_cache_directory(bad_cache)


def test_verify_cache_rejects_corrupted_extracted_idx(tmp_path: Path) -> None:
    if not DEFAULT_CACHE.is_dir():
        pytest.skip("Local reviewed-m5-v1 cache is not present on this host")

    bad_cache = tmp_path / "corrupt-idx"
    shutil.copytree(DEFAULT_CACHE, bad_cache)
    labels_path = bad_cache / "data" / "MNIST" / "raw" / "t10k-labels-idx1-ubyte"
    raw = bytearray(labels_path.read_bytes())
    raw[-1] = (raw[-1] + 1) % 10
    labels_path.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="Extracted IDX file differs from gzip decompression"):
        verify_cache_directory(bad_cache)


def test_verify_cache_rejects_corrupted_gzip_digest(tmp_path: Path) -> None:
    if not DEFAULT_CACHE.is_dir():
        pytest.skip("Local reviewed-m5-v1 cache is not present on this host")

    bad_cache = tmp_path / "corrupt-gz"
    shutil.copytree(DEFAULT_CACHE, bad_cache)
    gz_path = bad_cache / "downloads" / "t10k-labels-idx1-ubyte.gz"
    gz_path.write_bytes(gzip.compress(_make_fake_idx_pair(10000, image=False)))

    with pytest.raises(ValueError, match="MNIST gzip SHA256 mismatch"):
        verify_cache_directory(bad_cache)


def test_production_plan_and_budget_enforce_security_and_gpu_gates(
    tmp_path: Path,
) -> None:
    # 1. Missing or malformed gpu_uuid is rejected by ExperimentBudget (never bypassed).
    with pytest.raises(ValidationError):
        ExperimentBudget(cpu_limit=2, memory_mb=4096, timeout_seconds=600, gpu_uuid="")
    with pytest.raises(ValidationError):
        ExperimentBudget(
            cpu_limit=2, memory_mb=4096, timeout_seconds=600, gpu_uuid="cpu-only"
        )

    # 2. build_m5_plan rejects unpatched source containing np.int without importing repo code.
    ws_root = tmp_path / "ws"
    repo_dir = ws_root / "source"
    data_dir = ws_root / "data"
    (repo_dir / "code" / "models").mkdir(parents=True)
    for rel in SOURCES:
        content = b"import numpy as np\nx = ys.astype(np.int)\n" if rel == "code/datasets.py" else b"x = 1\n"
        (repo_dir / rel).write_bytes(content)
    (data_dir / "MNIST" / "raw").mkdir(parents=True)
    for name, (count, is_img) in (
        ("train-images-idx3-ubyte", (60000, True)),
        ("train-labels-idx1-ubyte", (60000, False)),
        ("t10k-images-idx3-ubyte", (10000, True)),
        ("t10k-labels-idx1-ubyte", (10000, False)),
    ):
        (data_dir / "MNIST" / "raw" / name).write_bytes(_make_fake_idx_pair(count, is_img))

    ws = ExperimentWorkspace(ws_root)
    with pytest.raises(ValueError, match="reviewed author commit"):
        build_m5_plan(
            ws,
            repository=repo_dir,
            dataset=data_dir,
            image=_valid_image_ref(),
            budget=_valid_budget(),
            patch_note="test",
        )


def test_offline_nongpu_docker_command_enforces_hardening_constraints(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repository"
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    cmd = build_offline_nongpu_docker_command(
        image=_valid_image_ref(),
        repository_dir=repo,
        data_dir=data,
        outputs_dir=outputs,
        argv=["python", "-u", "train.py"],
        container_name="test-container",
    )

    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert "--read-only" in cmd
    assert "--cap-drop" in cmd and cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert "--security-opt" in cmd and "no-new-privileges" in cmd
    assert "--pull" in cmd and cmd[cmd.index("--pull") + 1] == "never"
    assert "--cpus" in cmd and cmd[cmd.index("--cpus") + 1] == "2"
    assert "--memory" in cmd and cmd[cmd.index("--memory") + 1] == "4096m"
    assert "--pids-limit" in cmd and int(cmd[cmd.index("--pids-limit") + 1]) <= 256
    assert "--gpus" not in cmd
    assert "--privileged" not in cmd
    assert not any("docker.sock" in token for token in cmd)
    assert f"type=bind,source={repo},target=/workspace/repository,readonly" in cmd
    assert f"type=bind,source={data},target=/workspace/repository/data,readonly" in cmd
    assert f"type=bind,source={outputs},target=/workspace/repository/logs" in cmd

    # Verify recipe constants themselves stay unchanged.
    assert len(SOURCES) == 8
    assert len(DATA) == 4
    assert len(PATCHED_DATASET) == 64 and hashlib.sha256(b"").hexdigest() != PATCHED_DATASET


def test_staging_preserves_previous_run(tmp_path, monkeypatch):
    monkeypatch.setattr("pilot_verify.verify_cache_directory", lambda _: {})
    saved = tmp_path / "previous.log"
    saved.write_text("keep")
    with pytest.raises(FileExistsError):
        stage_verified_private_copy(DEFAULT_CACHE, tmp_path)
    assert saved.read_text() == "keep"
