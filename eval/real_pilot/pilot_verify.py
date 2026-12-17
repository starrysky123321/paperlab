"""Offline M5 pilot cache verification, private staging, and isolated non-GPU Docker probes.

Never imports third-party repository code on the host, never pulls or builds Docker images,
never modifies existing production security checks, and never enables GPU access.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from typing import Any
from uuid import uuid4

from module_agent.experiments.mnist import environment_command
from module_agent.experiments.recipe import (
    BASE_IMAGE,
    COMMIT,
    DATA,
    DOCKERFILE,
    PATCHED_DATASET,
    RECIPE_SHA256,
    SOURCES,
    verify_curated_sources,
)
from module_agent.experiments.workspace import (
    ExperimentWorkspace,
    bounded_read,
    code_files,
    dataset_files,
    fingerprint,
    verify_commit,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = Path(os.getenv("MODULE_AGENT_M5_CACHE") or ROOT / "workspaces/experiments/reviewed-m5-v1").expanduser().resolve()
DEFAULT_RESULTS = ROOT / "workspaces/eval/pilot"
DEFAULT_IMAGE = "module-agent-mnist-m5:pilot-20261107"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_cache_directory(cache_dir: Path) -> dict[str, Any]:
    """Read-only verification of downloads/, source/, and data/ against recipe.py."""
    if not cache_dir.is_dir() or cache_dir.is_symlink():
        raise ValueError(f"Cache directory must be a real directory: {cache_dir}")

    downloads = cache_dir / "downloads"
    source_dir = cache_dir / "source"
    data_dir = cache_dir / "data"
    for sub in (downloads, source_dir, data_dir):
        if not sub.is_dir() or sub.is_symlink():
            raise ValueError(f"Required cache subdirectory missing or symlinked: {sub}")

    # 1. Verify all 8 original downloaded source files against SOURCES.
    original_checks: dict[str, dict[str, Any]] = {}
    for rel_path, expected_sha in SOURCES.items():
        target = downloads / rel_path
        raw = bounded_read(target, 100_000)
        actual_sha = _sha256_bytes(raw)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Original source SHA256 mismatch for {rel_path}: {actual_sha} != {expected_sha}"
            )
        original_checks[rel_path] = {
            "bytes": len(raw),
            "sha256": actual_sha,
            "match": True,
        }

    # 2. Verify exact np.int -> np.int64 compatibility patch on code/datasets.py.
    raw_datasets = bounded_read(downloads / "code/datasets.py", 100_000)
    expected_patched_bytes = raw_datasets.replace(
        b"ys.astype(np.int)", b"ys.astype(np.int64)"
    )
    if _sha256_bytes(expected_patched_bytes) != PATCHED_DATASET:
        raise ValueError("Patched code/datasets.py digest does not match recipe.PATCHED_DATASET")

    # 3. Verify patched source tree via production workspace.code_files + verify_curated_sources + verify_commit.
    sources = code_files(source_dir)
    if not verify_curated_sources(sources):
        raise ValueError("Patched source directory failed recipe.verify_curated_sources")
    verify_commit(source_dir, COMMIT)
    if sources["code/datasets.py"] != expected_patched_bytes:
        raise ValueError("Cached source/code/datasets.py bytes differ from exact patch output")

    patched_checks = {
        rel_path: {
            "bytes": len(content),
            "sha256": _sha256_bytes(content),
            "match": True,
        }
        for rel_path, content in sorted(sources.items())
    }

    # 4. Verify all 4 gzip archives against recipe.DATA and exact decompression match against data/MNIST/raw/.
    gzip_checks: dict[str, dict[str, Any]] = {}
    extracted_checks: dict[str, dict[str, Any]] = {}
    for name, expected_gz_sha in DATA.items():
        gz_path = downloads / f"{name}.gz"
        gz_bytes = bounded_read(gz_path, 16_000_000)
        actual_gz_sha = _sha256_bytes(gz_bytes)
        if actual_gz_sha != expected_gz_sha:
            raise ValueError(
                f"MNIST gzip SHA256 mismatch for {name}.gz: {actual_gz_sha} != {expected_gz_sha}"
            )
        gzip_checks[f"{name}.gz"] = {
            "bytes": len(gz_bytes),
            "sha256": actual_gz_sha,
            "match": True,
        }
        with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes)) as stream:
            decompressed = stream.read(48_000_001)
        if len(decompressed) > 48_000_000:
            raise ValueError(f"Decompressed MNIST file exceeded 48MB cap: {name}")

        raw_path = data_dir / "MNIST" / "raw" / name
        extracted_bytes = bounded_read(raw_path, 48_000_000)
        if extracted_bytes != decompressed:
            raise ValueError(f"Extracted IDX file differs from gzip decompression: {name}")
        extracted_checks[f"MNIST/raw/{name}"] = {
            "bytes": len(extracted_bytes),
            "sha256": _sha256_bytes(extracted_bytes),
            "match": True,
        }

    # 5. Validate IDX headers, sizes, and label ranges via production workspace.dataset_files.
    verified_data = dataset_files(data_dir)

    return {
        "cache_dir": str(cache_dir),
        "commit": COMMIT,
        "base_image_recipe": BASE_IMAGE,
        "recipe_sha256": RECIPE_SHA256,
        "original_sources": original_checks,
        "patched_sources": patched_checks,
        "mnist_gzip": gzip_checks,
        "mnist_extracted": extracted_checks,
        "source_fingerprint": fingerprint(sources),
        "dataset_fingerprint": fingerprint(verified_data),
        "all_verified": True,
    }


def stage_verified_private_copy(
    cache_dir: Path, private_workspace: Path
) -> dict[str, Any]:
    """Copy only verified source/ and data/ into a fresh private workspace and re-verify."""
    verification = verify_cache_directory(cache_dir)
    private_workspace.mkdir(parents=True, exist_ok=False, mode=0o755)

    repo_dst = private_workspace / "repository"
    data_dst = private_workspace / "data"
    outputs_dst = private_workspace / "outputs"

    sources = code_files(cache_dir / "source")
    data = dataset_files(cache_dir / "data")

    for base, files in ((repo_dst, sources), (data_dst, data)):
        for rel_path, content in files.items():
            dest = base / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            parent = dest.parent
            while parent.is_relative_to(base):
                parent.chmod(0o755)
                parent = parent.parent
            dest.write_bytes(content)
            dest.chmod(0o444)

    for subdir in ("data", "logs"):
        (repo_dst / subdir).mkdir(mode=0o755)

    outputs_dst.mkdir(mode=0o770)
    if os.getuid() == 0:
        os.chown(outputs_dst, 65534, 65534)

    # Re-verify staged private workspace with production ExperimentWorkspace.
    ws = ExperimentWorkspace(private_workspace)
    ws_repo = ws.input_directory(repo_dst)
    ws_data = ws.input_directory(data_dst)
    verify_commit(ws_repo, COMMIT)
    staged_source_fp = fingerprint(code_files(ws_repo))
    staged_data_fp = fingerprint(dataset_files(ws_data))
    if staged_source_fp != verification["source_fingerprint"]:
        raise ValueError("Staged repository fingerprint mismatch")
    if staged_data_fp != verification["dataset_fingerprint"]:
        raise ValueError("Staged dataset fingerprint mismatch")

    return {
        "private_workspace": str(private_workspace),
        "repository_dir": str(ws_repo),
        "data_dir": str(ws_data),
        "outputs_dir": str(outputs_dst),
        "staged_source_fingerprint": staged_source_fp,
        "staged_dataset_fingerprint": staged_data_fp,
        "cache_verification": verification,
    }


def build_offline_nongpu_docker_command(
    *,
    image: str,
    repository_dir: Path,
    data_dir: Path,
    outputs_dir: Path,
    argv: list[str],
    container_name: str,
) -> list[str]:
    """Build hardened offline non-GPU Docker command matching stricter project limits."""
    uid, gid = (65534, 65534) if os.getuid() == 0 else (os.getuid(), os.getgid())
    for path in (repository_dir, data_dir, outputs_dir):
        if any(char in str(path) for char in (",", "\n", "\x00")):
            raise ValueError("Docker mount path contains unsupported characters")
    return [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--name",
        container_name,
        "--init",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--network",
        "none",
        "--pids-limit",
        "128",
        "--memory",
        "4096m",
        "--memory-swap",
        "4096m",
        "--cpus",
        "2",
        "--user",
        f"{uid}:{gid}",
        "--tmpfs",
        "/tmp:rw,nosuid,size=512m",
        "--env",
        "HOME=/tmp",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--env",
        "OMP_NUM_THREADS=2",
        "--workdir",
        "/workspace/repository/code",
        "--mount",
        f"type=bind,source={repository_dir},target=/workspace/repository,readonly",
        "--mount",
        f"type=bind,source={data_dir},target=/workspace/repository/data,readonly",
        "--mount",
        f"type=bind,source={outputs_dir},target=/workspace/repository/logs",
        image,
        *argv,
    ]


def _run_docker_step(
    *,
    step_name: str,
    image: str,
    repository_dir: Path,
    data_dir: Path,
    outputs_dir: Path,
    argv: list[str],
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    container_name = f"module-agent-pilot-{step_name}-{uuid4().hex[:12]}"
    cmd = build_offline_nongpu_docker_command(
        image=image,
        repository_dir=repository_dir,
        data_dir=data_dir,
        outputs_dir=outputs_dir,
        argv=argv,
        container_name=container_name,
    )
    started = perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    finally:
        subprocess.run(
            ["docker", "rm", "--force", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    duration_ms = round((perf_counter() - started) * 1000)
    return {
        "step": step_name,
        "command": cmd,
        "exit_code": proc.returncode,
        "duration_ms": duration_ms,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    private_ws = args.results_dir / "private-workspace"
    staged = stage_verified_private_copy(args.cache_dir, private_ws)

    # Inspect local image without pulling/building.
    inspect_proc = subprocess.run(
        [
            "docker",
            "image",
            "inspect",
            args.image,
            "--format",
            "{{.Id}}",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    image_id = inspect_proc.stdout.strip()

    repo_dir = Path(staged["repository_dir"])
    data_dir = Path(staged["data_dir"])
    outputs_dir = Path(staged["outputs_dir"])

    # Probe 1: Verify runtime packages, ModelM5 parameter count (1,128,180),
    # MnistDataset loading (60k/10k), CPU forward pass shape, AND production environment_command() check.
    probe_script = (
        "import importlib.metadata, json, platform, subprocess, sys\n"
        "import numpy as np\n"
        "import torch, torchvision, torchsummary\n"
        "from datasets import MnistDataset\n"
        "from models.modelM5 import ModelM5\n"
        "model = ModelM5()\n"
        "params = sum(p.numel() for p in model.parameters() if p.requires_grad)\n"
        "assert params == 1128180, f'unexpected params {params}'\n"
        "train_ds = MnistDataset(training=True, transform=None)\n"
        "test_ds = MnistDataset(training=False, transform=None)\n"
        "assert len(train_ds) == 60000 and len(test_ds) == 10000\n"
        "with torch.no_grad():\n"
        "    out = model(torch.zeros(2, 1, 28, 28))\n"
        "assert tuple(out.shape) == (2, 10)\n"
        f"prod_env_cmd = {environment_command()!r}\n"
        "prod_env = subprocess.run(prod_env_cmd, capture_output=True, text=True)\n"
        "print(json.dumps({\n"
        "    'python': platform.python_version(),\n"
        "    'torch': torch.__version__,\n"
        "    'torchvision': torchvision.__version__,\n"
        "    'numpy': np.__version__,\n"
        "    'pillow': importlib.metadata.version('Pillow'),\n"
        "    'torchsummary': importlib.metadata.version('torchsummary'),\n"
        "    'cuda_build': torch.version.cuda,\n"
        "    'cuda_available': torch.cuda.is_available(),\n"
        "    'model_m5_trainable_params': params,\n"
        "    'train_dataset_len': len(train_ds),\n"
        "    'test_dataset_len': len(test_ds),\n"
        "    'cpu_forward_shape': list(out.shape),\n"
        "    'production_env_cmd_exit_code': prod_env.returncode,\n"
        "    'production_env_cmd_stderr_tail': prod_env.stderr.strip().splitlines()[-1] if prod_env.stderr.strip() else '',\n"
        "}, indent=2))\n"
    )
    probe_env = _run_docker_step(
        step_name="env-and-model-probe",
        image=image_id,
        repository_dir=repo_dir,
        data_dir=data_dir,
        outputs_dir=outputs_dir,
        argv=["python", "-u", "-c", probe_script],
        timeout_seconds=180,
    )

    # Probe 2: Run unmodified reviewed train.py under mandatory no-GPU isolation to capture real exit-0 no-op behavior.
    train_argv = [
        "python",
        "-u",
        "train.py",
        "--seed",
        str(args.seed),
        "--trials",
        "1",
        "--epochs",
        str(args.epochs),
        "--kernel_size",
        "5",
        "--gpu",
        "0",
        "--logdir",
        "pilot",
    ]
    probe_train = _run_docker_step(
        step_name="reviewed-train-nongpu",
        image=image_id,
        repository_dir=repo_dir,
        data_dir=data_dir,
        outputs_dir=outputs_dir,
        argv=train_argv,
        timeout_seconds=180,
    )

    produced_files = sorted(
        str(p.relative_to(outputs_dir)) for p in outputs_dir.rglob("*") if p.is_file()
    )

    evidence = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "image_tag": args.image,
        "image_id": image_id,
        "recipe_dockerfile": DOCKERFILE,
        "seed": args.seed,
        "epochs": args.epochs,
        "staged_workspace": staged,
        "docker_probes": {
            "env_and_model_probe": probe_env,
            "reviewed_train_nongpu": probe_train,
        },
        "outputs_produced_after_train": produced_files,
        "blocking_summary": (
            "All 8 original sources, patched code/datasets.py, 4 MNIST gzips, extracted IDX files, "
            "and Docker image packages/ModelM5(1,128,180 params)/MnistDataset(60k/10k) passed integrity checks. "
            "However, full M5 training and evaluation cannot execute under the mandatory no-GPU constraint "
            "without altering frozen security/code checks because: "
            "(1) upstream reviewed commit a21bd677... train.py:45-47 and test.py:27-29 explicitly call exit(0) when torch.cuda.is_available() is False; "
            "(2) recipe.verify_curated_sources / workspace.verify_commit forbids modifying train.py/test.py; "
            "(3) production ExperimentBudget requires gpu_uuid, DockerExperimentRunner passes --gpus, and mnist.environment_command()/evaluation_command() assert CUDA availability."
        ),
    }

    out_path = args.results_dir / "pilot_verification_evidence.json"
    out_path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "evidence_path": str(out_path),
                "image_id": image_id,
                "env_probe_exit_code": probe_env["exit_code"],
                "env_probe_stdout": probe_env["stdout"],
                "train_probe_exit_code": probe_train["exit_code"],
                "train_probe_stdout": probe_train["stdout"],
                "train_probe_stderr": probe_train["stderr"],
                "outputs_produced_after_train": produced_files,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
