# Offline Real-Repository Pilot Verification (`eval/real_pilot/`)

This directory contains offline input-integrity verification, hardened non-GPU Docker probe tooling, and positive/negative validation tests for the reviewed MNIST M5 pilot (`ansh941/MnistSimpleCNN`, commit `a21bd677f62fcdee77c82419b898d421682e3fd2`).

By default, the pilot and the multi-file benchmark read the reviewed cache from `workspaces/experiments/reviewed-m5-v1` relative to the repository root. Set `MODULE_AGENT_M5_CACHE` to reuse an existing verified cache. The CPU and GPU pilot write to `workspaces/eval/pilot` by default. These local files are excluded from Git.

## Files

- `pilot_verify.py`:
  1. Verifies `workspaces/experiments/reviewed-m5-v1/` read-only against `module_agent.experiments.recipe` (`SOURCES`, `PATCHED_DATASET`, `DATA`, `COMMIT`) and `module_agent.experiments.workspace` (`code_files`, `dataset_files`, `verify_commit`, `fingerprint`).
  2. Stages ONLY verified `source/` and `data/` copies into a private directory under `workspaces/eval/pilot/private-workspace/`.
  3. Runs hardened offline non-GPU Docker probes against local image `module-agent-mnist-m5:pilot-20261107` (`sha256:a7b310e18cbc7eb99d5f5aa093aaab25c280b47ae0573cde9b35a3656fa6a78c`) with `--network none --read-only --cap-drop ALL --security-opt no-new-privileges --pull never --cpus 2 --memory 4096m --pids-limit 128 --user 65534:65534` and NO `--gpus`.
- `test_real_pilot.py`:
  Offline positive and negative input-validation tests (tampered source SHA256, unpatched `np.int`, corrupted gzip / extracted IDX bytes, symlinks, `ExperimentBudget` GPU UUID enforcement, and Docker hardening flags). Does not require Docker and never imports third-party repository code on the host.

## Execution & Known Non-GPU Blocking Condition

For the CPU-only diagnostic run, the following checks apply.
- All 8 original source files, the exact `ys.astype(np.int) -> ys.astype(np.int64)` patch, all 4 MNIST gzip archives, all 4 extracted IDX files, Docker image package versions (`python 3.11.13`, `torch 2.7.1+cu128`, `torchvision 0.22.1+cu128`, `numpy 1.26.4`, `Pillow 11.3.0`, `torchsummary 1.5.1`), `ModelM5` trainable parameters (`1,128,180`), and `MnistDataset` sizes (`60,000` train / `10,000` test) pass verification.
- However, actual M5 training and evaluation **cannot** execute without bypassing frozen security/code checks because:
  1. Upstream reviewed `code/train.py:45-47` and `code/test.py:27-29` explicitly call `exit(0)` when `torch.cuda.is_available()` is `False` (writing zero logs/checkpoints).
  2. `recipe.verify_curated_sources` / `workspace.verify_commit` strictly reject any modification to `train.py` or `test.py`.
  3. Production `ExperimentBudget` requires a valid `gpu_uuid`, `DockerExperimentRunner` mounts `--gpus`, and `mnist.environment_command()` / `mnist.evaluation_command()` explicitly assert `torch.cuda.is_available()`.

## Replay Commands

```bash
# Run from the repository root
.venv/bin/python -m pytest -v eval/real_pilot/test_real_pilot.py tests/experiments
.venv/bin/ruff check eval/real_pilot
.venv/bin/python eval/real_pilot/pilot_verify.py --results-dir "$(mktemp -d)"
```

## GPU pilot

Run `.venv/bin/python eval/real_pilot/run_gpu.py` with the reviewed cache, the pinned local image and Docker access to GPU 0. Each run uses a fresh directory under the pilot results directory. The CPU probe remains available for diagnosing missing CUDA.

The GPU script runs the environment check, two training epochs and checkpoint evaluation in separate offline containers. It requires the epoch logs, validates the model digest, compares the error index count with the full 10,000-example test result and checks agreement with the best logged accuracy before writing verified.json. Training selects the checkpoint on the same test split. This measures repeatability on that split, not held-out generalization, the full ensemble or autonomous agent repair.
