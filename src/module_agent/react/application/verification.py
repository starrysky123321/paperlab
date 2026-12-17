"""Separated acceptance resolution, verification state transitions, artifact freshness, and memory gating."""

from __future__ import annotations

import ast
import hashlib
import re
import shlex
import sys
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from module_agent.react.domain.tools import ToolResult

_SHELL_META_MARKERS: tuple[str, ...] = ("&&", "||", ";", "|", ">", "<", "`", "$(", "\n", "\r", "&")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

EvidenceLevel = Literal[
    "none",
    "command_executed",
    "repo_self_test_passed",
    "caller_check_passed",
    "objective_verified",
]
VerificationContract = Literal["default", "non_file_computation"]
ArtifactProvenance = Literal["in_place", "isolated_working_copy"]


@dataclass(frozen=True)
class WorkspaceSnapshot:
    hashes: tuple[tuple[str, str], ...]
    complete: bool


@dataclass(frozen=True)
class ArtifactState:
    exists: bool
    size: int = 0
    sha256: str | None = None
    mtime_ns: int | None = None


@dataclass(frozen=True)
class AcceptanceSpec:
    source: Literal["caller_config", "workspace_tests"]
    command: str
    display_command: str
    test_files: tuple[str, ...] = ()
    is_test_suite: bool = False

    @property
    def check_key(self) -> tuple[str, str]:
        return (self.source, self.command)


@dataclass(frozen=True)
class FinishOutcome:
    action: Literal["complete", "reject", "fail"]
    observation: str
    summary: str | None
    record_repair_memory: bool = False


def normalize_expected_artifacts(workspace_root: Path, expected_artifacts: Sequence[str] | None) -> tuple[str, ...]:
    if not expected_artifacts:
        return ()
    root = workspace_root.resolve()
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in expected_artifacts:
        rel_str = str(raw).strip()
        if not rel_str:
            raise ValueError("Expected artifact path cannot be blank")
        rel_path = Path(rel_str)
        if rel_path.is_absolute():
            raise ValueError("Expected artifact path must be relative to workspace")
        resolved = (root / rel_path).resolve()
        if not resolved.is_relative_to(root) or resolved == root:
            raise ValueError("Expected artifact path escapes workspace")
        posix = resolved.relative_to(root).as_posix()
        if posix not in seen:
            seen.add(posix)
            normalized.append(posix)
    return tuple(normalized)


def snapshot_target_artifacts(workspace_root: Path, expected_artifacts: tuple[str, ...]) -> dict[str, ArtifactState]:
    if not expected_artifacts:
        return {}
    root = workspace_root.resolve()
    states: dict[str, ArtifactState] = {}
    for rel in expected_artifacts:
        target = root / rel
        if target.is_symlink() or not target.is_file():
            states[rel] = ArtifactState(exists=False)
            continue
        try:
            resolved = target.resolve()
            if not resolved.is_relative_to(root):
                states[rel] = ArtifactState(exists=False)
                continue
            stat = resolved.stat()
            digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
            states[rel] = ArtifactState(
                exists=True,
                size=stat.st_size,
                sha256=digest,
                mtime_ns=stat.st_mtime_ns,
            )
        except OSError:
            states[rel] = ArtifactState(exists=False)
    return states


def normalize_repair_scope(workspace_root: Path, repair_scope: Sequence[str] | None) -> tuple[str, ...]:
    if not repair_scope:
        return ()
    root = workspace_root.resolve()
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in repair_scope:
        rel_str = str(raw).strip()
        if not rel_str:
            raise ValueError("Repair scope path cannot be blank")
        rel_path = Path(rel_str)
        if rel_path.is_absolute():
            raise ValueError("Repair scope path must be relative to workspace")
        resolved = (root / rel_path).resolve()
        if not resolved.is_relative_to(root) or resolved == root:
            raise ValueError("Repair scope path escapes workspace")
        posix = resolved.relative_to(root).as_posix()
        if posix not in seen:
            seen.add(posix)
            normalized.append(posix)
    return tuple(normalized)


def artifacts_are_fresh(
    initial: dict[str, ArtifactState],
    current: dict[str, ArtifactState],
    expected_artifacts: tuple[str, ...],
    *,
    artifact_provenance: ArtifactProvenance = "in_place",
) -> tuple[bool, str | None]:
    if not expected_artifacts:
        return True, None
    for rel in expected_artifacts:
        curr = current.get(rel)
        if curr is None or not curr.exists or curr.size <= 0:
            return False, f"missing_or_empty_target_artifact:{rel}"
        init = initial.get(rel)
        if init is None or not init.exists:
            continue
        # Without isolated clean output provenance, touching or keeping identical pre-existing bytes cannot prove fresh generation.
        if artifact_provenance == "in_place" and curr.sha256 == init.sha256:
            return False, f"stale_target_artifact:{rel}"
        if curr.sha256 == init.sha256 and curr.mtime_ns == init.mtime_ns:
            return False, f"stale_target_artifact:{rel}"
    return True, None


def snapshot_changed_paths(before: WorkspaceSnapshot, after: WorkspaceSnapshot) -> set[str]:
    before_map = dict(before.hashes)
    after_map = dict(after.hashes)
    return {rel for rel in before_map.keys() | after_map.keys() if before_map.get(rel) != after_map.get(rel)}


def _resolve_module_candidates(module_parts: list[str], workspace_paths: set[str]) -> set[str]:
    if not module_parts or any(not part or part in {".", ".."} for part in module_parts):
        return set()
    matched: set[str] = set()
    joined = "/".join(module_parts)
    for prefix in ("", "src/"):
        for candidate in (f"{prefix}{joined}.py", f"{prefix}{joined}/__init__.py"):
            if candidate in workspace_paths:
                matched.add(candidate)
    return matched


def _resolve_ast_imports(file_rel: str, workspace_root: Path, workspace_paths: set[str]) -> set[str]:
    target = workspace_root / file_rel
    if not target.is_file():
        return set()
    try:
        tree = ast.parse(target.read_text(encoding="utf-8"), filename=file_rel)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()

    pkg_parts = list(Path(file_rel).parent.parts)
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                for idx in range(1, len(parts) + 1):
                    deps.update(_resolve_module_candidates(parts[:idx], workspace_paths))
        elif isinstance(node, ast.ImportFrom):
            base_parts: list[str] = []
            if node.level > 0:
                up = node.level - 1
                if up <= len(pkg_parts):
                    base_parts = pkg_parts[: len(pkg_parts) - up]
            mod_parts = node.module.split(".") if node.module else []
            combined = base_parts + mod_parts
            if combined:
                deps.update(_resolve_module_candidates(combined, workspace_paths))
            for alias in node.names:
                if alias.name != "*":
                    deps.update(_resolve_module_candidates(combined + [alias.name], workspace_paths))
    return deps


def extract_trusted_check_scope(
    workspace_root: Path,
    acceptance_spec: AcceptanceSpec | None,
    *,
    workspace_paths: set[str],
    discover_tests: Callable[[Path], tuple[str, ...]] | None = None,
    repair_scope: tuple[str, ...] = (),
) -> set[str]:
    """Derive an auditable set of workspace files exercised or referenced by the trusted check."""
    root = workspace_root.resolve()
    seed: set[str] = set()
    for scoped in repair_scope:
        if scoped in workspace_paths:
            seed.add(scoped)
        prefix = scoped.rstrip("/") + "/"
        seed.update(path for path in workspace_paths if path.startswith(prefix))

    if acceptance_spec is None:
        return seed

    for test_rel in acceptance_spec.test_files:
        if test_rel in workspace_paths:
            seed.add(test_rel)

    try:
        tokens = shlex.split(acceptance_spec.command)
    except ValueError:
        tokens = []

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "-m" and idx + 1 < len(tokens):
            seed.update(_resolve_module_candidates(tokens[idx + 1].split("."), workspace_paths))
            idx += 2
            continue
        raw = tok.split("=", 1)[1] if (tok.startswith("-") and "=" in tok) else ("" if tok.startswith("-") else tok)
        if raw and not _ENV_ASSIGN_RE.match(tok):
            try:
                cand = (root / raw).resolve()
                if cand.is_relative_to(root) and cand != root:
                    rel = cand.relative_to(root).as_posix()
                    if rel in workspace_paths:
                        seed.add(rel)
                    elif cand.is_dir():
                        prefix = rel.rstrip("/") + "/"
                        seed.update(path for path in workspace_paths if path.startswith(prefix))
            except (OSError, ValueError):
                pass
        idx += 1

    if acceptance_spec.is_test_suite and not (seed & workspace_paths) and discover_tests is not None:
        for test_rel in discover_tests(root):
            if test_rel in workspace_paths:
                seed.add(test_rel)

    scope: set[str] = set()
    queue: deque[str] = deque(sorted(seed))
    while queue and len(scope) < 500:
        rel = queue.popleft()
        if rel in scope:
            continue
        scope.add(rel)
        if rel.endswith(".py"):
            for dep in sorted(_resolve_ast_imports(rel, root, workspace_paths)):
                if dep not in scope:
                    queue.append(dep)
    return scope


def command_runner_family(command: str) -> str | None:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    if not tokens:
        return None
    if _ENV_ASSIGN_RE.match(tokens[0]):
        return None
    if any(marker in command for marker in _SHELL_META_MARKERS):
        return None
    head = Path(tokens[0]).name.lower()
    if head in {"pytest", "pytest.exe"}:
        return "pytest"
    if (head.startswith("python") or head == Path(sys.executable).name.lower()) and len(tokens) >= 3 and tokens[1] == "-m":
        if tokens[2] == "pytest":
            return "pytest"
        if tokens[2] == "unittest":
            return "unittest"
    return None


def resolve_acceptance_spec(
    workspace_root: Path,
    explicit_command: str | None,
    *,
    local_runner: bool,
    discover_tests: Callable[[Path], tuple[str, ...]],
) -> AcceptanceSpec | None:
    if isinstance(explicit_command, str) and explicit_command.strip():
        cmd = explicit_command.strip()
        is_suite = command_runner_family(cmd) in {"pytest", "unittest"}
        return AcceptanceSpec(
            source="caller_config",
            command=cmd,
            display_command=cmd,
            is_test_suite=is_suite,
        )
    test_files = discover_tests(workspace_root)
    if not test_files:
        return None
    python_exe = sys.executable if local_runner else "python"
    exec_cmd = shlex.join([python_exe, "-m", "pytest", "-q", *test_files])
    display_cmd = shlex.join(["python", "-m", "pytest", "-q", *test_files])
    return AcceptanceSpec(
        source="workspace_tests",
        command=exec_cmd,
        display_command=display_cmd,
        test_files=test_files,
        is_test_suite=True,
    )


def _program_unverified_summary(evidence_level: EvidenceLevel) -> str:
    if evidence_level == "command_executed":
        return "Unverified completion (evidence_level=command_executed): command exited 0, but objective was not independently verified."
    if evidence_level == "repo_self_test_passed":
        return "Unverified completion (evidence_level=repo_self_test_passed): pre-existing repository self-tests passed, but objective was not independently verified."
    if evidence_level == "caller_check_passed":
        return "Unverified completion (evidence_level=caller_check_passed): caller test command passed, but objective was not independently verified."
    return "Unverified completion (evidence_level=none): no trusted verification or execution evidence."


class VerificationTracker:
    """Single source of truth for execution evidence, acceptance verification, artifact freshness, and memory write gating."""

    def __init__(
        self,
        *,
        workspace_root: Path | None = None,
        acceptance_spec: AcceptanceSpec | None,
        initial_frozen_hashes: dict[str, str],
        final_verifier_configured: bool,
        expected_artifacts: tuple[str, ...] = (),
        initial_artifact_states: dict[str, ArtifactState] | None = None,
        verification_contract: VerificationContract = "default",
        artifact_provenance: ArtifactProvenance = "in_place",
        repair_scope: tuple[str, ...] = (),
        discover_tests: Callable[[Path], tuple[str, ...]] | None = None,
        initial_workspace_paths: set[str] | None = None,
    ) -> None:
        if verification_contract not in {"default", "non_file_computation"}:
            raise ValueError(f"Unsupported verification_contract: {verification_contract!r}")
        if artifact_provenance not in {"in_place", "isolated_working_copy"}:
            raise ValueError(f"Unsupported artifact_provenance: {artifact_provenance!r}")
        self.workspace_root = workspace_root
        self.acceptance_spec = acceptance_spec
        self.initial_frozen_hashes = dict(initial_frozen_hashes)
        self.final_verifier_configured = final_verifier_configured
        self.expected_artifacts = expected_artifacts
        self.initial_artifact_states = dict(initial_artifact_states or {})
        self.verification_contract: VerificationContract = verification_contract
        self.artifact_provenance: ArtifactProvenance = artifact_provenance
        self.repair_scope = repair_scope
        self.discover_tests = discover_tests
        self.known_workspace_paths: set[str] = set(initial_workspace_paths or ())

        self.tampered = False
        self.verified = False
        self.objective_verified = False
        self.evidence_level: EvidenceLevel = "none"
        self.verified_fingerprint: WorkspaceSnapshot | None = None

        self.acceptance_calls = 0
        self.caller_command_passed = False
        self.command_runs = 0
        self.last_command_status: str | None = None
        self.last_check_status: str | None = None
        self.last_verified_step: int | None = None
        self.invalidated_after_verify = False
        self.invalidation_reason: str | None = (
            None if (acceptance_spec is not None or final_verifier_configured) else "no_trusted_acceptance"
        )
        self.final_check: str = "pending" if final_verifier_configured else "not_configured"
        if expected_artifacts:
            self.artifact_freshness: str = "pending"
        elif verification_contract == "non_file_computation":
            self.artifact_freshness = "not_applicable_non_file"
        else:
            self.artifact_freshness = "not_declared"
        self.provenance_limitation: str | None = (
            None
            if (expected_artifacts or verification_contract == "non_file_computation")
            else "expected_artifacts not declared; untouched pre-existing files cannot be proven regenerated by content-only callbacks."
        )
        self.command_produced_files: set[str] = set()

        # Auditable repair memory tracking: failure -> change intersecting trusted check scope -> same check pass -> objective_verified
        self.failed_check_key: tuple[str, str] | None = None
        self.failure_observed = False
        self.repair_attempted = False
        self.changed_paths_after_failure: set[str] = set()
        self.relevant_changed_files: list[str] = []
        self.repair_relevance: Literal["not_applicable", "auditable_scope_change", "no_auditable_scope_change"] = (
            "not_applicable"
        )
        self.reverified_after_repair = False
        self.repair_recorded = False

    def _invalidate(self, reason: str, *, clear_evidence: bool = True, post_verify: bool = False) -> None:
        was_verified = self.verified or self.caller_command_passed
        self.verified = False
        self.objective_verified = False
        self.caller_command_passed = False
        self.verified_fingerprint = None
        self.reverified_after_repair = False
        self.invalidation_reason = reason
        if post_verify or was_verified:
            self.invalidated_after_verify = True
        if clear_evidence:
            self.evidence_level = "none"

    def check_tampered(self, current_frozen_hashes: dict[str, str]) -> bool:
        if current_frozen_hashes != self.initial_frozen_hashes:
            self.tampered = True
            self._invalidate("frozen_tests_or_config_modified", post_verify=True)
        return self.tampered

    def _evaluate_repair_relevance(self, workspace_root: Path) -> None:
        if self.acceptance_spec is None or not self.repair_attempted:
            self.relevant_changed_files = []
            self.repair_relevance = "no_auditable_scope_change" if self.repair_attempted else "not_applicable"
            return
        scope = extract_trusted_check_scope(
            workspace_root,
            self.acceptance_spec,
            workspace_paths=self.known_workspace_paths,
            discover_tests=self.discover_tests,
            repair_scope=self.repair_scope,
        )
        matched = sorted(self.changed_paths_after_failure & scope)
        self.relevant_changed_files = matched
        self.repair_relevance = "auditable_scope_change" if matched else "no_auditable_scope_change"

    def apply_tool_step(
        self,
        *,
        step: int,
        tool_name: str,
        result: ToolResult,
        observation: str,
        pre_step_fp: WorkspaceSnapshot,
        post_step_fp: WorkspaceSnapshot,
        current_frozen_hashes: dict[str, str],
        env_fault: bool,
        workspace_root: Path | None = None,
    ) -> tuple[str, Literal["ok", "error"], bool]:
        """Apply unified verification state transition after a tool call."""
        obs = observation
        record_status: Literal["ok", "error"] = "ok" if result.success else "error"
        self.known_workspace_paths.update(k for k, _ in post_step_fp.hashes)
        self.check_tampered(current_frozen_hashes)

        if (tool_name in {"prepare_environment", "install_dependencies"}
                and result.success and result.metadata.get("environment_changed")):
            self._invalidate("environment_changed")
            self.command_produced_files.clear()
            if workspace_root is not None and self.expected_artifacts:
                self.initial_artifact_states = snapshot_target_artifacts(workspace_root, self.expected_artifacts)
            obs += "\nEnvironment changed. Run the task and any configured acceptance checks again."

        if tool_name in {"edit_file", "write_file"} and result.success:
            if self.verified or self.caller_command_passed or self.evidence_level == "command_executed":
                self._invalidate(
                    f"workspace_modified:{tool_name}",
                    post_verify=(self.verified or self.caller_command_passed),
                )
            # Only track actual non-frozen content changes AFTER a trusted check failure as candidate repair edits.
            if self.failed_check_key is not None and not self.tampered and post_step_fp != pre_step_fp:
                self.repair_attempted = True
                self.changed_paths_after_failure.update(snapshot_changed_paths(pre_step_fp, post_step_fp))
                self.reverified_after_repair = False
                self.repair_relevance = "not_applicable"
                self.relevant_changed_files = []

        if env_fault:
            self._invalidate("env_fault", post_verify=True)
            self.last_check_status = "env_fault"
            if tool_name == "run_acceptance" and self.acceptance_spec is not None:
                self.acceptance_calls += 1
            if tool_name == "run_in_sandbox":
                self.command_runs += 1
                self.last_command_status = "env_fault"
            return obs, "error", True

        if tool_name == "run_acceptance":
            if self.acceptance_spec is not None:
                self.acceptance_calls += 1
            if self.acceptance_spec is None:
                self._invalidate("no_trusted_acceptance", clear_evidence=False)
                self.last_check_status = "no_trusted_acceptance"
            elif self.tampered:
                self._invalidate("frozen_tests_or_config_modified", post_verify=True)
                self.last_check_status = "tampered"
                record_status = "error"
                obs += "\nVerification rejected: frozen test files or test configuration were modified."
            elif (
                not pre_step_fp.complete
                or not post_step_fp.complete
                or (self.acceptance_spec.is_test_suite and pre_step_fp != post_step_fp)
            ):
                reason = (
                    "incomplete_workspace_snapshot"
                    if (not pre_step_fp.complete or not post_step_fp.complete)
                    else "workspace_changed_during_acceptance"
                )
                self._invalidate(reason, post_verify=True)
                self.last_check_status = reason
                record_status = "error"
                obs += f"\nVerification rejected: {reason}."
            elif result.success and result.metadata.get("acceptance_ok"):
                if self.acceptance_spec.is_test_suite:
                    self.verified = True
                    self.objective_verified = False
                    self.caller_command_passed = True
                    self.evidence_level = (
                        "caller_check_passed"
                        if self.acceptance_spec.source == "caller_config"
                        else "repo_self_test_passed"
                    )
                    self.verified_fingerprint = post_step_fp
                    self.invalidated_after_verify = False
                    self.invalidation_reason = None
                    self.last_check_status = "passed"
                    self.last_verified_step = step
                else:
                    self.verified = False
                    self.objective_verified = False
                    self.caller_command_passed = True
                    self.evidence_level = "command_executed"
                    self.verified_fingerprint = post_step_fp
                    self.invalidated_after_verify = False
                    self.last_command_status = "passed"
                    self.last_check_status = "command_executed"
                    self.invalidation_reason = (
                        "awaiting_independent_verifier"
                        if self.final_verifier_configured
                        else "no_independent_verification"
                    )
                    self.command_produced_files.update(snapshot_changed_paths(pre_step_fp, post_step_fp))
                if self.repair_attempted and self.failed_check_key == self.acceptance_spec.check_key:
                    root = workspace_root or self.workspace_root
                    if root is not None:
                        self._evaluate_repair_relevance(root)
                    if self.repair_relevance == "auditable_scope_change":
                        self.reverified_after_repair = True
            else:
                self._invalidate(str(result.metadata.get("acceptance_status") or "failed"))
                self.last_check_status = self.invalidation_reason
                self.failure_observed = True
                if self.failed_check_key != self.acceptance_spec.check_key:
                    self.failed_check_key = self.acceptance_spec.check_key
                    self.repair_attempted = False
                    self.changed_paths_after_failure = set()
                    self.relevant_changed_files = []
                    self.repair_relevance = "not_applicable"
                self.reverified_after_repair = False
                obs += f"\nAcceptance verification not passed ({self.last_check_status})."
            return obs, record_status, False

        if tool_name == "run_in_sandbox":
            self.command_runs += 1
            timed_out = bool(result.metadata.get("timed_out"))
            # Ordinary commands NEVER self-promote to repo_self_test_passed / caller_check_passed / objective_verified,
            # and ordinary command failures never unlock verified repair memory on their own.
            if self.verified or self.caller_command_passed:
                self._invalidate("sandbox_command_after_verify", post_verify=True)
            if not result.success or timed_out:
                self.last_command_status = "timeout" if timed_out else "failed"
                self.failure_observed = True
                if self.evidence_level == "command_executed":
                    self.evidence_level = "none"
                    self.verified_fingerprint = None
            else:
                self.last_command_status = "passed"
                self.command_produced_files.update(snapshot_changed_paths(pre_step_fp, post_step_fp))
                if (
                    not self.invalidated_after_verify
                    and not self.tampered
                    and pre_step_fp.complete
                    and post_step_fp.complete
                    and self.evidence_level == "none"
                ):
                    self.evidence_level = "command_executed"
                    self.verified_fingerprint = post_step_fp
            return obs, record_status, False

        if (self.verified or self.caller_command_passed or self.evidence_level != "none") and post_step_fp != pre_step_fp:
            self._invalidate(
                f"workspace_changed_by:{tool_name}",
                post_verify=(self.verified or self.caller_command_passed),
            )
            if self.failed_check_key is not None and not self.tampered:
                self.repair_attempted = True
                self.changed_paths_after_failure.update(snapshot_changed_paths(pre_step_fp, post_step_fp))
                self.reverified_after_repair = False
                self.repair_relevance = "not_applicable"
                self.relevant_changed_files = []
        elif self.verified and (not pre_step_fp.complete or not post_step_fp.complete or pre_step_fp != post_step_fp):
            reason = (
                "incomplete_workspace_snapshot"
                if (not pre_step_fp.complete or not post_step_fp.complete)
                else "workspace_changed_during_acceptance"
            )
            self._invalidate(reason, post_verify=True)
            self.last_check_status = reason
            record_status = "error"
            obs += f"\nVerification rejected: {reason}."
        return obs, record_status, False

    async def evaluate_finish(
        self,
        *,
        step: int,
        workspace_root: Path,
        final_summary: str | None,
        root_cause: str | None,
        fix_strategy: str | None,
        snapshot_fn: Callable[[Path], WorkspaceSnapshot],
        frozen_fn: Callable[[Path], dict[str, str]],
        final_verifier: Callable[[Path], Awaitable[bool]] | None,
    ) -> FinishOutcome:
        self.check_tampered(frozen_fn(workspace_root))
        current_fp = snapshot_fn(workspace_root)
        self.known_workspace_paths.update(k for k, _ in current_fp.hashes)
        if self.verified and (not current_fp.complete or current_fp != self.verified_fingerprint):
            reason = "incomplete_workspace_snapshot" if not current_fp.complete else "workspace_modified_externally"
            self._invalidate(reason, post_verify=True)

        if self.tampered:
            return FinishOutcome(
                action="reject",
                observation="Cannot finish: frozen test files or test configuration were modified during the run.",
                summary=None,
            )

        failed_statuses = {
            "failed",
            "timeout",
            "empty_test_run",
            "pytest_reported_failures",
            "missing_pytest_pass_summary",
            "empty_or_invalid_unittest_run",
        }
        if self.invalidated_after_verify or (
            self.last_check_status in failed_statuses
            or (isinstance(self.last_check_status, str) and self.last_check_status.startswith("exit_code:"))
        ):
            return FinishOutcome(
                action="reject",
                observation=(
                    "Cannot finish: current workspace has not passed trusted acceptance verification "
                    f"({self.invalidation_reason or self.last_check_status})."
                ),
                summary=None,
            )

        if self.acceptance_spec is not None and self.acceptance_spec.is_test_suite and not self.verified:
            return FinishOutcome(
                action="reject",
                observation=(
                    "Cannot finish: current workspace has not passed trusted acceptance verification "
                    f"({self.invalidation_reason or 'unverified'})."
                ),
                summary=None,
            )

        if self.acceptance_spec is not None and not self.acceptance_spec.is_test_suite and not self.caller_command_passed:
            return FinishOutcome(
                action="reject",
                observation="Cannot finish: configured acceptance command has not passed via run_acceptance.",
                summary=None,
            )

        if self.expected_artifacts:
            if self.evidence_level == "none":
                self.artifact_freshness = "no_execution_evidence"
                self._invalidate("no_execution_evidence", post_verify=True)
                return FinishOutcome(
                    action="reject",
                    observation="Cannot finish: declared target artifacts require passing execution evidence first.",
                    summary=None,
                )
            curr_artifacts = snapshot_target_artifacts(workspace_root, self.expected_artifacts)
            fresh_ok, fresh_reason = artifacts_are_fresh(
                self.initial_artifact_states,
                curr_artifacts,
                self.expected_artifacts,
                artifact_provenance=self.artifact_provenance,
            )
            if not fresh_ok:
                self.artifact_freshness = fresh_reason or "stale_or_missing_target_artifact"
                if self.artifact_provenance == "in_place":
                    self.provenance_limitation = (
                        "Without an isolated output directory or clean working copy, pre-existing target bytes "
                        "matching the initial SHA-256 cannot be verified as newly generated."
                    )
                self._invalidate(self.artifact_freshness, post_verify=True)
                if final_verifier is not None:
                    self.final_check = "rejected"
                    self.last_check_status = "rejected"
                    return FinishOutcome(
                        action="fail",
                        observation=f"Target artifact provenance/freshness check failed ({self.artifact_freshness}).",
                        summary=f"Independent verification failed ({self.artifact_freshness}).",
                    )
                return FinishOutcome(
                    action="reject",
                    observation=f"Cannot finish: {self.artifact_freshness}.",
                    summary=None,
                )
            self.artifact_freshness = "verified"

        if final_verifier is not None:
            if self.evidence_level == "none":
                self._invalidate("no_execution_evidence")
                return FinishOutcome(
                    action="reject",
                    observation="Cannot finish as verified: no command execution or acceptance check has passed on the current workspace.",
                    summary=None,
                )
            if not current_fp.complete:
                self._invalidate("incomplete_workspace_snapshot", post_verify=True)
                return FinishOutcome(
                    action="reject",
                    observation="Cannot finish: incomplete workspace snapshot prevents independent verification.",
                    summary=None,
                )
            try:
                accepted = await final_verifier(workspace_root)
                post_vf_fp = snapshot_fn(workspace_root)
                frozen_ok = frozen_fn(workspace_root) == self.initial_frozen_hashes
                if not frozen_ok or not post_vf_fp.complete or post_vf_fp != current_fp:
                    check_result = "workspace_changed"
                else:
                    check_result = "passed" if accepted is True else "rejected"
            except Exception:
                check_result = "verifier_error"

            self.final_check = check_result
            if check_result != "passed":
                self._invalidate(check_result, post_verify=True)
                self.last_check_status = check_result
                return FinishOutcome(
                    action="fail",
                    observation="Independent verification failed.",
                    summary="Independent verification failed.",
                )

            is_test_suite_flow = self.acceptance_spec is not None and self.acceptance_spec.is_test_suite and self.verified
            is_declared_artifact_flow = bool(self.expected_artifacts)
            is_non_file_contract = self.verification_contract == "non_file_computation"
            is_undeclared_with_cmd_output = (
                not is_declared_artifact_flow
                and not is_non_file_contract
                and not is_test_suite_flow
                and bool(self.command_produced_files)
            )
            if is_declared_artifact_flow or is_test_suite_flow or is_non_file_contract or is_undeclared_with_cmd_output:
                self.verified = True
                self.objective_verified = True
                self.evidence_level = "objective_verified"
                self.verified_fingerprint = current_fp
                self.invalidated_after_verify = False
                self.invalidation_reason = None
                self.last_check_status = "passed"
                self.last_verified_step = step
                if self.repair_attempted and self.failed_check_key is not None and (
                    self.acceptance_spec is None or self.failed_check_key == self.acceptance_spec.check_key
                ):
                    if self.acceptance_spec is not None:
                        self._evaluate_repair_relevance(workspace_root)
                        if self.repair_relevance == "auditable_scope_change":
                            self.reverified_after_repair = True
            else:
                # Conservative downgrade: undeclared expected_artifacts with no command-produced file change cannot prove new generation.
                self.verified = False
                self.objective_verified = False
                self.invalidation_reason = "undeclared_artifact_not_regenerated"
                self.provenance_limitation = (
                    "expected_artifacts was not declared and no file was created or modified by command execution; "
                    "pre-existing workspace files cannot prove new generation under a content-only callback."
                )

        clean_root_cause = (root_cause or "").strip()
        clean_fix_strategy = (fix_strategy or "").strip()
        # Only record verified repair memory when ALL four conditions hold plus valid explanation:
        # 1) trusted check failed, 2) real workspace change occurred after failure,
        # 3) same trusted check re-verified and passed, 4) independent objective verification passed.
        should_remember = bool(
            self.objective_verified
            and self.verified
            and not self.tampered
            and self.failed_check_key is not None
            and self.repair_attempted
            and self.reverified_after_repair
            and self.repair_relevance == "auditable_scope_change"
            and self.relevant_changed_files
            and clean_root_cause
            and clean_fix_strategy
        )
        if self.objective_verified:
            summary = final_summary or "Objective independently verified."
            obs = summary
        else:
            # Never surface unverified model claims directly in final_summary when objective_verified is False.
            summary = _program_unverified_summary(self.evidence_level)
            obs = summary

        return FinishOutcome(
            action="complete",
            observation=obs,
            summary=summary,
            record_repair_memory=should_remember,
        )

    def _verification_scope(self) -> str:
        if self.objective_verified:
            if self.verification_contract == "non_file_computation":
                return "non_file_computation"
            return "objective_with_declared_artifacts" if self.expected_artifacts else "objective_without_declared_artifacts"
        if self.evidence_level == "caller_check_passed":
            return "caller_test_suite_only"
        if self.evidence_level == "repo_self_test_passed":
            return "repo_self_tests_only"
        if self.evidence_level == "command_executed":
            return (
                "undeclared_artifacts_conservative"
                if (self.final_check == "passed" and not self.expected_artifacts and self.verification_contract == "default")
                else "ordinary_command_only"
            )
        return "unverified"

    def snapshot_dict(self, current_fp: WorkspaceSnapshot) -> dict[str, Any]:
        if self.tampered:
            v_status = "tampered"
        elif self.last_check_status == "env_fault":
            v_status = "env_fault"
        elif self.verified:
            v_status = "verified"
        elif self.acceptance_spec is None and not self.final_verifier_configured:
            v_status = (
                "command_executed_unverified"
                if self.evidence_level == "command_executed"
                else "unverified_no_acceptance"
            )
        elif self.evidence_level == "command_executed":
            v_status = "command_executed_unverified"
        elif self.last_check_status in {"rejected", "workspace_changed", "verifier_error"}:
            v_status = self.last_check_status
        elif self.invalidation_reason or self.last_check_status:
            v_status = "failed"
        else:
            v_status = "unverified"

        return {
            "status": v_status,
            "evidence_level": self.evidence_level,
            "verification_scope": self._verification_scope(),
            "verification_contract": self.verification_contract,
            "trusted_acceptance_available": self.acceptance_spec is not None or self.final_verifier_configured,
            "acceptance_source": self.acceptance_spec.source if self.acceptance_spec else None,
            "acceptance_command": self.acceptance_spec.display_command if self.acceptance_spec else None,
            "expected_artifacts": list(self.expected_artifacts),
            "target_artifacts_declared": bool(self.expected_artifacts),
            "artifact_freshness": self.artifact_freshness,
            "artifact_provenance": self.artifact_provenance,
            "provenance_limitation": self.provenance_limitation,
            "verified": self.verified,
            "objective_verified": self.objective_verified,
            "invalidation_reason": self.invalidation_reason,
            "acceptance_calls": self.acceptance_calls,
            "command_runs": self.command_runs,
            "last_command_status": self.last_command_status,
            "final_check": self.final_check,
            "last_check_status": self.last_check_status,
            "last_verified_step": self.last_verified_step,
            "tampered": self.tampered,
            "fingerprint_complete": current_fp.complete,
            "failure_observed": self.failure_observed,
            "repair_attempted": self.repair_attempted,
            "repair_relevance": self.repair_relevance,
            "relevant_changed_files": list(self.relevant_changed_files),
            "reverified_after_repair": self.reverified_after_repair,
            "repair_recorded": self.repair_recorded,
        }
