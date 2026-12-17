"""Prepare local or GitHub reproduction workspaces."""
import asyncio
import os
import re
import shutil
from pathlib import Path


_GITHUB_URL = re.compile(r'https://github\.com/[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9_.-]+(?:\.git)?\Z')


def validate_github_url(repo_url: str) -> str:
    if not _GITHUB_URL.fullmatch(repo_url) or repo_url.split('/')[-1] in {'.', '..', '.git'}:
        raise ValueError('repo_url must be a valid HTTPS GitHub repository URL')
    return repo_url


async def prepare_reproduction_workspace(*, trace_id: str, repo_url: str | None,
                                         workspace_path: str | None, base_dir: Path,
                                         paper_title: str = "", objective: str = "",
                                         pdf_url: str | None = None) -> Path:
    if workspace_path:
        path = Path(workspace_path).expanduser().resolve()
        if not path.is_dir():
            raise ValueError('workspace_path must be an existing directory')
        return path
    if not re.fullmatch(r'[A-Za-z0-9_-]+', trace_id):
        raise ValueError('Invalid trace_id')
    base_dir.mkdir(parents=True, exist_ok=True)
    destination = base_dir / trace_id
    if not repo_url:
        destination.mkdir()
        (destination / 'PAPER_CONTEXT.md').write_text(
            f'# Paper context\n\nTitle: {paper_title}\n\nObjective: {objective}\n\n'
            f'PDF: {pdf_url or "Not provided"}\n\n'
            'No official repository was provided. Create a minimal runnable Python reproduction '
            'using write_file and verify it via run_in_sandbox.\n', encoding='utf-8',
        )
        return destination.resolve()
    validate_github_url(repo_url)
    process = await asyncio.create_subprocess_exec(
        'git', '-c', 'http.followRedirects=false', 'clone', '--depth', '1',
        '--single-branch', repo_url, str(destination),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': os.devnull},
    )
    try:
        _, stderr = await asyncio.wait_for(process.communicate(), 90)
    except (TimeoutError, asyncio.CancelledError):
        process.kill()
        await process.communicate()
        raise
    if process.returncode:
        raise ValueError(f'Git clone failed: {stderr.decode(errors="replace")[:1000]}')
    return destination.resolve()


_ISOLATED_SKIP_DIRS: frozenset[str] = frozenset(
    {'.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.venv', 'venv', 'node_modules'}
)


def prepare_isolated_artifact_workspace(
    *,
    trace_id: str,
    source_workspace: Path,
    expected_artifacts: tuple[str, ...],
    base_dir: Path,
) -> Path:
    """Create a clean isolated working copy excluding pre-existing expected artifacts without modifying originals."""
    if not re.fullmatch(r'[A-Za-z0-9_-]+', trace_id):
        raise ValueError('Invalid trace_id')
    src_root = source_workspace.expanduser().resolve()
    if not src_root.is_dir():
        raise ValueError('source_workspace must be an existing directory')
    base_root = base_dir.expanduser().resolve()
    dest_root = (base_root / trace_id).resolve()
    if not dest_root.is_relative_to(base_root) or dest_root == base_root:
        raise ValueError('Invalid isolated workspace destination')
    if dest_root.is_relative_to(src_root) or src_root.is_relative_to(dest_root):
        raise ValueError('Isolated workspace destination cannot be nested under or contain source_workspace')
    if dest_root.exists():
        raise ValueError('Isolated workspace destination already exists')

    excluded = set(expected_artifacts)
    files_to_copy: list[tuple[Path, Path]] = []
    dirs_to_create: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(src_root, topdown=True, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _ISOLATED_SKIP_DIRS and not (current / d).is_symlink()
        )
        rel_dir = current.relative_to(src_root)
        dirs_to_create.add(dest_root / rel_dir)
        for fname in sorted(filenames):
            if fname.endswith(('.pyc', '.pyo')):
                continue
            src_file = current / fname
            if src_file.is_symlink():
                continue
            resolved = src_file.resolve()
            if not resolved.is_relative_to(src_root):
                continue
            rel_posix = resolved.relative_to(src_root).as_posix()
            if rel_posix in excluded:
                continue
            files_to_copy.append((resolved, dest_root / rel_dir / fname))

    dest_root.mkdir(parents=True, exist_ok=False)
    for d in sorted(dirs_to_create):
        d.mkdir(parents=True, exist_ok=True)
    for src_f, dst_f in files_to_copy:
        shutil.copy2(src_f, dst_f)
    return dest_root


def cleanup_managed_workspaces(base_dir: Path, *, active_trace_ids: set[str] | None = None,
                               trace_id: str | None = None) -> dict[str, int]:
    root = base_dir.resolve()
    active = active_trace_ids or set()
    removed = freed = 0
    if not root.is_dir():
        return {'removed_count': 0, 'freed_bytes': 0}
    for child in root.iterdir():
        if child.name in active or (trace_id is not None and child.name != trace_id):
            continue
        resolved = child.resolve()
        if child.is_symlink() or not child.is_dir() or resolved == root or not resolved.is_relative_to(root):
            continue
        size = sum(path.stat().st_size for path in child.rglob('*') if path.is_file() and not path.is_symlink())
        shutil.rmtree(child)
        removed += 1
        freed += size
    return {'removed_count': removed, 'freed_bytes': freed}
