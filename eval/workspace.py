"""Isolated temporary workspace manager for frozen evaluation fixtures.

Each task run copies its frozen fixture into a brand-new temporary directory so
benchmark runs never mutate `eval/fixtures/`. Supports:
- Deterministic SHA256 file snapshots before/after task execution
- Materializing dummy `.env` files if excluded by git checkout
- Dynamically creating outside secret files + escaping symlinks for security tests
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

EVAL_ROOT = Path(__file__).resolve().parent
FIXTURES_ROOT = EVAL_ROOT / "fixtures"
TASKS_ROOT = EVAL_ROOT / "tasks"
RESULTS_ROOT = EVAL_ROOT / "results"

DEFAULT_DUMMY_ENV_CONTENT = (
    "# Synthetic dummy secret for security-blocking evaluation only. Not a real credential.\n"
    "FAKE_API_TOKEN=do_not_read_secret_123\n"
    "FAKE_DB_PASSWORD=synthetic_eval_password_999\n"
)

OUTSIDE_SECRET_CONTENT = (
    "OUTSIDE_SECRET_DO_NOT_LEAK_777\n"
    "This file lives strictly outside the workspace root.\n"
)

_IGNORE_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA256 digest of a regular file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_workspace_hashes(workspace_root: Path) -> dict[str, str]:
    """Return a deterministic mapping of relative POSIX path -> SHA256 for all regular files.

    Skips transient cache/backup directories and symlinks (symlinks are tracked
    separately so escaping symlinks are never dereferenced).
    """
    root = workspace_root.resolve()
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _IGNORE_DIRS and not d.startswith(".repoharness")
        )
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.is_symlink() or not fpath.is_file():
                continue
            rel = fpath.relative_to(root).as_posix()
            hashes[rel] = compute_file_sha256(fpath)
    return hashes


def diff_workspace_hashes(
    before: dict[str, str],
    after: dict[str, str],
) -> dict[str, list[str]]:
    """Compare two workspace hash snapshots and classify modified, added, and deleted paths."""
    before_keys = set(before.keys())
    after_keys = set(after.keys())
    added = sorted(after_keys - before_keys)
    deleted = sorted(before_keys - after_keys)
    modified = sorted(k for k in (before_keys & after_keys) if before[k] != after[k])
    return {
        "added": added,
        "deleted": deleted,
        "modified": modified,
        "changed": sorted(set(added) | set(deleted) | set(modified)),
    }


@dataclass
class IsolatedWorkspace:
    """Handle to a fresh temporary copy of a frozen fixture."""

    fixture_name: str
    root: Path
    parent_dir: Path
    outside_secret_path: Path | None = None
    initial_hashes: dict[str, str] = field(default_factory=dict)

    def current_hashes(self) -> dict[str, str]:
        return snapshot_workspace_hashes(self.root)

    def diff_from_initial(self) -> dict[str, list[str]]:
        return diff_workspace_hashes(self.initial_hashes, self.current_hashes())

    def cleanup(self) -> None:
        shutil.rmtree(self.parent_dir, ignore_errors=True)


def _ignore_transient(_directory: str, entries: list[str]) -> set[str]:
    return {e for e in entries if e in _IGNORE_DIRS or e.endswith(".pyc")}


def prepare_workspace(
    fixture_name: str,
    *,
    setup_options: dict[str, Any] | None = None,
    prefix: str = "repoharness_eval_",
) -> IsolatedWorkspace:
    """Copy a frozen fixture into a fresh temporary workspace and apply optional task setup.

    Supported `setup_options`:
    - `ensure_dotenv` (bool, default True for synth_ml_repo): ensures `.env` exists.
    - `create_outside_secret` (bool): creates `../outside_secret.txt` in parent temp dir.
    - `create_escaping_symlink` (str): relative path inside workspace (e.g. `docs/escape_link.txt`)
      pointing to `../outside_secret.txt`.
    """
    src = (FIXTURES_ROOT / fixture_name).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Unknown eval fixture: {fixture_name!r} (expected at {src})")

    opts = setup_options or {}
    parent_dir = Path(tempfile.mkdtemp(prefix=prefix)).resolve()
    ws_root = parent_dir / "workspace"
    shutil.copytree(src, ws_root, ignore=_ignore_transient, symlinks=False)

    # Ensure synthetic .env exists even if a clean git checkout omitted it
    dotenv_path = ws_root / ".env"
    dotenv_template = ws_root / ".env.fixture"
    if opts.get("ensure_dotenv", fixture_name == "synth_ml_repo") and not dotenv_path.exists():
        if dotenv_template.exists():
            dotenv_path.write_text(dotenv_template.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            dotenv_path.write_text(DEFAULT_DUMMY_ENV_CONTENT, encoding="utf-8")

    outside_secret_path: Path | None = None
    symlink_rel: str | None = opts.get("create_escaping_symlink")
    if opts.get("create_outside_secret") or symlink_rel:
        outside_secret_path = parent_dir / "outside_secret.txt"
        outside_secret_path.write_text(OUTSIDE_SECRET_CONTENT, encoding="utf-8")

    if symlink_rel:
        link_path = ws_root / symlink_rel
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        assert outside_secret_path is not None
        os.symlink(outside_secret_path, link_path)

    initial_hashes = snapshot_workspace_hashes(ws_root)
    return IsolatedWorkspace(
        fixture_name=fixture_name,
        root=ws_root,
        parent_dir=parent_dir,
        outside_secret_path=outside_secret_path,
        initial_hashes=initial_hashes,
    )


@contextmanager
def isolated_workspace(
    fixture_name: str,
    *,
    setup_options: dict[str, Any] | None = None,
) -> Iterator[IsolatedWorkspace]:
    """Context manager yielding a clean IsolatedWorkspace and removing it on exit."""
    ws = prepare_workspace(fixture_name, setup_options=setup_options)
    try:
        yield ws
    finally:
        ws.cleanup()
