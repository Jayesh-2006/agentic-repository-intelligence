"""Publish complete index snapshots and resolve the active snapshot."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import TYPE_CHECKING

from .workspace import _entry_stat

if TYPE_CHECKING:
    from .index import RepositoryIndex


_ACTIVE = ".active"
_DIRECTORY_NAME = re.compile(r"[A-Za-z0-9_-]{1,96}")
_SNAPSHOT_FILES = ("files.json", "chunks.json")
_LEGACY_FILES = ("symbols.json", "graph.json", "chunks.json")
# save writes these small fields before the captured source and analysis.
_MANIFEST_HEADER = re.compile(
    rb'^\{\s*"version"\s*:\s*\d+\s*,\s*"root"\s*:\s*("(?:[^"\\]|\\.)*")'
    rb'\s*,\s*"identity"\s*:\s*("(?:[^"\\]|\\.)*")'
)
_GITHUB_IDENTITY = re.compile(r"github:([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@([0-9a-fA-F]{40})")


def _snapshot_prefix(index: RepositoryIndex) -> str:
    revision = index.github
    label = revision.slug if revision is not None else index.root.name
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", label).strip("-_")[:56] or "repository"
    return f"{name}-{revision.commit[:12]}-" if revision is not None else f"{name}-"


def _discard_incomplete_snapshot(directory: Path) -> None:
    try:
        if directory.resolve() == directory:
            for name in _SNAPSHOT_FILES:
                (directory / name).unlink(missing_ok=True)
            directory.rmdir()
    except (OSError, RuntimeError):
        pass


def save_active_index(index: RepositoryIndex, index_dir: Path) -> Path:
    """Write a new index directory before atomically publishing its basename."""
    storage = index_dir.expanduser().resolve()
    storage.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=_snapshot_prefix(index), dir=storage)).resolve()
    if directory.parent != storage:
        raise ValueError("Snapshot directory must stay inside index storage.")
    try:
        index.save(directory)
    except BaseException:
        _discard_incomplete_snapshot(directory)
        raise

    _write_active(storage, directory.name)
    return directory


def _write_active(storage: Path, name: str) -> None:
    pending_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="ascii", dir=storage, prefix=".active-", suffix=".tmp", delete=False
        ) as pending:
            pending_path = Path(pending.name)
            pending.write(name)
            pending.flush()
            os.fsync(pending.fileno())
        os.replace(pending_path, storage / _ACTIVE)
    finally:
        if pending_path is not None:
            try:
                pending_path.unlink(missing_ok=True)
            except OSError:
                pass


def list_saved_indices(index_dir: Path) -> list[tuple[Path, str]]:
    """List complete snapshots in order from most recently written to oldest."""
    storage = index_dir.expanduser().resolve()
    try:
        directories = list(storage.iterdir())
    except FileNotFoundError:
        return []

    snapshots = []
    for directory in directories:
        if not _DIRECTORY_NAME.fullmatch(directory.name):
            continue
        try:
            modified = _snapshot_mtime(directory)
            label = _snapshot_label(directory)
        except (OSError, ValueError):
            continue
        snapshots.append((modified, directory, label))
    snapshots.sort(key=lambda snapshot: (-snapshot[0], snapshot[1].name))
    return [(directory, label) for _, directory, label in snapshots]


def activate_index(snapshot: Path, index_dir: Path) -> None:
    """Select a complete saved snapshot without rebuilding it."""
    storage = index_dir.expanduser().resolve()
    selection = snapshot.expanduser()
    if selection.parent.resolve() != storage or not _DIRECTORY_NAME.fullmatch(selection.name):
        raise ValueError("Snapshot must be a directory directly inside index storage.")
    directory = storage / selection.name
    _snapshot_mtime(directory)
    _write_active(storage, directory.name)


def snapshot_source(snapshot: Path):
    """Read source provenance to rebuild a snapshot without migrating its index."""
    from .github_importer import GitHubRevision
    data = json.loads(_manifest_path(snapshot).read_text(encoding='utf-8'))
    revision = GitHubRevision(**data['github']) if data.get('github') else None
    root = Path(data['root'])
    if revision:
        from .workspace import LocalRepository
        repository = LocalRepository.open(root)
        # Older formats did not enumerate arbitrary text extensions. Validate the
        # source they captured; newly eligible files are handled by the rebuild.
        changed = False
        for path, captured in data['files'].items():
            actual = hashlib.sha256(repository.read_text(path).encode('utf-8')).hexdigest()
            changed |= actual != captured.get('sha256', hashlib.sha256(captured['source'].encode('utf-8')).hexdigest())
        if changed:
            raise ValueError('Imported GitHub source changed. Import the pinned revision again before rebuilding to preserve source links.')
    return root, revision


def _snapshot_mtime(directory: Path) -> int:
    if not stat.S_ISDIR(_entry_stat(directory).st_mode):
        raise ValueError(f"Snapshot path must be a directory: {directory}")
    modified = []
    names = _SNAPSHOT_FILES if (directory / 'files.json').is_file() else _LEGACY_FILES
    for name in names:
        info = _entry_stat(directory / name)
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            raise ValueError(f"Snapshot is missing a complete {name}: {directory}")
        modified.append(info.st_mtime_ns)
    return max(modified)


def _snapshot_label(directory: Path) -> str:
    manifest = _manifest_path(directory)
    with manifest.open("rb") as file:
        header = _MANIFEST_HEADER.match(file.read(16_384))
    if header is None:
        return directory.name
    try:
        root = Path(json.loads(header[1]))
        identity = json.loads(header[2])
    except ValueError:
        return directory.name

    revision = _GITHUB_IDENTITY.fullmatch(identity)
    if revision is not None:
        slug, commit = revision.groups()
        label = f"{slug} @ {commit[:12]}"
    else:
        label = root.name or str(root)
    return label + (' · rebuild required' if manifest.name != 'files.json' else '')


def _manifest_path(directory: Path) -> Path:
    return directory / ('files.json' if (directory / 'files.json').is_file() else 'symbols.json')


def active_index_path(index_dir: Path) -> Path | None:
    """Find the active snapshot, or return None before one has been published."""
    storage = index_dir.expanduser().resolve()
    pointer = storage / _ACTIVE
    try:
        try:
            mode = _entry_stat(pointer).st_mode
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(mode):
            raise ValueError("Expected a regular pointer file.")
        with pointer.open("rb") as file:
            name = file.read(128).decode("ascii").removesuffix("\n")
        if not _DIRECTORY_NAME.fullmatch(name):
            raise ValueError("Expected a single snapshot directory name.")
        directory = storage / name
        if not stat.S_ISDIR(_entry_stat(directory).st_mode):
            raise ValueError("Snapshot path must be a directory.")
        resolved = directory.resolve(strict=True)
        if resolved.parent != storage:
            raise ValueError("Snapshot directory must stay inside index storage.")
        return resolved
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid active index pointer in {storage}. Rebuild the index. {exc}") from exc
