"""Discover and read text files in a local repository."""

import os
import re
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INDEX_DIR = PROJECT_ROOT / "data" / "indices"
IMPORTED_REPOS_DIR = PROJECT_ROOT / "data" / "repos"

_GENERATED_DIRECTORIES = {INDEX_DIR, IMPORTED_REPOS_DIR,
                          *(PROJECT_ROOT / 'data' / name for name in ('tools', 'analysis', 'evaluations', 'cache'))}
_IGNORED_DIRECTORIES = {
    ".ari", ".git", ".hg", ".svn", ".venv", "venv", ".tox", ".nox", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "node_modules", "vendor",
    "build", "dist", "target", "coverage", ".cache",
}
_MAX_FILE_BYTES = 1024 * 1024
_PROTECTED_NAMES = {'secrets.toml', 'credentials.json', 'credentials',
                    'id_rsa', 'id_dsa', 'id_ecdsa', 'id_ed25519'}
_PRIVATE_KEY = re.compile(r'-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----')


def _is_ignored_directory(path: Path) -> bool:
    return path.name.lower() in _IGNORED_DIRECTORIES or path in _GENERATED_DIRECTORIES


def validate_relative_path(relative_path: str) -> None:
    parts = relative_path.split('/')
    if any(part in {'', '.', '..'} for part in parts) or any(
        char in relative_path for char in ('\\', ':', '\0')
    ):
        raise ValueError('Expected a repository-relative POSIX path.')
    if os.name == 'nt' and any(part.endswith(('.', ' ')) for part in parts):
        raise ValueError('Invalid Windows path component.')
    if any(part.lower() in _IGNORED_DIRECTORIES for part in parts[:-1]):
        raise ValueError('Path is in an excluded directory.')
    name = parts[-1].lower()
    if (name == '.env' or name.startswith('.env.') or name in _PROTECTED_NAMES
            or Path(name).suffix in {'.pem', '.key', '.p12', '.pfx'}):
        raise ValueError('Protected credential or key file is excluded.')


def validate_text(source: str) -> None:
    if not isinstance(source, str):
        raise ValueError('Captured source must be UTF-8 text.')
    if len(source.encode('utf-8')) > _MAX_FILE_BYTES:
        raise ValueError('Repository file exceeds 1 MiB.')
    if '\0' in source or any(ord(char) < 32 and char not in '\t\r\n\f' for char in source):
        raise ValueError('Binary/control-byte content is excluded.')
    if source.startswith(('%PDF-', 'PK\x03\x04')):
        raise ValueError('Binary document extraction is not supported.')
    if _PRIVATE_KEY.search(source):
        raise ValueError('Private-key material is excluded.')


def _entry_stat(path: Path) -> os.stat_result:
    info = path.lstat()
    attributes = getattr(info, "st_file_attributes", 0)
    if stat.S_ISLNK(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Repository paths cannot follow links: {path}")
    return info


@dataclass(frozen=True)
class LocalRepository:
    root: Path

    @classmethod
    def open(cls, path: str | Path) -> "LocalRepository":
        root = Path(path).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(f"Repository path must be a directory: {root}")
        return cls(root)

    @property
    def identity(self) -> str:
        return os.path.normcase(str(self.root))

    def files(self) -> Iterator[str]:
        """Yield regular-file candidates; content checks record skipped-file reasons."""
        for directory, directories, filenames in os.walk(self.root):
            parent = Path(directory)
            allowed = []
            for name in sorted(directories):
                path = parent / name
                if _is_ignored_directory(path):
                    continue
                try:
                    if stat.S_ISDIR(_entry_stat(path).st_mode):
                        allowed.append(name)
                except (OSError, ValueError):
                    continue
            directories[:] = allowed

            for name in sorted(filenames):
                path = parent / name
                try:
                    info = _entry_stat(path)
                except (OSError, ValueError):
                    continue
                if stat.S_ISREG(info.st_mode):
                    yield path.relative_to(self.root).as_posix()

    def read_text(self, relative_path: str) -> str:
        """Read UTF-8 text of any extension, enforcing the repository boundary."""
        validate_relative_path(relative_path)
        parts = relative_path.split("/")

        path = self.root
        for directory in parts[:-1]:
            path /= directory
            if _is_ignored_directory(path):
                raise ValueError(f"Path is in an excluded directory: {relative_path}")
            if not stat.S_ISDIR(_entry_stat(path).st_mode):
                raise NotADirectoryError(path)

        path /= parts[-1]
        info = _entry_stat(path)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('Expected a regular repository file.')
        if info.st_size > _MAX_FILE_BYTES:
            raise ValueError('Repository file exceeds 1 MiB.')
        with path.open("rb") as file:
            data = file.read(_MAX_FILE_BYTES + 1)
        if len(data) > _MAX_FILE_BYTES:
            raise ValueError(f"Repository file exceeds 1 MiB: {relative_path}")
        source = data.decode('utf-8')
        validate_text(source)
        return source
