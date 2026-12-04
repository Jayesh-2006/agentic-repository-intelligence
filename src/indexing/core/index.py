"""Build and reopen immutable, language-independent repository snapshots."""

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

from .github_importer import GitHubRevision
from .models import Chunk
from .text import line_starts, text_chunks
from .workspace import LocalRepository, validate_relative_path, validate_text

INDEX_VERSION = 5


def _source_hash(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class IndexedFile:
    source: str
    sha256: str

    def lines(self) -> io.StringIO:
        return io.StringIO(self.source, newline="")

    @cached_property
    def line_offsets(self) -> tuple[int, ...]:
        return line_starts(self.source)


def _index_file(path: str, source: str) -> IndexedFile:
    validate_relative_path(path)
    validate_text(source)
    return IndexedFile(source, _source_hash(source))


@dataclass(frozen=True)
class IndexStatus:
    added: list[str]
    modified: list[str]
    removed: list[str]
    unreadable: list[str]


@dataclass(frozen=True)
class RepositoryIndex:
    root: Path
    identity: str
    files: dict[str, IndexedFile]
    skipped: dict[str, str]
    chunks: list[Chunk]
    github: GitHubRevision | None = None

    @cached_property
    def ranker(self):
        """Build BM25 once for this captured snapshot."""
        from ...retrieval.search import _build_ranker
        return _build_ranker(self)

    @classmethod
    def build(cls, repository: LocalRepository, *, github: GitHubRevision | None = None) -> "RepositoryIndex":
        files, skipped, chunks = {}, {}, []
        for path in repository.files():
            try:
                file = _index_file(path, repository.read_text(path))
            except (OSError, ValueError) as exc:
                skipped[path] = str(exc)
                continue
            files[path] = file
            chunks.extend(text_chunks(path, file.source))
        identity = github.identity if github else repository.identity
        return cls(repository.root, identity, files, skipped, chunks, github)

    def status(self) -> IndexStatus:
        repository = LocalRepository.open(self.root)
        added, modified, unreadable = [], [], []
        paths = set(repository.files())
        for path in sorted(paths):
            try:
                source = repository.read_text(path)
            except (OSError, ValueError):
                if path in self.files or path not in self.skipped:
                    unreadable.append(path)
                continue
            previous = self.files.get(path)
            if previous is None:
                added.append(path)
            elif previous.sha256 != _source_hash(source):
                modified.append(path)
        return IndexStatus(added, modified, sorted(self.files.keys() - paths), unreadable)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {
            "version": INDEX_VERSION, "root": str(self.root), "identity": self.identity,
            "files": {path: asdict(file) for path, file in self.files.items()},
            "skipped": self.skipped, "github": asdict(self.github) if self.github else None,
        }
        for name, data in (("files.json", manifest), ("chunks.json", [asdict(c) for c in self.chunks])):
            with (directory / name).open("x", encoding="utf-8") as output:
                json.dump(data, output, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> "RepositoryIndex":
        manifest = path / "files.json"
        if not path.is_dir() or not manifest.is_file():
            raise ValueError(f"Unsupported index format in {path}. Rebuild the index; existing snapshots are not migrated.")
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != INDEX_VERSION:
                raise ValueError("Unsupported snapshot version.")
            root = Path(data["root"])
            if not root.is_absolute():
                raise ValueError("Snapshot source root must be absolute.")
            files = {}
            for name, captured in data["files"].items():
                file = _index_file(name, captured["source"])
                if file.sha256 != captured["sha256"]:
                    raise ValueError("Captured source hash does not match its text.")
                files[name] = file
            chunks = [Chunk(**entry) for entry in json.loads((path / "chunks.json").read_text(encoding="utf-8"))]
            expected = [chunk for name, file in files.items() for chunk in text_chunks(name, file.source)]
            if chunks != expected:
                raise ValueError('Chunks do not match the complete captured source ranges.')
            revision = GitHubRevision(**data["github"]) if data.get("github") else None
            return cls(root, revision.identity if revision else data["identity"], files,
                       data["skipped"], chunks, revision)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Invalid version-5 index in {path}. Rebuild the index. {exc}") from exc
