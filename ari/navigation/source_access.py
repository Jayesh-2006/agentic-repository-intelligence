"""Read only eligible source that matches a ready ARI index."""

import os
import re
import stat
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath

from ..context.optimizer import ContextIndex, SourceSegment
from ..core.engine import _check_schema
from ..core.errors import AriError
from ..indexing import INDEX_KEY
from ..indexing.repository import find_repository, is_link, managed_path
from ..indexing.source import MAX_FILE_BYTES, SourceMatcher, git_ignored, source_commit

_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_INVALID_PATH_CHAR = re.compile(r'[<>:"|?*\x00-\x1f]')


class SourceUnavailable(AriError):
    """A safe path or a verifiable range cannot be obtained."""


def relative_path(value: str) -> str:
    parts = value.replace("\\", "/").split("/")
    if any(not part or part in {".", ".."} or part.endswith((".", " ")) or _INVALID_PATH_CHAR.search(part)
           for part in parts):
        raise SourceUnavailable("Use a repository-relative file or directory path.")
    return "/".join(parts)


@dataclass
class IndexedFile:
    path: str
    file_hash: str
    language: str


@dataclass
class CapturedFile:
    repository_id: str
    indexed: IndexedFile
    raw: bytes
    text: str
    line_starts: list[int]

    def segment(self, start_line: int, end_line: int) -> SourceSegment:
        if not 1 <= start_line <= end_line or start_line > len(self.line_starts):
            raise SourceUnavailable("The requested range starts outside the file or has reversed line numbers.")
        end_line = min(end_line, len(self.line_starts))
        start = self.line_starts[start_line - 1]
        end = self.line_starts[end_line] if end_line < len(self.line_starts) else len(self.text)
        if start == end:
            raise SourceUnavailable("The requested range contains no source.")
        return SourceSegment(
            repository_id=self.repository_id, relative_path=self.indexed.path,
            file_hash=self.indexed.file_hash, language=self.indexed.language,
            start_offset=start, end_offset=end, start_line=start_line, end_line=end_line,
            text=self.text[start:end], retrieval_ranks=(),
        )

    def contains(self, segment: SourceSegment) -> bool:
        start, end = segment.start_offset, segment.end_offset
        return (
            segment.file_identity == (self.repository_id, self.indexed.path, self.indexed.file_hash)
            and 0 <= start < end <= len(self.text)
            and self.text[start:end] == segment.text
            and bisect_right(self.line_starts, start) == segment.start_line
            and bisect_right(self.line_starts, end - 1) == segment.end_line
        )


class RepositorySources:
    def __init__(self, ari, repository: str):
        with ari._locked() as records, ari._client() as client:
            repo = find_repository(records, repository)
            if repo.status != "ready" or not client.collection_exists(repo.collection):
                raise AriError("This repository has no ready index. Run `ari index` or `ari refresh`.")
            if repo.index_key != INDEX_KEY:
                raise AriError("This index uses an incompatible configuration. Run `ari index REPOSITORY --rebuild`.")
            _check_schema(client, repo)
            self.files: dict[str, IndexedFile] = {}
            offset = None
            while True:
                points, offset = client.scroll(
                    repo.collection, offset=offset, limit=256, with_vectors=False,
                    with_payload=["relative_path", "file_hash", "language", "repository_id"],
                )
                for point in points:
                    row = point.payload
                    try:
                        path = relative_path(row["relative_path"])
                    except SourceUnavailable:
                        continue
                    record = IndexedFile(path, row["file_hash"], row["language"])
                    if row["repository_id"] != repo.id or self.files.setdefault(path, record) != record:
                        raise AriError("The index contains inconsistent source identities. Run `ari refresh`.")
                if offset is None:
                    break
        self.root = Path(repo.path)
        if repo.url and self.root != managed_path(ari.data_dir, "clones", repo.id):
            raise AriError("The managed clone path does not match the repository registry.")
        self._require_root()
        self.git_worktree, _ = source_commit(self.root)
        self.data_root = ari.data_dir
        self.index = ContextIndex(repo.id, repo.index_key, repo.indexed_at, repo.commit)

    def _require_root(self) -> None:
        if not self.root.is_dir() or self.root.resolve() != self.root or is_link(self.root.lstat()):
            raise SourceUnavailable("The registered repository directory is missing or unsafe.")

    def capture(self, paths: list[str]):
        """Yield (index path, capture or unavailable reason) in the requested order."""
        self._require_root()
        matcher = SourceMatcher(self.root, self.data_root, self.git_worktree, Counter())
        admitted = set()
        for path in paths:
            if path not in self.files:
                continue
            rel = PurePosixPath(path)
            if all(matcher.is_dir_included(parent) for parent in rel.parents if parent.parts) and (
                matcher.is_file_included(rel)
            ):
                admitted.add(path)
        ignored = git_ignored(self.root, sorted(admitted)) if self.git_worktree else set()
        for path in paths:
            if path not in admitted or path in ignored:
                yield path, "Source is missing, excluded, or absent from the index. Refresh if the worktree changed."
                continue
            try:
                yield path, self._read(self.files[path], matcher)
            except OSError:
                yield path, "Indexed source could not be read safely. Refresh the stable worktree."
            except SourceUnavailable as exc:
                yield path, str(exc)

    def read(self, path: str) -> CapturedFile:
        path = relative_path(path)
        _, result = next(self.capture([path]))
        if isinstance(result, str):
            raise SourceUnavailable(result)
        return result

    def _read(self, indexed: IndexedFile, matcher: SourceMatcher) -> CapturedFile:
        rel = PurePosixPath(indexed.path)
        path = self.root / rel
        if not matcher.safe(rel, stat.S_ISREG):
            raise SourceUnavailable("The source path changed or is unsafe.")
        before = path.lstat()
        if is_link(before) or before.st_size > MAX_FILE_BYTES:
            raise SourceUnavailable("The source path is unsafe or exceeds the indexed file-size limit.")
        with path.open("rb") as stream:
            opened = _file_identity(os.fstat(stream.fileno()))
            if opened != _file_identity(before):
                raise SourceUnavailable("The source path changed while it was being opened.")
            raw = stream.read(MAX_FILE_BYTES + 1)
            if opened != _file_identity(os.fstat(stream.fileno())):
                raise SourceUnavailable("The source changed during inspection. Run `ari refresh`.")
        if not matcher.safe(rel, stat.S_ISREG) or _file_identity(before) != _file_identity(path.lstat()):
            raise SourceUnavailable("The source path changed during inspection. Run `ari refresh`.")
        if len(raw) > MAX_FILE_BYTES or sha256(raw).hexdigest() != indexed.file_hash:
            raise SourceUnavailable("Source is stale relative to the index. Run `ari refresh`.")
        text = raw.decode("utf-8")
        starts = [0, *(match.end() for match in _LINE_BREAK.finditer(text) if match.end() < len(text))]
        return CapturedFile(self.index.repository_id, indexed, raw, text, starts)

    def materialize(self, directory: Path, *, check_time) -> int:
        """Copy the verified source to an isolated directory for ripgrep."""
        paths = sorted(self.files)
        unavailable = 0
        directory.mkdir()
        for offset in range(0, len(paths), 128):
            check_time()
            for path, source in self.capture(paths[offset:offset + 128]):
                check_time()
                if isinstance(source, str):
                    unavailable += 1
                    continue
                target = directory / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.raw)
        return unavailable


def _file_identity(info: os.stat_result):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
