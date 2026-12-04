"""Import a public GitHub revision as a local source snapshot."""

from dataclasses import dataclass
from http.client import HTTPException
import json
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import tempfile
from typing import BinaryIO
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


_SLUG = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_SHA = re.compile(r"[a-fA-F0-9]{40}")
_SHORT_SHA = re.compile(r"[a-fA-F0-9]{7,40}")
_TIMEOUT = 30
_MIB = 1024 * 1024
_MAX_ARCHIVE_BYTES = 50 * _MIB
_MAX_EXTRACTED_BYTES = 200 * _MIB
_MAX_MEMBERS = 25_000
_WINDOWS_FORBIDDEN = set('<>:"\\|?*')


class GitHubImportError(ValueError):
    """A public GitHub repository could not be imported."""


def _canonical_slug(slug: str) -> str:
    if (
        not isinstance(slug, str)
        or not _SLUG.fullmatch(slug)
        or {".", ".."}.intersection(slug.split("/"))
    ):
        raise GitHubImportError("Expected a GitHub repository in owner/repo form.")
    return slug.lower()


@dataclass(frozen=True)
class GitHubRevision:
    slug: str
    commit: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "slug", _canonical_slug(self.slug))
        if not isinstance(self.commit, str) or not _SHA.fullmatch(self.commit):
            raise GitHubImportError("Expected a full 40-character GitHub commit SHA.")
        object.__setattr__(self, "commit", self.commit.lower())

    @property
    def repository_url(self) -> str:
        return f"https://github.com/{self.slug}"

    @property
    def identity(self) -> str:
        return f"github:{self.slug}@{self.commit}"

    def source_url(self, path: str, start_line: int, end_line: int) -> str:
        if "\\" in path or any(part in {"", ".", ".."} for part in path.split("/")):
            raise ValueError("Expected a repository-relative source path.")
        if start_line < 1 or end_line < start_line:
            raise ValueError("Source line ranges are inclusive and start at line 1.")
        anchor = f"L{start_line}" if start_line == end_line else f"L{start_line}-L{end_line}"
        return f"{self.repository_url}/blob/{self.commit}/{quote(path)}#{anchor}"


@dataclass(frozen=True)
class ImportedRepository:
    root: Path
    revision: GitHubRevision


def _parse_repository(value: str, ref: str | None) -> tuple[str, str, str | None]:
    raw = value.strip().rstrip("/")
    try:
        url = urlsplit(raw)
    except ValueError as exc:
        raise GitHubImportError("Expected owner/repo or an HTTPS GitHub URL.") from exc

    url_ref = None
    commit_prefix = None
    if url.netloc or url.scheme:
        if url.scheme != "https" or url.netloc.lower() not in {"github.com", "www.github.com"}:
            raise GitHubImportError("Expected owner/repo or an HTTPS GitHub URL.")
        parts = url.path.removeprefix("/").split("/")
        if len(parts) == 4 and parts[2] in {"tree", "commit"}:
            url_ref = unquote(parts[3])
            if "/" in url_ref:
                raise GitHubImportError("Use --ref for a branch or tag containing a slash.")
            if parts[2] == "commit":
                if not _SHORT_SHA.fullmatch(url_ref):
                    raise GitHubImportError("Expected a hexadecimal GitHub commit SHA in the URL.")
                commit_prefix = url_ref.lower()
        elif len(parts) != 2:
            raise GitHubImportError("Use a repository, branch, tag, or commit URL from GitHub.")
        slug = "/".join(parts[:2])
    else:
        slug = raw

    if slug.lower().endswith(".git"):
        slug = slug[:-4]
    revision_ref = ref if ref is not None else (url_ref or "HEAD")
    if ref is not None:
        commit_prefix = None
    if _SHA.fullmatch(revision_ref):
        commit_prefix = revision_ref.lower()
    if any(part in {"", ".", ".."} for part in revision_ref.split("/")) or any(
        char.isspace() or ord(char) < 32 for char in revision_ref
    ):
        raise GitHubImportError("Expected a valid GitHub branch, tag, or commit in --ref.")
    return _canonical_slug(slug), revision_ref, commit_prefix


def _request(url: str, accept: str):
    request = Request(url, headers={"User-Agent": "Ari-GitHub-Importer/1.0", "Accept": accept})
    return urlopen(request, timeout=_TIMEOUT)


def _resolve_revision(slug: str, ref: str, commit_prefix: str | None) -> GitHubRevision:
    url = f"https://api.github.com/repos/{slug}/commits/{quote(ref, safe='')}"
    with _request(url, "application/vnd.github+json") as response:
        data = response.read(_MIB + 1)
    if len(data) > _MIB:
        raise GitHubImportError("GitHub commit response exceeded 1 MiB.")
    try:
        metadata = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise GitHubImportError("GitHub returned invalid commit metadata.") from exc
    if not isinstance(metadata, dict):
        raise GitHubImportError("GitHub returned invalid commit metadata.")
    revision = GitHubRevision(slug, metadata.get("sha"))
    if commit_prefix is not None and not revision.commit.startswith(commit_prefix):
        raise GitHubImportError("GitHub returned a different commit than the one requested.")
    return revision


def _download_archive(revision: GitHubRevision, archive: BinaryIO) -> None:
    url = f"https://codeload.github.com/{revision.slug}/zip/{revision.commit}"
    remaining = _MAX_ARCHIVE_BYTES
    with _request(url, "application/zip") as response:
        while block := response.read(_MIB):
            remaining -= len(block)
            if remaining < 0:
                raise GitHubImportError("GitHub ZIP archive exceeded 50 MiB.")
            archive.write(block)
    archive.seek(0)


def _archive_parts(name: str) -> tuple[str, ...]:
    parts = tuple(name.removesuffix("/").split("/"))
    if len(parts) > 100 or any(
        not part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
        or any(char in _WINDOWS_FORBIDDEN or ord(char) < 32 for char in part)
        for part in parts
    ):
        raise GitHubImportError(f"Unsafe path in GitHub ZIP archive: {name!r}")
    return parts


def _extract_archive(file: BinaryIO, staged: Path) -> None:
    with ZipFile(file) as archive:
        members = archive.infolist()
        if not members or len(members) > _MAX_MEMBERS:
            raise GitHubImportError("GitHub ZIP archive has an unsupported number of entries.")
        if sum(member.file_size for member in members) > _MAX_EXTRACTED_BYTES:
            raise GitHubImportError("Extracted GitHub archive would exceed 200 MiB.")

        top = _archive_parts(members[0].orig_filename)[0]
        directories = {()}
        entries = set()
        spellings = {}
        for member in members:
            folder, *components = _archive_parts(member.orig_filename)
            if folder != top or (not components and not member.is_dir()):
                raise GitHubImportError("GitHub ZIP archive must have a single source directory.")
            path = tuple(components)
            if path in entries:
                raise GitHubImportError(f"Duplicate path in GitHub ZIP archive: {member.filename!r}")
            entries.add(path)
            mode = stat.S_IFMT(member.external_attr >> 16)
            if mode == stat.S_IFLNK:
                continue
            if mode not in {0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG}:
                raise GitHubImportError(f"Unsupported ZIP entry: {member.filename!r}")

            for depth in range(1, len(path) + 1):
                part = path[:depth]
                key = tuple(component.casefold() for component in part)
                if spellings.setdefault(key, part) != part:
                    raise GitHubImportError(f"Case-conflicting path in GitHub ZIP archive: {member.filename!r}")
                if (depth < len(path) or member.is_dir()) and part not in directories:
                    if len(directories) >= _MAX_MEMBERS:
                        raise GitHubImportError("GitHub ZIP archive contains too many directories.")
                    staged.joinpath(*part).mkdir()
                    directories.add(part)
            if not member.is_dir():
                with archive.open(member) as content, staged.joinpath(*path).open("xb") as output:
                    shutil.copyfileobj(content, output)


def _extract_snapshot(revision: GitHubRevision, repos_dir: Path) -> Path:
    repos_dir = repos_dir.expanduser().resolve()
    repos_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{revision.slug.replace('/', '-')[:40]}-{revision.commit[:12]}-"
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=repos_dir)).resolve()
    if directory.parent != repos_dir:
        raise GitHubImportError("GitHub snapshot directory must stay inside repository storage.")
    staged = directory / ".extracting"
    source = directory / "source"
    try:
        staged.mkdir()
        with tempfile.TemporaryFile(dir=directory) as archive:
            _download_archive(revision, archive)
            _extract_archive(archive, staged)
        if staged.resolve().parent != directory or source.resolve().parent != directory or source.exists():
            raise GitHubImportError("Unexpected path in GitHub snapshot storage.")
        staged.rename(source)
    except BaseException:
        if directory.resolve() == directory and directory.is_dir():
            shutil.rmtree(directory)
        raise
    return source


def import_github_repo(url_or_slug: str, *, repos_dir: Path, ref: str | None = None) -> ImportedRepository:
    """Resolve a public GitHub ref and unpack its commit into a fresh directory."""
    slug, requested_ref, commit_prefix = _parse_repository(url_or_slug, ref)
    try:
        # A full commit already identifies an immutable archive. Avoid an
        # unnecessary API request (and its shared unauthenticated rate limit).
        revision = (GitHubRevision(slug, requested_ref) if _SHA.fullmatch(requested_ref)
                    else _resolve_revision(slug, requested_ref, commit_prefix))
        return ImportedRepository(_extract_snapshot(revision, repos_dir), revision)
    except (OSError, HTTPException, BadZipFile, RuntimeError) as exc:
        raise GitHubImportError(f"Could not import {slug} at {requested_ref}: {exc}") from exc
