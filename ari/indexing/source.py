"""Select and capture repository text through CocoIndex LocalFS."""

import os
import re
import stat
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePath

from cocoindex.connectors import localfs
from cocoindex.resources.file import PatternFilePathMatcher
from pathspec import GitIgnoreSpec

from ..core import AriError
from .repository import git, is_link

MAX_FILE_BYTES = 512 * 1024
_EXTENSIONS = """
    asm bash bat c cc cfg clj cmake conf cpp cs css cts cu cxx dart djot editorconfig
    erl ex exs fish fs fsi fsx gitattributes gitignore go gql gradle graphql groovy h hh hpp
    htm html hxx ini java jl js json json5 jsonc jsx kt kts lua m mak markdown md mdx mjs
    mk ml mli mm mts nix php pl pm proto ps1 psd1 psm1 py pyi r rb rs rst sass scala scss sh
    sol sql svelte swift tf tfvars.example toml ts tsx txt v vb vue xml yaml yml zig zsh
""".split()
_NAMES = [
    "CMakeLists.txt", "Dockerfile", "Gemfile", "Jenkinsfile", "LICENSE", "Makefile", "Rakefile",
    "README", "CHANGELOG", "CONTRIBUTING", "COPYING", "NOTICE", "AUTHORS", ".editorconfig", ".gitignore",
    ".gitattributes", "Dockerfile.*", "*.env.example",
    "go.mod", "go.work", "meson.build", "meson.options", "requirements.in",
]
_GENERATED_DIRS = set("""
    .git .hg .svn .ari .aws .azure .codex .gradle .idea .kube .mypy_cache .next .nuxt
    .pnpm-store .pytest_cache .ruff_cache .ssh .terraform .tox .turbo .uv-cache .uv-python .venv
    __pycache__ _build bower_components build coverage dist node_modules site-packages target venv vendor
""".split())
_SECRET_OR_GENERATED = re.compile(
    r"(?:^\.env(?:\.|$)|^(?:\.netrc|_netrc|\.npmrc|\.pypirc|\.git-credentials|\.yarnrc(?:\.yml)?|"
    r"authorized_keys|known_hosts|id_(?:rsa|dsa|ed25519|ecdsa)(?:\.|$)|credentials|secrets)(?:\.|$)|"
    r"(?:^|[_.-])(?:credentials?|secrets?|private[_.-]?keys?|service[_.-]?account|access[_.-]?tokens?)"
    r"(?:[_.-]|$)|\.(?:pem|key|p12|pfx|jks|kdbx|keystore)$|"
    r"(?:^|\.)min\.(?:js|css)$|^(?:package-lock\.json|npm-shrinkwrap\.json|pnpm-lock\.yaml|"
    r"composer\.lock|uv\.lock)$)"
)
_BINARY_CONTROL = re.compile(rb"[\x00-\x08\x0b\x0e-\x1f]")
_TEXT_MATCHER = PatternFilePathMatcher(
    included_patterns=[*(f"**/*.{extension}" for extension in _EXTENSIONS), *(f"**/{name.lower()}" for name in _NAMES)]
)


class SourceMatcher:
    def __init__(self, root: Path, data_root: Path, git_worktree: bool, skipped: Counter) -> None:
        self.root = root
        self.data_root = data_root
        self.git_worktree = git_worktree
        self.skipped = skipped
        self.ignore_specs: dict[Path, GitIgnoreSpec] = {}

    def is_dir_included(self, path: PurePath) -> bool:
        full = self.root / path
        return (
            path.name.casefold() not in _GENERATED_DIRS
            and path.as_posix().casefold() != "docs/reference"
            and full != self.data_root
            and self.safe(path, stat.S_ISDIR)
            and not os.path.lexists(full / ".git")
            and not self.ignored(path, directory=True)
        )

    def is_file_included(self, path: PurePath) -> bool:
        name = path.name.casefold()
        if name != ".env.example" and _SECRET_OR_GENERATED.search(name):
            self.skipped["excluded_name"] += 1
            return False
        if not _TEXT_MATCHER.is_file_included(PurePath(path.as_posix().casefold())):
            self.skipped["unsupported_path"] += 1
            return False
        if not self.safe(path, stat.S_ISREG):
            self.skipped["unsafe_or_unavailable"] += 1
            return False
        if self.ignored(path):
            self.skipped["ignored"] += 1
            return False
        return True

    def safe(self, path: PurePath, file_type) -> bool:
        parts = path.parts
        if not parts or path.is_absolute() or any(part in {"..", "."} for part in parts):
            return False
        full = self.root
        try:
            for part in parts[:-1]:
                full /= part
                info = full.lstat()
                if is_link(info) or not stat.S_ISDIR(info.st_mode):
                    return False
            info = (full / parts[-1]).lstat()
            return not is_link(info) and file_type(info.st_mode)
        except OSError:
            return False

    def ignored(self, path: PurePath, *, directory: bool = False) -> bool:
        if self.git_worktree:
            return False
        ignored = False
        for parent in reversed(path.parents):
            if parent not in self.ignore_specs:
                ignore_path = parent / ".gitignore"
                lines = []
                if self.safe(ignore_path, stat.S_ISREG):
                    with (self.root / ignore_path).open("rb") as stream:
                        raw = stream.read(MAX_FILE_BYTES + 1)
                    if len(raw) > MAX_FILE_BYTES:
                        raise AriError("A .gitignore exceeds the supported size limit.")
                    lines = raw.decode("utf-8", errors="surrogateescape").splitlines()
                self.ignore_specs[parent] = GitIgnoreSpec.from_lines(lines)
            local = path.relative_to(parent).as_posix() + ("/" if directory else "")
            match = self.ignore_specs[parent].check_file(local).include
            if match is not None:
                ignored = match
        return ignored


def source_commit(root: Path) -> tuple[bool, str | None]:
    worktree = git("rev-parse", "--is-inside-work-tree", cwd=root)
    if worktree.stdout.strip() != b"true":
        if os.path.lexists(root / ".git"):
            raise AriError("Git cannot read the registered worktree. Check its metadata and permissions.")
        return False, None
    revision = git("rev-parse", "--verify", "HEAD", cwd=root)
    return True, revision.stdout.decode("ascii").strip() if revision.returncode == 0 else None


async def captured_files(matcher: SourceMatcher):
    walker = localfs.walk_dir(matcher.root, recursive=True, path_matcher=matcher)
    candidates = [(name, file) async for name, file in walker.items()]
    ignored = git_ignored(matcher.root, [name for name, _ in candidates]) if matcher.git_worktree else set()
    for name, file in candidates:
        if name in ignored:
            matcher.skipped["ignored"] += 1
            continue
        if not matcher.safe(PurePath(name), stat.S_ISREG):
            matcher.skipped["unsafe_or_unavailable"] += 1
            continue
        before = (matcher.root / name).lstat()
        if before.st_size > MAX_FILE_BYTES:
            matcher.skipped["oversized"] += 1
            continue
        try:
            raw = await file.read(MAX_FILE_BYTES + 1)
        except PermissionError:
            matcher.skipped["unreadable"] += 1
            continue
        if len(raw) > MAX_FILE_BYTES:
            raise AriError("A source file grew during indexing. Refresh the stable worktree.")
        after = (matcher.root / name).lstat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise AriError("A source file changed during indexing. Refresh the stable worktree.")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            matcher.skipped["non_utf8"] += 1
            continue
        if _BINARY_CONTROL.search(raw):
            matcher.skipped["binary"] += 1
            continue
        yield name, (name, text, raw)


def git_ignored(root: Path, names: list[str]) -> set[str]:
    if not names:
        return set()
    paths = b"\0".join(name.encode("utf-8", errors="surrogateescape") for name in names) + b"\0"
    result = git("check-ignore", "--no-index", "-z", "--stdin", cwd=root, data=paths)
    if result.returncode not in {0, 1}:
        raise AriError("Git could not apply this worktree's ignore rules.")
    return {name.decode("utf-8", errors="surrogateescape") for name in result.stdout.split(b"\0") if name}
