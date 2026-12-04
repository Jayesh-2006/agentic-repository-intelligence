"""Repository metadata, Git operations and managed paths."""

import json
import os
import re
import shutil
import stat
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from uuid import uuid4


from ..core import AriError


@dataclass(frozen=True)
class Repository:
    id: str
    name: str
    path: str
    url: str | None = None
    ref: str | None = None
    status: str = "registered"
    commit: str | None = None
    indexed_at: str | None = None
    index_key: str | None = None
    chunks: int = 0

    @property
    def collection(self) -> str:
        return f"ari_{self.id}"


def is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def managed_path(root: Path, directory: str, repo_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", repo_id):
        raise AriError("Invalid repository ID in registry.")
    parent = root / directory
    child = parent / repo_id
    for path in (parent, child):
        try:
            if is_link(path.lstat()):
                raise AriError(f"Managed path contains a link: {path}")
        except FileNotFoundError:
            pass
    if not child.resolve().is_relative_to(root):
        raise AriError("Managed path is outside the ARI data directory.")
    return child


def read_registry(root: Path) -> dict[str, Repository]:
    try:
        with (root / "repositories.json").open(encoding="utf-8") as registry:
            records = [Repository(**row) for row in json.load(registry)]
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise AriError("Cannot read the ARI repository registry.") from exc
    if len({repo.id for repo in records}) != len(records) or any(
        not re.fullmatch(r"[0-9a-f]{32}", repo.id) for repo in records
    ):
        raise AriError("Invalid repository IDs in registry.")
    return {repo.id: repo for repo in records}


def write_registry(root: Path, records: dict[str, Repository]) -> None:
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, prefix="registry-", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump([asdict(repo) for repo in records.values()], stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(root / "repositories.json")
    finally:
        temp.unlink(missing_ok=True)


def find_repository(records: dict[str, Repository], name: str) -> Repository:
    if name in records:
        return records[name]
    matches = [repo for repo in records.values() if repo.name.casefold() == name.casefold()]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise AriError(f"More than one repository is named {name!r}. Use its ID from `ari list`.")
    raise AriError(f"Unknown repository {name!r}. Run `ari list` for registered repositories.")


def git(*args: str, cwd: Path | None = None, data: bytes | None = None, isolated: bool = False):
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    options = []
    if isolated:
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="https")
        options = ["-c", f"core.hooksPath={os.devnull}", "-c", "credential.helper="]
    try:
        return subprocess.run(
            ["git", *options, *args], cwd=cwd, input=data, env=env, capture_output=True, timeout=180
        )
    except FileNotFoundError as exc:
        raise AriError("Git is required. Install Git and put it on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise AriError("Git timed out while accessing the repository.") from exc


def github_url(source: str) -> str:
    try:
        parts = urlsplit(source)
    except ValueError as exc:
        raise AriError("Enter a public GitHub HTTPS URL in owner/repository form.") from exc
    path = parts.path.rstrip("/").removesuffix(".git")
    if (
        parts.scheme != "https"
        or parts.netloc.lower() != "github.com"
        or parts.query
        or parts.fragment
        or not re.fullmatch(r"/[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+", path)
        or path.split("/")[-1] in {".", ".."}
    ):
        raise AriError("Enter a public GitHub HTTPS URL in owner/repository form.")
    return f"https://github.com{path}.git"


def register_repository(
    root: Path, records: dict[str, Repository], source: str | Path, ref: str | None
) -> Repository:
    repo_id = uuid4().hex
    if isinstance(source, str) and ("://" in source or source.startswith("git@")):
        url = github_url(source)
        if any(repo.url and repo.url.casefold() == url.casefold() and repo.ref == ref for repo in records.values()):
            raise AriError("This GitHub repository and ref are already registered.")
        destination = managed_path(root, "clones", repo_id)
        destination.parent.mkdir(exist_ok=True)
        options = ["--branch", ref] if ref else []
        try:
            result = git(
                "clone", "--depth", "1", "--no-recurse-submodules", *options,
                "--", url, str(destination), isolated=True,
            )
            if result.returncode:
                raise AriError("GitHub clone failed. Check network access, repository visibility and the branch or tag.")
            return Repository(repo_id, url.rsplit("/", 1)[-1].removesuffix(".git"), str(destination), url, ref)
        except BaseException:
            clean_directory(root, "clones", repo_id)
            raise
    if ref is not None:
        raise AriError("A branch or tag can only be specified for a GitHub clone.")
    try:
        path = Path(source).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise AriError("Local repository path does not exist or cannot be resolved.") from exc
    if not path.is_dir():
        raise AriError("Local repository path must be a directory.")
    if path.is_relative_to(root):
        raise AriError("Register source outside the ARI data directory.")
    if any(Path(repo.path) == path for repo in records.values()):
        raise AriError("This local directory is already registered.")
    return Repository(repo_id, path.name or str(path), str(path))


def clean_directory(root: Path, directory: str, repo_id: str) -> None:
    path = managed_path(root, directory, repo_id)
    if path.exists():
        def retry_readonly(function, entry: str, error: BaseException) -> None:
            if os.name == "nt" and isinstance(error, PermissionError) and function in {os.unlink, os.rmdir}:
                item = Path(entry)
                info = item.lstat()
                if not is_link(info) and item.resolve().is_relative_to(path) and not info.st_mode & stat.S_IWRITE:
                    item.chmod(info.st_mode | stat.S_IWRITE)
                    function(entry)
                    return
            raise error

        shutil.rmtree(path, onexc=retry_readonly)
