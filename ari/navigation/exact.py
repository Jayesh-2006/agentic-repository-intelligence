"""Bounded literal ripgrep search on ARI's verified source snapshot."""

import asyncio
import json
import shutil
from pathlib import Path

from .source_access import SourceUnavailable

MAX_MATCHES = 16


async def literal_matches(root: Path, pattern: str):
    executable = shutil.which("rg")
    if not executable:
        raise SourceUnavailable("ripgrep is unavailable. Install rg or use hybrid search and source inspection.")
    if not pattern or any(char in pattern for char in "\r\n\0"):
        raise SourceUnavailable("Enter a single-line literal search pattern.")
    try:
        process = await asyncio.create_subprocess_exec(
            executable, "--no-config", "--json", "--encoding", "none", "--fixed-strings", "--case-sensitive",
            "--no-ignore", "--hidden", "--regexp", pattern, "--max-count", "8",
            "--max-columns", "512", "--", ".", cwd=root,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
    except (OSError, NotImplementedError):
        raise SourceUnavailable("ripgrep could not start on this system.") from None
    matches = []
    try:
        while line := await process.stdout.readline():
            row = json.loads(line)
            if row["type"] != "match":
                continue
            data = row["data"]
            path = data["path"].get("text")
            if path is None:
                continue
            path = path.replace("\\", "/").removeprefix("./")
            matches.extend(
                (path, data["absolute_offset"] + item["start"]) for item in data["submatches"]
            )
            if len(matches) >= MAX_MATCHES:
                return matches[:MAX_MATCHES], True
        if await process.wait() not in {0, 1}:
            raise SourceUnavailable("ripgrep could not search the indexed source.")
    except (KeyError, ValueError, OSError):
        raise SourceUnavailable("ripgrep returned unreadable results.") from None
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.communicate()
    return matches, False
