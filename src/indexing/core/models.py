"""Language-independent text chunks captured from a repository."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    file: str
    start_offset: int
    end_offset: int
    start_line: int
    end_line: int
    start_column: int
    end_column: int
    text: str
    title: str | None = None
