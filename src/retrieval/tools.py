"""Read exact captured text and find literal candidate references."""

from dataclasses import dataclass
from fnmatch import fnmatchcase

from ..indexing.core.index import IndexedFile, RepositoryIndex
from ..indexing.core.text import position, range_positions
from ..indexing.core.workspace import validate_relative_path

MAX_EXCERPT_CHARS = 6_000


@dataclass(frozen=True)
class SourceExcerpt:
    path: str
    start_line: int
    end_line: int
    sha256: str
    text: str
    start_offset: int
    end_offset: int
    start_column: int
    end_column: int
    url: str | None = None


@dataclass(frozen=True)
class TextReference:
    path: str
    line: int
    column: int
    start_offset: int
    end_offset: int
    text: str


def find_files(index: RepositoryIndex, pattern: str = "*") -> list[str]:
    return [path for path in sorted(index.files) if fnmatchcase(path, pattern)]


def find_references(index: RepositoryIndex, text: str, *, pattern: str = "*", limit: int = 100) -> list[TextReference]:
    """Literal, case-sensitive occurrences; these are not resolved code relationships."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Reference text must contain non-whitespace characters.")
    if type(limit) is not int or limit < 1:
        raise ValueError('Reference limit must be a positive integer.')
    references = []
    for path in find_files(index, pattern):
        file = index.files[path]
        start = file.source.find(text)
        while start >= 0:
            line, column = position(file.line_offsets, start)
            preview = file.source[max(0, start - 60):min(len(file.source), start + len(text) + 120)]
            references.append(TextReference(path, line, column, start, start + len(text), preview))
            if len(references) >= limit:
                return references
            start = file.source.find(text, start + 1)
    return references


def read_excerpt(index: RepositoryIndex, path: str, start_line: int | None = None,
                 end_line: int | None = None, *, start_offset: int | None = None,
                 end_offset: int | None = None) -> SourceExcerpt:
    """Lines are inclusive and 1-based; character offsets are 0-based, end-exclusive."""
    file = _indexed_file(index, path)
    if start_offset is not None or end_offset is not None:
        if start_line is not None or end_line is not None:
            raise ValueError("Choose either line ranges or character offsets, not both.")
        if type(start_offset) is not int or type(end_offset) is not int:
            raise ValueError("Both character offsets must be integers.")
        start, end = start_offset, end_offset
        if not 0 <= start < end <= len(file.source):
            raise ValueError("Character range must be nonempty and inside the captured source.")
    else:
        if type(start_line) is not int or type(end_line) is not int or not 1 <= start_line <= end_line:
            raise ValueError("Line ranges are inclusive and start at line 1.")
        count = sum(1 for _ in file.lines())
        if end_line > count:
            raise ValueError(f"Line {end_line} is past the end of {path} ({count} lines).")
        start = file.line_offsets[start_line - 1]
        end = file.line_offsets[end_line] if end_line < len(file.line_offsets) else len(file.source)
    if end - start > MAX_EXCERPT_CHARS:
        raise ValueError(f"Capture at most {MAX_EXCERPT_CHARS} characters. Use start_offset/end_offset for a smaller source window.")
    first, last, first_column, last_column = range_positions(file.line_offsets, start, end)
    url = index.github.source_url(path, first, last) if index.github else None
    return SourceExcerpt(path, first, last, file.sha256, file.source[start:end],
                         start, end, first_column, last_column, url)


def validate_excerpt(index: RepositoryIndex, excerpt: SourceExcerpt) -> None:
    expected = read_excerpt(index, excerpt.path, start_offset=excerpt.start_offset, end_offset=excerpt.end_offset)
    if excerpt != expected:
        raise ValueError("Source excerpt does not match the captured snapshot.")


def _indexed_file(index: RepositoryIndex, path: str) -> IndexedFile:
    validate_relative_path(path)
    try:
        return index.files[path]
    except KeyError:
        raise ValueError(f"File is absent from the index: {path}") from None
