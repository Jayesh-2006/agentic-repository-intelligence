"""Exact character ranges and physical source locations, without syntax analysis."""

from bisect import bisect_right
import re

from .models import Chunk

CHUNK_SIZE = 3_000
CHUNK_OVERLAP = 300
_WHITESPACE = re.compile(r"\s+")


def line_starts(source: str) -> tuple[int, ...]:
    return (0, *(match.end() for match in re.finditer(r"\r\n|\r|\n", source)))


def position(starts: tuple[int, ...], offset: int) -> tuple[int, int]:
    row = bisect_right(starts, offset) - 1
    return row + 1, offset - starts[row] + 1


def range_positions(starts: tuple[int, ...], start: int, end: int) -> tuple[int, int, int, int]:
    first_line, first_column = position(starts, start)
    last_line, last_column = position(starts, max(start, end - 1))
    return first_line, last_line, first_column, last_column + (end > start)


def text_chunks(path: str, source: str, *, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Prefer common text boundaries; keep exact, bounded, overlapping slices."""
    if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("Chunk size must be positive and overlap smaller than the size.")
    starts = line_starts(source)
    chunks = []
    start = 0
    while start < len(source):
        end = min(start + size, len(source))
        if end < len(source):
            for separator in ("\r\n\r\n", "\n\n", "\r\r", "\n", "\r"):
                boundary = source.rfind(separator, start + size // 2, end)
                if boundary >= 0:
                    end = boundary + len(separator)
                    break
            else:
                boundaries = list(_WHITESPACE.finditer(source, start + size // 2, end))
                if boundaries:
                    end = boundaries[-1].end()
        text = source[start:end]
        if text.strip():
            first, last, first_column, last_column = range_positions(starts, start, end)
            title = next((line.strip()[:160] for line in text.splitlines() if line.strip()), None)
            chunks.append(Chunk(f"{path}#{start}:{end}", path, start, end, first, last,
                                first_column, last_column, text, title))
        if end == len(source):
            break
        start = max(start + 1, end - overlap)
    return chunks
