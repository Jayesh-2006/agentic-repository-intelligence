"""Rank repository chunks with BM25Plus and locate matching source lines."""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rank_bm25 import BM25Plus

if TYPE_CHECKING:
    from ..indexing.core.index import RepositoryIndex
    from ..indexing.core.models import Chunk


_WORD = re.compile(r"\w+")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_STOPWORDS = set("""
    the a an of to in and or for is are was were be been being how does do did
    what where when why who whom which with that this these those it its on by
    at as into can could should would you u get part from there any yes if done
    doing used using repo repository code file
""".split())


@dataclass(frozen=True)
class SearchHit:
    path: str
    line: int | None
    text: str
    start_line: int | None = None
    end_line: int | None = None
    title: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None


def _build_ranker(index):
    entries: list[tuple[str, str, Chunk | None]] = [
        (chunk.file, chunk.id, chunk) for chunk in index.chunks
    ]
    chunk_paths = {path for path, _, _ in entries}
    entries.extend((path, "", None) for path in index.files.keys() - chunk_paths)
    entries.sort(key=lambda entry: (entry[0], entry[1]))
    corpus = [_chunk_tokens(path, chunk) for path, _, chunk in entries]
    if not any(corpus):
        return entries, None
    return entries, BM25Plus(corpus, k1=1.5, b=0.75, delta=0)


def search(index: RepositoryIndex, query: str, *, limit: int = 10) -> list[SearchHit]:
    phrase = " ".join(query.casefold().split())
    if not phrase:
        raise ValueError("Search query must contain text.")
    if type(limit) is not int or limit < 1:
        raise ValueError("Search limit must be a positive integer.")
    terms = list(dict.fromkeys(_tokenize(query)))
    terms = [term for term in terms if len(term) > 1 and term not in _STOPWORDS] or terms
    entries, model = index.ranker
    if model is None or not terms:
        return []
    weights = {term: model.idf[term] for term in terms if term in model.idf}
    if not weights:
        return []
    scores = model.get_scores(list(weights))
    ranked = sorted((i for i, score in enumerate(scores) if score > 0), key=lambda i: -scores[i])

    hits = []
    seen = set()
    for position in ranked:
        path, _, chunk = entries[position]
        hit = _find_anchor(chunk, phrase, weights) if chunk else SearchHit(path, None, "")
        anchor = (path, hit.start_offset)
        if anchor not in seen:
            seen.add(anchor)
            hits.append(hit)
            if len(hits) == limit:
                break
    return hits


def _chunk_tokens(path: str, chunk: Chunk | None) -> list[str]:
    if chunk is None:
        return _tokenize(f"{path}\n{path}")
    label = chunk.title or chunk.id
    header = f"{label} {path}"
    return _tokenize(f"{header}\n{header}\n{chunk.text}")


def _tokenize(text: str) -> list[str]:
    tokens = []
    for word in _WORD.findall(unicodedata.normalize("NFC", text)):
        whole = word.casefold()
        tokens.append(whole)

        parts = []
        for piece in word.split("_"):
            if piece:
                pieces = _CAMEL.findall(piece) if piece.isascii() else [piece]
                parts.extend(part.casefold() for part in pieces)
        if parts != [whole]:
            tokens.extend(parts)
    return tokens


def _find_anchor(chunk: Chunk, phrase: str, weights: dict[str, float]) -> SearchHit:
    best_line = None
    best_text = ""
    best_rank = (False, 0.0)
    for number, raw in enumerate(io.StringIO(chunk.text, newline=""), chunk.start_line):
        text = raw.strip()
        words = set(_tokenize(text))
        score = sum(weight for term, weight in weights.items() if term in words)
        if score:
            rank = (phrase in " ".join(text.casefold().split()), score)
            if rank > best_rank:
                best_rank = rank
                best_line = number
                best_text = text

    if best_line is None:
        return SearchHit(chunk.file, None, "", chunk.start_line, chunk.end_line,
                         chunk.title, chunk.start_offset, chunk.end_offset)
    return SearchHit(
        chunk.file, best_line, _preview(best_text, phrase, weights), chunk.start_line, chunk.end_line,
        chunk.title, chunk.start_offset, chunk.end_offset
    )


def _preview(line: str, phrase: str, weights: dict[str, float]) -> str:
    if len(line) > 180:
        folded = line.casefold()
        anchor = folded.find(phrase)
        if anchor < 0:
            anchor = min((folded.find(term) for term in weights if term in folded), default=0)
        start = max(0, anchor - 60)
        return ('...' if start else '') + line[start:start + 174] + ('...' if start + 174 < len(line) else '')
    return line
