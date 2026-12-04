"""Pack ranked indexed source into an exact Markdown token budget."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import tiktoken

from ..core import AriError

if TYPE_CHECKING:
    from ..core.engine import Candidate

DEFAULT_BUDGET = 4_000
DEFAULT_TOKENIZER = "cl100k_base"
Mode = Literal["standard", "optimized"]
Decision = Literal["accepted", "over_budget", "duplicate_point"]
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True)
class SourceSegment:
    repository_id: str
    relative_path: str
    file_hash: str
    language: str
    start_offset: int
    end_offset: int
    start_line: int
    end_line: int
    text: str
    retrieval_ranks: tuple[int, ...]

    @property
    def file_identity(self) -> tuple[str, str, str]:
        return self.repository_id, self.relative_path, self.file_hash


@dataclass(frozen=True)
class CandidateDecision:
    rank: int
    point_id: str
    score: float
    status: Decision


@dataclass(frozen=True)
class ContextStats:
    mode: Mode
    tokenizer: str
    token_budget: int
    context_tokens: int
    budget_utilization: float
    candidate_count: int
    accepted_count: int
    skipped_count: int
    segment_count: int
    file_count: int
    duplicate_source_chars_eliminated: int
    contained_source_chars_skipped: int
    same_selection_standard_tokens: int
    same_selection_assembly_savings_tokens: int
    packing_seconds: float
    retrieval_seconds: float | None = None
    assembly_fallback: bool = False


@dataclass(frozen=True)
class ContextIndex:
    repository_id: str
    index_key: str
    indexed_at: str | None
    commit: str | None


@dataclass(frozen=True)
class ContextResult:
    context: str
    segments: tuple[SourceSegment, ...]
    decisions: tuple[CandidateDecision, ...]
    stats: ContextStats
    index: ContextIndex | None = None


def validate_packing_options(mode: Mode, token_budget: int, tokenizer: str) -> None:
    if mode not in ("standard", "optimized"):
        raise AriError("Context mode must be standard or optimized.")
    if type(token_budget) is not int or token_budget < 0:
        raise AriError("Token budget must be a nonnegative integer.")
    if tokenizer not in tiktoken.list_encoding_names():
        raise AriError(f"Unknown tiktoken encoding {tokenizer!r}. Try {DEFAULT_TOKENIZER}.")


def pack_context(
    candidates: Sequence[Candidate], *, mode: Mode = "optimized",
    token_budget: int = DEFAULT_BUDGET, tokenizer: str = DEFAULT_TOKENIZER,
) -> ContextResult:
    """Select ranked chunks within budget, then optionally merge the selected source."""
    validate_packing_options(mode, token_budget, tokenizer)
    try:
        encoding = tiktoken.get_encoding(tokenizer)
    except (ImportError, OSError, ValueError) as exc:
        detail = f"Could not load tiktoken encoding {tokenizer!r}. Check its dependencies, cache and network."
        raise AriError(detail) from exc

    started = perf_counter()
    seen_points: dict[str, Candidate] = {}
    seen_ranges: dict[tuple[str, str, str], list[SourceSegment]] = {}
    decisions: list[CandidateDecision] = []
    accepted: list[SourceSegment] = []
    for rank, candidate in enumerate(candidates, start=1):
        segment = _candidate_segment(candidate, rank)
        if previous := seen_points.get(candidate.point_id):
            if replace(previous, score=candidate.score) != candidate:
                raise AriError(f"Conflicting source provenance for repeated point at rank {rank}.")
            decisions.append(CandidateDecision(rank, candidate.point_id, candidate.score, "duplicate_point"))
            continue
        seen_points[candidate.point_id] = candidate
        earlier = seen_ranges.setdefault(segment.file_identity, [])
        for other in earlier:
            _verify_source_agreement(segment, other, rank)
        earlier.append(segment)

        tentative = [*accepted, segment]
        if len(encoding.encode_ordinary(_render(tentative)[0])) > token_budget:
            status = "over_budget"
        else:
            accepted = tentative
            status = "accepted"
        decisions.append(CandidateDecision(rank, candidate.point_id, candidate.score, status))

    context, ordered = _render(accepted)
    standard_tokens = len(encoding.encode_ordinary(context))
    if standard_tokens > token_budget:
        raise AriError("Final rendered context exceeds the token budget.")
    tokens = standard_tokens
    assembly_fallback = False
    contained_chars = 0
    if mode == "optimized" and len(accepted) > 1:
        merged, fully_contained_chars = _merge_selected(accepted)
        if len(merged) < len(accepted):
            merged_context, merged_order = _render(merged)
            merged_tokens = len(encoding.encode_ordinary(merged_context))
            assembly_fallback = merged_tokens > token_budget
            if not assembly_fallback:
                context, ordered, tokens = merged_context, merged_order, merged_tokens
                contained_chars = fully_contained_chars

    stats = ContextStats(
        mode=mode, tokenizer=tokenizer, token_budget=token_budget, context_tokens=tokens,
        budget_utilization=tokens / token_budget if token_budget else 0.0,
        candidate_count=len(decisions), accepted_count=len(accepted), skipped_count=len(decisions) - len(accepted),
        segment_count=len(ordered), file_count=len({part.file_identity for part in ordered}),
        duplicate_source_chars_eliminated=sum(len(part.text) for part in accepted) - sum(len(part.text) for part in ordered),
        contained_source_chars_skipped=contained_chars,
        same_selection_standard_tokens=standard_tokens,
        same_selection_assembly_savings_tokens=standard_tokens - tokens,
        packing_seconds=perf_counter() - started,
        assembly_fallback=assembly_fallback,
    )
    return ContextResult(context, ordered, tuple(decisions), stats)


def _candidate_segment(candidate: Candidate, rank: int) -> SourceSegment:
    if (
        not all(isinstance(value, str) and value.strip() for value in (
            candidate.point_id, candidate.repository_id, candidate.file_hash, candidate.relative_path,
        ))
        or any(part in {"", ".", ".."} for part in candidate.relative_path.split("/"))
        or any(char in candidate.relative_path for char in ("\\", "\0"))
        or re.match(r"^[A-Za-z]:", candidate.relative_path)
        or not isinstance(candidate.text, str)
        or any(type(value) is not int for value in (
            candidate.start_offset, candidate.end_offset, candidate.start_line, candidate.end_line,
        ))
        or not 0 <= candidate.start_offset < candidate.end_offset
        or candidate.end_offset - candidate.start_offset != len(candidate.text)
        or candidate.start_line < 1
        or candidate.end_line - candidate.start_line != sum(
            match.end() < len(candidate.text) for match in _LINE_BREAK.finditer(candidate.text)
        )
    ):
        raise AriError(f"Invalid source provenance at retrieval rank {rank}.")
    return SourceSegment(
        candidate.repository_id, candidate.relative_path, candidate.file_hash, candidate.language,
        candidate.start_offset, candidate.end_offset, candidate.start_line, candidate.end_line, candidate.text, (rank,),
    )


def _verify_source_agreement(first: SourceSegment, second: SourceSegment, rank: int) -> None:
    left, right = sorted((first, second), key=lambda part: part.start_offset)
    start = right.start_offset - left.start_offset
    if start > len(left.text):
        return
    overlap = min(left.end_offset, right.end_offset) - right.start_offset
    lines_before = sum(match.end() <= start for match in _LINE_BREAK.finditer(left.text))
    # A range boundary can bisect CRLF. The LF still belongs to the preceding line.
    if overlap == 0 and left.text.endswith("\r") and right.text.startswith("\n"):
        lines_before -= 1
    if left.text[start:start + overlap] != right.text[:overlap] or right.start_line != left.start_line + lines_before:
        raise AriError(f"Conflicting source provenance at retrieval rank {rank}.")


def _merge_selected(accepted: list[SourceSegment]) -> tuple[list[SourceSegment], int]:
    """Combine touching, previously verified intervals without changing source coverage."""
    merged: list[SourceSegment] = []
    contained_chars = 0
    for part in sorted(accepted, key=lambda row: (row.file_identity, row.start_offset, -row.end_offset)):
        if not merged or merged[-1].file_identity != part.file_identity or part.start_offset > merged[-1].end_offset:
            merged.append(part)
            continue
        current = merged[-1]
        ranks = tuple(sorted(current.retrieval_ranks + part.retrieval_ranks))
        if part.end_offset <= current.end_offset:
            contained_chars += len(part.text)
            merged[-1] = replace(current, retrieval_ranks=ranks)
        else:
            merged[-1] = replace(
                current, end_offset=part.end_offset, end_line=part.end_line,
                text=current.text + part.text[current.end_offset - part.start_offset:], retrieval_ranks=ranks,
            )
    return merged, contained_chars


def _fence(text: str) -> str:
    return "`" * (max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)


def _render(segments: list[SourceSegment]) -> tuple[str, tuple[SourceSegment, ...]]:
    groups: dict[tuple[str, str, str], list[SourceSegment]] = {}
    for part in sorted(segments, key=lambda row: row.retrieval_ranks[0]):
        groups.setdefault(part.file_identity, []).append(part)
    path_counts = Counter(path for _, path, _ in groups)
    blocks: list[str] = []
    ordered: list[SourceSegment] = []
    for (repo, path, digest), parts in groups.items():
        name = f"{path} ({repo}, {digest})" if path_counts[path] > 1 else path
        label = json.dumps(name, ensure_ascii=False)[1:-1]
        ticks = _fence(label)
        blocks.append(f"### {ticks} {label} {ticks}\n\n")
        covered_end = -1
        for part in sorted(parts, key=lambda row: row.start_offset):
            if 0 <= covered_end < part.start_offset:
                blocks.append("*Source gap*\n\n")
            covered_end = max(covered_end, part.end_offset)
            fence = _fence(part.text).ljust(3, "`")
            language = part.language if re.fullmatch(r"[\w+#.-]+", part.language) else ""
            newline = "" if part.text.endswith(("\n", "\r")) else "\n"
            blocks.append(f"Lines {part.start_line}–{part.end_line}\n\n{fence}{language}\n{part.text}{newline}{fence}\n\n")
            ordered.append(part)
    return "".join(blocks), tuple(ordered)
