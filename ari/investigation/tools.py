"""Read-only follow-up tools and the source actually returned by them."""

import asyncio
import json
from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from time import perf_counter

import tiktoken

from ..context.optimizer import DEFAULT_TOKENIZER, ContextIndex, SourceSegment
from ..core.errors import AriError
from ..navigation.exact import literal_matches
from ..navigation.source_access import RepositorySources, SourceUnavailable
from . import Evidence, ToolCall

HYBRID_TOOL_TOKENS = 1_000
SOURCE_TOOL_TOKENS = 2_000


@dataclass
class ToolResult:
    segments: tuple[SourceSegment, ...] = ()
    status: str = "ok"
    message: str = ""


class RepositoryTools:
    def __init__(self, ari, index: ContextIndex | None, evidence: tuple[Evidence, ...], scratch: Path, deadline: float):
        self.ari = ari
        self.index = index
        self.scratch = scratch
        self.deadline = deadline
        self.evidence = list(evidence)
        self.calls: list[ToolCall] = []
        self.initial_ids = frozenset(item.id for item in evidence)
        self.visible_evidence = self.initial_ids
        self.encoder = tiktoken.get_encoding(DEFAULT_TOKENIZER)
        self.exact_projection: tuple[Path, int] | None = None
        self.generation_seconds = 0.0
        self.response_model: str | None = None
        self.input_token_limit: int | None = None
        self.previous_input_size = (0, 0)
        self.synthesizing = False
        self.tool_limit_reached = False

    @cached_property
    def sources(self) -> RepositorySources:
        if self.index is None:
            raise SourceUnavailable("No indexed source is available for follow-up.")
        sources = RepositorySources(self.ari, self.index.repository_id)
        if sources.index != self.index:
            raise SourceUnavailable("The index changed during the answer. Ask again to use the new index.")
        return sources

    def check_time(self) -> None:
        if perf_counter() >= self.deadline:
            raise TimeoutError

    async def perform(self, name: str, round_number: int, operation) -> dict:
        started = perf_counter()
        try:
            result = await operation
        except SourceUnavailable as exc:
            result = ToolResult(status="unavailable", message=str(exc))
        except (AriError, OSError):
            result = ToolResult(
                status="unavailable", message="This repository operation failed. Try another tool or check the index.",
            )
        return self._deliver(name, round_number, started, result)

    def _deliver(self, name: str, round_number: int, started: float, result: ToolResult) -> dict:
        budget = HYBRID_TOOL_TOKENS if name == "search_repository" else SOURCE_TOOL_TOKENS
        items: list[Evidence] = []
        payload = {"evidence": []}
        if result.status != "ok":
            payload["status"] = result.status
        if result.message:
            payload["message"] = result.message

        def token_count():
            return len(self.encoder.encode_ordinary(json.dumps(payload, ensure_ascii=False, separators=(",", ":"))))

        for segment in result.segments:
            item = Evidence(id=f"E{len(self.evidence) + len(items) + 1}", source=segment)
            payload["evidence"].append(item.model_input())
            if token_count() <= budget:
                items.append(item)
            else:
                payload["evidence"].pop()

        if len(items) < len(result.segments):
            payload["status"] = "truncated"
            payload.setdefault("message", "Use a narrower query or source range.")
        tokens = token_count()
        if tokens > budget:
            payload.pop("message", None)
            tokens = token_count()
        while tokens > budget:
            payload["evidence"].pop()
            items.pop()
            tokens = token_count()
        self.evidence.extend(items)
        self.calls.append(ToolCall(
            name=name, round=round_number, status=payload.get("status", "ok"), seconds=perf_counter() - started,
            response_tokens=tokens, evidence_ids=tuple(item.id for item in items),
        ))
        return payload

    async def hybrid(self, query: str) -> ToolResult:
        context = await asyncio.to_thread(
            self.ari.retrieve, self.sources.index.repository_id, query, mode="optimized",
            token_budget=HYBRID_TOOL_TOKENS,
        )
        if context.index != self.index:
            raise SourceUnavailable("The index changed during the answer. Ask again to use the new index.")
        paths = list(dict.fromkeys(segment.relative_path for segment in context.segments))
        captures = dict(self.sources.capture(paths))
        segments = tuple(
            segment for segment in context.segments
            if not isinstance(captures[segment.relative_path], str)
            and captures[segment.relative_path].contains(segment)
        )
        if len(segments) < len(context.segments):
            return ToolResult(segments, status="unavailable", message="Some indexed source is stale or excluded. Refresh to recover it.")
        return ToolResult(segments, message="" if segments else "No source fit the query and evidence budget.")

    async def exact(self, identifier: str) -> ToolResult:
        if self.exact_projection is None:
            root = self.scratch / "exact"
            self.exact_projection = root, self.sources.materialize(root, check_time=self.check_time)
        root, unavailable = self.exact_projection
        hits, limited = await literal_matches(root, identifier)
        captures = dict(self.sources.capture(list(dict.fromkeys(path for path, _ in hits))))
        found = {}
        for path, offset in hits:
            source = captures[path]
            if isinstance(source, str):
                unavailable += 1
                continue
            if not source.raw.startswith(identifier.encode("utf-8"), offset):
                continue
            line = bisect_right(source.line_starts, len(source.raw[:offset].decode("utf-8")))
            key = path, line
            if key not in found:
                found[key] = source.segment(line, line)
        messages = []
        if limited:
            messages.append("Match limit reached. Use a more specific literal.")
        if unavailable:
            messages.append("Search skipped unavailable indexed source. Run `ari refresh` if the worktree changed.")
        return ToolResult(tuple(found.values()), status="truncated" if limited else "ok", message=" ".join(messages))

    async def read(self, path: str, start_line: int, end_line: int) -> ToolResult:
        source = self.sources.read(path)
        return ToolResult((source.segment(start_line, end_line),))
