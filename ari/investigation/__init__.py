"""Structured answers and the indexed evidence behind them."""

import json
import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from ..context.optimizer import ContextIndex, ContextStats, SourceSegment

NonemptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Claim(BaseModel):
    text: NonemptyText
    evidence_ids: Annotated[list[str], Field(min_length=1)]
    inference: bool


class Answer(BaseModel):
    status: Literal["answered", "partial", "insufficient_evidence"]
    claims: list[Claim]
    limitations: list[NonemptyText]


class Evidence(BaseModel):
    id: str
    source: SourceSegment

    def model_input(self) -> dict:
        return {
            "id": self.id, "path": self.source.relative_path,
            "start_line": self.source.start_line, "end_line": self.source.end_line, "text": self.source.text,
        }


class GenerationUsage(BaseModel):
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    output_reasoning_tokens: int = 0
    unmeasured_requests: int = 0


class ToolCall(BaseModel):
    name: str
    round: int
    status: str
    seconds: float
    response_tokens: int
    evidence_ids: tuple[str, ...]


class AskResult(BaseModel):
    answer: Answer
    evidence: tuple[Evidence, ...]
    index: ContextIndex | None
    context_stats: ContextStats
    model: str
    response_model: str | None = None
    generation_seconds: float = 0
    usage: GenerationUsage = Field(default_factory=GenerationUsage)
    tools: tuple[ToolCall, ...] = ()
    termination_reason: Literal[
        "completed", "no_evidence", "usage_limit", "tool_limit", "token_limit", "timeout", "provider_error",
    ] = "completed"

    def to_markdown(self) -> str:
        lines = _answer_lines(self.answer, self.evidence)
        if self.usage.requests:
            responses = "response" if self.usage.requests == 1 else "responses"
            lines.extend([
                "", f"Gemini ({self.response_model or self.model}) · {self.generation_seconds:.2f} s · "
                f"{self.usage.requests} model {responses} · {self.usage.input_tokens} input / "
                f"{self.usage.output_tokens} output tokens · {len(self.tools)} repository tool calls",
            ])
            if self.usage.unmeasured_requests:
                lines.append(f"Usage was missing for {self.usage.unmeasured_requests} responses.")
        if self.termination_reason not in ("completed", "no_evidence"):
            lines.append(f"Investigation stopped at {self.termination_reason.replace('_', ' ')}.")
        return "\n".join(lines) + "\n"


def _answer_lines(answer: Answer, evidence: tuple[Evidence, ...]) -> list[str]:
    lines = [f"## {answer.status.replace('_', ' ').capitalize()}", ""]
    cited_ids = dict.fromkeys(evidence_id for claim in answer.claims for evidence_id in claim.evidence_ids)
    for claim in answer.claims:
        kind = "**Inference** — " if claim.inference else ""
        lines.append(f"- {kind}{claim.text} ({', '.join(claim.evidence_ids)})")
    if answer.limitations:
        lines.extend(["", "### Limitations", "", *(f"- {text}" for text in answer.limitations)])
    if cited_ids:
        evidence_by_id = {item.id: item.source for item in evidence}
        lines.extend(["", "### Sources", ""])
        for evidence_id in cited_ids:
            source = evidence_by_id[evidence_id]
            label = json.dumps(source.relative_path, ensure_ascii=False)[1:-1]
            fence = "`" * (max(map(len, re.findall(r"`+", label)), default=0) + 1)
            lines.append(f"- {evidence_id} — {fence} {label}:{source.start_line}–{source.end_line} {fence}")
    return lines
