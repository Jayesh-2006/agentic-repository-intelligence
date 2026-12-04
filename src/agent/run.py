"""Shared state and progress records for one investigation."""

from dataclasses import asdict, dataclass, replace
from typing import TypedDict

from .answer import Draft
from .decision import Decision
from .evidence import Evidence
from .inspect import ToolResult
from .planning import PlanStep, RequestDescription
from .grading import Review
from ..indexing.core.index import RepositoryIndex
from ..retrieval.tools import validate_excerpt


@dataclass(frozen=True)
class Observation:
    decision: Decision
    summary: str
    evidence_id: str | None = None
    finding: str = ""
    success: bool = True
    evidence_ids: tuple[str, ...] = ()


class RunState(TypedDict, total=False):
    question: str
    repository: str
    plan: list[PlanStep]
    decision: Decision
    observations: list[Observation]
    evidence: list[Evidence]
    stop_reason: str | None
    draft: Draft
    answer: str
    review: Review | None
    review_count: int
    history: list[dict]
    request: RequestDescription
    metrics: dict


@dataclass(frozen=True)
class ProgressEvent:
    node: str
    update: RunState


def decision_context(state: RunState, tool_limit: int) -> dict:
    return {
        "request": state["request"].model_dump() if state.get("request") else None,
        "conversation": state.get("history", []),
        "plan": [asdict(step) for step in state["plan"]],
        "remaining_tool_calls": tool_limit - len(state["observations"]),
        "observations": [
            {
                "action": item.decision.model_dump(mode="json", exclude_none=True),
                "result": item.summary,
                "evidence_id": item.evidence_id,
                "evidence_ids": item.evidence_ids,
            }
            for item in state["observations"]
        ],
        "evidence": [
            {"id": item.id, "path": item.excerpt.path, "start_line": item.excerpt.start_line,
             "end_line": item.excerpt.end_line, "start_offset": item.excerpt.start_offset,
             "end_offset": item.excerpt.end_offset, "start_column": item.excerpt.start_column,
             "end_column": item.excerpt.end_column, "text": item.excerpt.text}
            for item in state["evidence"]
        ],
        "review": state["review"].model_dump() if state.get("review") else None,
    }


def prepare_history(index: RepositoryIndex, history: list[RunState]) -> tuple[list[dict], list[Evidence]]:
    """Keep recent same-repository context and revalidate its captured source."""
    turns = [turn for turn in history if turn.get("repository") == index.identity and turn.get("answer")][-3:]
    evidence = []
    by_excerpt = {}
    for turn in reversed(turns):
        for item in turn.get("evidence", []):
            if len(evidence) >= 12:
                break
            captured = item.excerpt
            try:
                validate_excerpt(index, captured)
            except ValueError:
                continue
            if item.repository != index.identity or captured in by_excerpt:
                continue
            current = Evidence(f"E{len(evidence) + 1}", index.identity, captured)
            evidence.append(current)
            by_excerpt[captured] = current.id
    context = [
        {"question": turn["question"], "answer": turn["answer"][:10_000],
         "evidence_ids": [by_excerpt[item.excerpt] for item in turn.get("evidence", []) if item.excerpt in by_excerpt]}
        for turn in turns
    ]
    return context, evidence


def advance_plan(state: RunState, decision: Decision) -> list[PlanStep]:
    valid_ids = {item.id for item in state["evidence"]}
    supporting = tuple(dict.fromkeys(decision.completion_evidence))
    completed = set(decision.completed_step_ids) if supporting and set(supporting) <= valid_ids else set()
    active = decision.step_id if decision.tool != "draft" else None
    updated = []
    for step in state["plan"]:
        if step.id == active:
            updated.append(replace(step, status="active"))
        elif step.status == "complete" or step.id in completed:
            updated.append(replace(step, status="complete", evidence_ids=supporting or step.evidence_ids))
        else:
            updated.append(replace(step, status="pending"))
    return updated


def note_finding(state: RunState, decision: Decision) -> list[Observation]:
    observations = state["observations"]
    if observations and observations[-1].success and decision.finding:
        return [*observations[:-1], replace(observations[-1], finding=decision.finding[:350])]
    return observations


def record_inspection(state: RunState, result: ToolResult, tool_limit: int, index: RepositoryIndex) -> RunState:
    evidence = state["evidence"]
    evidence_id = None
    evidence_ids = []
    for excerpt in ((result.excerpt,) if result.excerpt is not None else ()) + result.excerpts:
        # All source ranges, including bundles, must match the captured index.
        validate_excerpt(index, excerpt)
        existing = next((item for item in evidence if item.excerpt == excerpt), None)
        if existing is None:
            existing = Evidence(f"E{len(evidence) + 1}", state["repository"], excerpt)
            evidence = [*evidence, existing]
        evidence_ids.append(existing.id)
    evidence_id = evidence_ids[0] if evidence_ids else None
    observations = [*state["observations"], Observation(
        state["decision"], result.summary, evidence_id, result.finding, result.success, tuple(dict.fromkeys(evidence_ids))
    )]
    return {
        "observations": observations,
        "evidence": evidence,
        "stop_reason": "The tool-call limit was reached." if len(observations) >= tool_limit else None,
    }
