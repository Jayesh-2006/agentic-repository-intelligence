"""Define and run the bounded read-only LangGraph workflow."""

from collections.abc import Iterator
from functools import cache
from typing import Literal

from langgraph.graph import END, START, StateGraph

from ..indexing.core.index import RepositoryIndex
from ..llm.client import ModelError, StructuredModel
from ..retrieval.search import search
from .answer import draft_answer, finalize_answer
from .decision import Decision, ToolArguments, choose_action
from .inspect import ToolResult, inspect
from .grading import grade_answer, reviewed_draft
from .planning import PlanStep, create_plan
from .run import ProgressEvent, RunState, advance_plan, decision_context, note_finding, prepare_history, record_inspection


DEFAULT_TOOL_LIMIT = 8


def build_workflow(index: RepositoryIndex, model: StructuredModel, *, tool_limit: int = DEFAULT_TOOL_LIMIT):
    if not 1 <= tool_limit <= DEFAULT_TOOL_LIMIT:
        raise ValueError("The tool-call limit must be between 1 and 8.")

    @cache
    def planned_range(path: str, title: str, description: str) -> tuple[int | None, int | None]:
        source = index.files[path].source
        hits = search(index, f"{title} {description}", limit=len(index.chunks) or 1)
        hit = next((hit for hit in hits if hit.path == path and hit.start_offset is not None), None)
        if hit:
            return hit.start_offset, hit.end_offset
        if source.strip() and len(source) <= 6000:
            return 0, len(source)
        return None, None

    def plan(state: RunState) -> RunState:
        context = {
            "repository": index.github.slug if index.github else index.root.name,
            "indexed_files": len(index.files),
            "top_level": sorted({path.split('/')[0] for path in index.files}),
            "search_leads": [hit.__dict__ for hit in search(index, state["question"], limit=12)],
            "root_files": sorted(path for path in index.files if '/' not in path),
            "conversation": state.get("history", []),
        }
        proposal = create_plan(model, state["question"], context)
        steps = [PlanStep(number, check.title, description=check.description,
                          paths=tuple(dict.fromkeys(path for path in check.paths if path in index.files)),
                          query=check.query)
                 for number, check in enumerate(proposal.steps, 1)]
        return {"plan": steps, "request": proposal.request, "evidence": state["evidence"]}

    def decide(state: RunState) -> RunState:
        decision = None
        if not state.get("review") and len(state["observations"]) < tool_limit:
            for step in state["plan"]:
                for path in step.paths:
                    start, end = planned_range(path, step.query or step.title, step.description)
                    if start is None:
                        continue
                    covered = any(item.excerpt.path == path and item.excerpt.start_offset <= start
                                  and item.excerpt.end_offset >= end for item in state["evidence"])
                    attempted = any(item.decision.arguments.path == path
                                    and item.decision.arguments.start_offset == start
                                    and item.decision.arguments.end_offset == end
                                    for item in state["observations"])
                    if not covered and not attempted:
                        decision = Decision(tool="read", step_id=step.id,
                                            arguments=ToolArguments(path=path,start_offset=start,end_offset=end),
                                            description=f"Read relevant text in {path}.")
                        break
                if decision:
                    break
        if decision is None:
            decision = choose_action(model, state["question"], decision_context(state, tool_limit))
        return {"decision": decision, "plan": advance_plan(state, decision), "observations": note_finding(state, decision)}

    def inspect_repository(state: RunState) -> RunState:
        decision = state["decision"]
        if any(step.id == decision.step_id and step.status == "active" for step in state["plan"]):
            result = inspect(index, decision)
        else:
            result = ToolResult("Select the ID of an unfinished plan step before using a tool.",
                                finding="The lookup needs a valid plan step.", success=False)
        update = record_inspection(state, result, tool_limit, index)
        return update

    def draft(state: RunState) -> RunState:
        feedback = state["review"].model_dump() if state.get("review") else None
        if feedback is not None and state["draft"].quote_errors:
            feedback["quote_errors"] = state["draft"].quote_errors
        return {"draft": draft_answer(model, state["question"], state["evidence"], feedback, state.get("history", []), state["plan"], state.get("request"))}

    def grade(state: RunState) -> RunState:
        try:
            review = grade_answer(model, state["question"], state["draft"], state["evidence"], index, state.get("history", []), state["plan"], state.get("request"))
            update: RunState = {"review": review, "review_count": state["review_count"] + 1}
            if review.missing_evidence and state["review_count"] == 0 and len(state["observations"]) < tool_limit:
                follow_up = PlanStep(max(step.id for step in state["plan"]) + 1, "Check the evidence gap",
                                     description=" ".join(review.missing_evidence))
                update["plan"] = [*state["plan"], follow_up]
            return update
        except ModelError as exc:
            return {"review": None, "review_count": 2,
                    "stop_reason": f"Evidence support review could not complete: {exc}"}

    def finalize(state: RunState) -> RunState:
        result = reviewed_draft(state["draft"], state["review"]) if state.get("review") else state["draft"]
        if state.get("review") is None:
            result = result.model_copy(update={"gaps": [*result.gaps, state.get('stop_reason') or "Evidence support review could not complete."][:8]})
        return {"draft": result, "answer": finalize_answer(result, state["evidence"], state.get("stop_reason"))}

    def after_decision(state: RunState) -> Literal["draft", "inspect"]:
        return "draft" if state["decision"].tool == "draft" else "inspect"

    def after_inspection(state: RunState) -> Literal["decide", "draft"]:
        return "draft" if state["stop_reason"] else "decide"

    def after_review(state: RunState) -> Literal["decide", "draft", "finalize"]:
        review = state.get("review")
        if review and review.missing_evidence and state["review_count"] < 2 and len(state["observations"]) < tool_limit:
            return "decide"
        if review and review.revision_needed and state["review_count"] < 2:
            return "draft"
        return "finalize"

    graph = StateGraph(RunState)
    graph.add_node("plan", plan)
    graph.add_node("decide", decide)
    graph.add_node("inspect", inspect_repository)
    graph.add_node("draft", draft)
    graph.add_node("grade", grade)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "decide")
    graph.add_conditional_edges("decide", after_decision)
    graph.add_conditional_edges("inspect", after_inspection)
    graph.add_edge("draft", "grade")
    graph.add_conditional_edges("grade", after_review)
    graph.add_edge("finalize", END)
    return graph.compile()


def investigate(
    index: RepositoryIndex, model: StructuredModel, question: str, *, tool_limit: int = DEFAULT_TOOL_LIMIT,
    history: list[RunState] | None = None,
) -> Iterator[ProgressEvent]:
    question = question.strip()
    if not question:
        raise ValueError("Enter a repository question.")
    workflow = build_workflow(index, model, tool_limit=tool_limit)
    conversation, evidence = prepare_history(index, history or [])
    initial: RunState = {"question": question, "repository": index.identity, "observations": [],
                         "evidence": evidence, "review_count": 0, "history": conversation}
    for updates in workflow.stream(initial, {"recursion_limit": tool_limit * 2 + 12}, stream_mode="updates"):
        for node, update in updates.items():
            yield ProgressEvent(node, update)
