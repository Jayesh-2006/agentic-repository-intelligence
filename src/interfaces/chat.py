"""Render Ari investigations in the reference chat layout."""

import streamlit as st

from src.agent.evidence import citation
from src.agent.run import RunState
from src.indexing.core.index import RepositoryIndex


_TOOL_LABELS = {
    "search": "Search repository", "files": "Find files",
    "references": "Find candidate text references", "read": "Read file",
}

def render_trace(run: RunState) -> None:
    for step in run.get("plan", []):
        icon = {"pending": "â—‹", "active": "â–¶", "complete": "âœ“"}[step.status]
        st.markdown(f"{icon} **[{step.id}]** {step.title}")
        if getattr(step, "description", ""):
            st.caption(step.description)
        for item in run.get("observations", []):
            if item.decision.step_id != step.id:
                continue
            label = _TOOL_LABELS[item.decision.tool]
            description = getattr(item.decision, "description", "") or label
            st.markdown(f"- {description}")
            if getattr(item, "finding", ""):
                st.caption(item.finding)


def render_response(
    run: RunState, error: str | None, index: RepositoryIndex, *, message_key: str, elapsed: float, model: str
) -> None:
    if error:
        st.error(error)

    evidence = {item.id: item for item in run.get("evidence", [])}
    numbers = {name: number for number, name in enumerate(evidence, 1)}
    draft = run.get("draft")
    gaps = list(draft.gaps) if draft is not None else []
    paragraphs: list[tuple[str, list[str]]] = []
    omitted = False
    if draft is not None:
        for claim in draft.claims:
            ids = list(dict.fromkeys(claim.evidence_ids))
            if not ids or any(item not in evidence for item in ids):
                omitted = True
                continue
            paragraphs.append((claim.text, ids))
        if omitted:
            gaps.append("Some draft claims lacked valid source citations.")
        for text, ids in paragraphs:
            links = " ".join(
                citation(evidence[item], local_href=f"#evidence-{message_key}-{item.lower()}", label=f"[{numbers[item]}]")
                for item in ids
            )
            separator = "\n\n" if text.rstrip().endswith(("```", "~~~")) else " "
            st.markdown(f"{text}{separator}{links}")
        if not paragraphs:
            st.markdown("I found too little citable source evidence to answer the question.")
    elif run.get("answer"):
        st.markdown(run["answer"])

    if not error and (gaps or not paragraphs):
        st.markdown(":orange-badge[Partial]")

    if run.get("plan"):
        with st.expander("Investigation plan"):
            render_trace(run)

    used = {item for _, ids in paragraphs for item in ids}
    for title, selected in (
        ("Supporting evidence", [item for name, item in evidence.items() if name in used]),
        ("Evidence reviewed", [item for name, item in evidence.items() if name not in used]),
    ):
        if selected:
            with st.expander(f"{title} ({len(selected)})"):
                rows = []
                for item in selected:
                    excerpt = item.excerpt
                    observation = next((entry for entry in run.get("observations", []) if entry.evidence_id == item.id or item.id in entry.evidence_ids), None)
                    rows.append({
                        "Source": f"[{numbers[item.id]}]",
                        "Step": f"[{observation.decision.step_id}]" if observation else "Earlier turn",
                        "Tool & Location": f"{observation.decision.tool if observation else 'Earlier source read'} Â· {excerpt.path}:{excerpt.start_line}-{excerpt.end_line}",
                        "Recorded Excerpt": excerpt.text[:360],
                    })
                st.dataframe(rows, hide_index=True, width="stretch", alt="Captured source evidence for this answer")
                for item in selected:
                    excerpt = item.excerpt
                    location = f"{excerpt.path}:{excerpt.start_line}-{excerpt.end_line}"
                    st.subheader(f"[{numbers[item.id]}] {location}", anchor=f"evidence-{message_key}-{item.id.lower()}")
                    if excerpt.url:
                        st.link_button("Open source", excerpt.url)
                    st.caption(f"Captured characters {excerpt.start_offset}:{excerpt.end_offset} (end exclusive)")
                    st.code(excerpt.text, language=None, wrap_lines=True)

    if gaps:
        with st.expander("Unresolved or unverified", expanded=True):
            st.warning("\n\n".join(gaps))
    if review := run.get("review"):
        with st.expander("Evidence review"):
            st.dataframe(
                [{"Claim": item.claim, "Support": item.status.replace("_", " "), "Explanation": item.explanation}
                 for item in review.claims],
                hide_index=True, alt="Claim support review", width="stretch",
            )
            for check in review.unanswered_parts:
                st.caption(check)
    with st.expander("Runtime details"):
        st.caption(f"{elapsed:.1f} seconds Â· {len(run.get('observations', []))} tool calls Â· Model `{model}`")
        if run.get("stop_reason"):
            st.caption(run["stop_reason"])
