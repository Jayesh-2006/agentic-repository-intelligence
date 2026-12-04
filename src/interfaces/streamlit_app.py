"""Browser interface for Ari's read-only repository investigation."""

import sys
from pathlib import Path
from time import perf_counter

import streamlit as st

# The Streamlit console launcher adds the script directory, which is nested under src.
project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.agent.run import RunState
from src.agent.workflow import DEFAULT_TOOL_LIMIT, investigate
from src.indexing.core.github_importer import import_github_repo
from src.indexing.core.index import RepositoryIndex
from src.indexing.core.persistence import activate_index, active_index_path, list_saved_indices, save_active_index, snapshot_source
from src.indexing.core.workspace import IMPORTED_REPOS_DIR, INDEX_DIR, LocalRepository
from src.llm.client import GeminiClient, configured_api_key, configured_model
from src.interfaces.chat import render_response, render_trace
from src.retrieval.tools import read_excerpt


EXAMPLE_QUERIES = [
    "What is the main purpose of this repository?",
    "What are the main modules and entry points in this repository?",
    "Walk through the core model or service class and explain its methods.",
    "How are configuration and environment variables handled?",
]


@st.cache_resource(max_entries=4, show_spinner="Opening saved index")
def _load_index(path: Path) -> RepositoryIndex:
    return RepositoryIndex.load(path)


def _repository_controls() -> Path | None:
    with st.sidebar:
        st.header("Repository", anchor=False)
        try:
            snapshot = active_index_path(INDEX_DIR)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
            snapshot = None

        source = st.selectbox("Source", ["Public GitHub URL", "Local Folder", "Cached Repos"], key="source_mode")
        if source == "Cached Repos":
            saved = list_saved_indices(INDEX_DIR)
            if saved:
                labels = {path: f"{label} · {path.name[-8:]}" for path, label in saved}
                selected = st.selectbox("Saved repository", list(labels), format_func=labels.get)
                if st.button("Open cached repository", type="primary", width="stretch"):
                    try:
                        _load_index(selected)
                        activate_index(selected, INDEX_DIR)
                        snapshot = selected
                    except (OSError, ValueError) as exc:
                        st.error(str(exc))
                if st.button('Rebuild selected snapshot', width='stretch'):
                    try:
                        with st.spinner('Rebuilding source snapshot'):
                            root, revision = snapshot_source(selected)
                            rebuilt = _rebuild(root, revision)
                            snapshot = save_active_index(rebuilt, INDEX_DIR)
                    except (OSError, ValueError) as exc:
                        st.error(str(exc))
            else:
                st.info("No saved repositories yet. Open a local folder or import from GitHub.")
        else:
            github = source == "Public GitHub URL"
            with st.form("repository"):
                location = st.text_input(
                    "GitHub Repository URL or owner/repo" if github else "Local Repository Path",
                    placeholder="https://github.com/pallets/click" if github else r"D:\projects\my-repo",
                    key=f"location_{source}",
                )
                ref = st.text_input("Branch, tag, or commit (optional)", key="github_ref") if github else ""
                submitted = st.form_submit_button(
                    "Import repository" if github else "Open local folder", type="primary", width="stretch"
                )
            if submitted:
                try:
                    with st.spinner("Building repository index"):
                        if not location.strip():
                            raise ValueError("Enter a repository URL or folder path.")
                        if github:
                            imported = import_github_repo(
                                location.strip(), repos_dir=IMPORTED_REPOS_DIR, ref=ref.strip() or None
                            )
                            index = RepositoryIndex.build(LocalRepository.open(imported.root), github=imported.revision)
                        else:
                            index = RepositoryIndex.build(LocalRepository.open(location.strip()))
                        snapshot = save_active_index(index, INDEX_DIR)
                except (OSError, ValueError) as exc:
                    st.error(str(exc))
        if snapshot is not None:
            if st.button("Refresh index", icon=":material/refresh:", width="stretch"):
                try:
                    with st.spinner("Refreshing repository index"):
                        root, revision = snapshot_source(snapshot)
                        refreshed = _rebuild(root, revision)
                        snapshot = save_active_index(refreshed, INDEX_DIR)
                except (OSError, ValueError) as exc:
                    st.error(str(exc))
        return snapshot


def _rebuild(root, revision) -> RepositoryIndex:
    if revision:
        # Re-import the exact commit so edited local imports never gain pinned citations.
        imported = import_github_repo(revision.slug, repos_dir=IMPORTED_REPOS_DIR, ref=revision.commit)
        root = imported.root
    return RepositoryIndex.build(LocalRepository.open(root), github=revision)


def _explore_repository(index: RepositoryIndex) -> None:
    filter_text = st.text_input("Find a file", placeholder="File name or path")
    paths = [path for path in sorted(index.files) if filter_text.casefold() in path.casefold()]
    if not paths:
        st.info("No files match this path.")
        return
    path = st.selectbox("File", paths)
    file = index.files[path]
    lines = list(file.lines())
    if not lines:
        st.info("This file is empty.")
        return
    mode = st.radio("Read by", ["Lines", "Characters"],
                    index=1 if any(len(line) > 6000 for line in lines) else 0, horizontal=True)
    if mode == "Characters":
        first = st.number_input("Starting character (zero-based)", 0, len(file.source)-1, 0, key=f"offset_{path}")
        last = st.number_input("Ending character (exclusive)", first+1, min(len(file.source),first+6000),
                               min(len(file.source),first+3000), key=f"end_offset_{path}_{first}")
        excerpt = read_excerpt(index,path,start_offset=first,end_offset=last)
    else:
        first = st.number_input("Starting line", 1, len(lines), 1, key=f"line_{path}")
        last = st.number_input("Ending line (inclusive)", first, len(lines), min(first+49,len(lines)),
                               key=f"end_line_{path}_{first}")
        try:
            excerpt = read_excerpt(index,path,first,last)
        except ValueError as exc:
            st.info(str(exc))
            return
    st.caption(f"Captured source · {path}:{excerpt.start_line}:{excerpt.start_column}-"
               f"{excerpt.end_line}:{excerpt.end_column} · characters {excerpt.start_offset}:{excerpt.end_offset}")
    if excerpt.url:
        st.link_button("Open on GitHub", excerpt.url)
    st.code(excerpt.text, language=None, wrap_lines=True)


def _run_question(
    index: RepositoryIndex, question: str, model_name: str, tool_limit: int, history: list[RunState]
) -> tuple[RunState, str | None, float]:
    run: RunState = {"question": question, "repository": index.identity}
    error = None
    started = perf_counter()
    progress = st.empty()
    status = progress.status("Working on your question…", expanded=True)
    trace = status.empty()
    try:
        model = GeminiClient(model_name)
        try:
            for event in investigate(index, model, question, tool_limit=tool_limit, history=history):
                run.update(event.update)
                if event.node in {"plan", "decide", "inspect", "grade"}:
                    with trace.container():
                        render_trace(run)
                if event.node == "draft":
                    status.update(label="Writing the answer")
                elif event.node == "grade":
                    status.update(label="Reviewing the evidence")
                elif event.node == "decide":
                    status.update(label="Checking the repository")
        finally:
            model.close()
    except (OSError, ValueError) as exc:
        error = str(exc)
    progress.empty()
    if 'model' in locals():
        run["metrics"] = model.metrics
    return run, error, perf_counter() - started


st.set_page_config(page_title="ARI — Agentic Repository Intelligence", page_icon=":material/explore:", layout="wide")
st.session_state.setdefault("ari_snapshot", None)
st.session_state.setdefault("ari_runs", [])

snapshot = _repository_controls()
if snapshot != st.session_state.ari_snapshot:
    st.session_state.ari_snapshot = snapshot
    st.session_state.ari_runs = []

with st.sidebar:
    with st.expander("Model settings"):
        model_name = st.text_input("Gemini model", value=configured_model()).strip()
        tool_limit = st.slider("Maximum tool calls", min_value=2, max_value=DEFAULT_TOOL_LIMIT, value=DEFAULT_TOOL_LIMIT)
        st.caption("Applies to the next question.")
    has_key = bool(configured_api_key())
    if has_key:
        st.caption("Gemini API key configured.")

if snapshot is None:
    st.title("Ari", anchor=False)
    st.caption("Agentic Repository Intelligence")
    st.markdown("Open a local, public GitHub, or cached repository from the sidebar to ask questions and explore its code.")
    st.stop()

try:
    index = _load_index(snapshot)
except (OSError, ValueError) as exc:
    st.error(f"Could not open the saved index. {exc}")
    st.stop()

repo_name = index.github.slug.split("/")[-1] if index.github else index.root.name
st.title(repo_name, anchor=False)
st.caption(str(index.root))
metrics = st.columns(3)
metrics[0].metric("Text files", len(index.files), border=True)
metrics[1].metric("Search chunks", len(index.chunks), border=True)
metrics[2].metric("Captured characters", sum(len(file.source) for file in index.files.values()), border=True)
st.caption(f"Index `{snapshot}` · Retrieval `BM25Plus` · Model `{model_name}`")
if index.skipped:
    with st.expander(f"Skipped files ({len(index.skipped)})"):
        st.dataframe([{"Path": path, "Reason": reason} for path,reason in index.skipped.items()],
                     hide_index=True, width="stretch")

if not has_key:
    st.info("Set GEMINI_API_KEY in the project's .env file to ask a question.")

workspace = st.segmented_control("Workspace", ["Ask Ari", "Explore repository"], default="Ask Ari", key="workspace")
if workspace == "Explore repository":
    _explore_repository(index)
    st.stop()

if st.button("Clear history", icon=":material/delete:"):
    st.session_state.ari_runs = []

conversation = st.container()
for number, record in enumerate(st.session_state.ari_runs):
    run, error, elapsed, used_model = record
    with conversation.chat_message("user"):
        st.markdown(run["question"])
    with conversation.chat_message("assistant"):
        with st.empty().container():
            render_response(run, error, index, message_key=f"history-{number}", elapsed=elapsed, model=used_model)

triggered_query = None
if not st.session_state.ari_runs:
    st.caption("Try asking")
    for column, example in zip(st.columns(len(EXAMPLE_QUERIES)), EXAMPLE_QUERIES):
        if column.button(example, width="stretch", disabled=not has_key):
            triggered_query = example
question = st.chat_input("Ask about this repository", disabled=not has_key, submit_mode="disable")
question = triggered_query or question
if isinstance(question, str) and question.strip():
    with conversation.chat_message("user"):
        st.markdown(question)
    with conversation.chat_message("assistant"):
        response = st.empty()
        history = [
            {**record[0], "repository": record[0].get("repository", index.identity)}
            for record in st.session_state.ari_runs
        ]
        with response.container():
            run, error, elapsed = _run_question(index, question, model_name, tool_limit, history)
        number = len(st.session_state.ari_runs)
        response.empty()
        with response.container():
            render_response(run, error, index, message_key=f"history-{number}", elapsed=elapsed, model=model_name)
        st.session_state.ari_runs.append((run, error, elapsed, model_name))
