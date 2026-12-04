# Ari

Ari is a read-only repository assistant using Gemini, LangGraph, BM25 search, and exact source citations. It investigates UTF-8 text through one common path, regardless of file extension.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Keep the existing project `.env` for model configuration:

```dotenv
GEMINI_API_KEY=your_key
GEMINI_MODEL=your_model
```

The environment takes precedence over `.env`. Indexing and retrieval work without a model key.

## Index and investigate

```powershell
.\.venv\Scripts\python.exe -m src.interfaces.cli index D:\projects\my-repo
.\.venv\Scripts\python.exe -m src.interfaces.cli files '*.md'
.\.venv\Scripts\python.exe -m src.interfaces.cli search 'configuration loading'
.\.venv\Scripts\python.exe -m src.interfaces.cli references 'load_config' --pattern 'src/*'
.\.venv\Scripts\python.exe -m src.interfaces.cli read README.md 1 20
.\.venv\Scripts\python.exe -m src.interfaces.cli read data.custom --start-offset 12000 --end-offset 15000
.\.venv\Scripts\python.exe -m src.interfaces.cli ask 'Explain how to use this repository in detail.'
.\.venv\Scripts\python.exe -m src.interfaces.cli status
```

`files` lists captured paths. `search` uses BM25Plus to rank text chunks and returns source locations and character windows. `references` finds literal, case-sensitive occurrences and labels them as candidate references. These may occur in documentation, comments, declarations, or uses; they do not establish resolved callers, callees, or definitions. `read` captures exact source text. Line ranges are one-based and inclusive; character offsets count Unicode characters, start at zero, and exclude the ending offset. A read is limited to 6,000 characters.

The index stores readable files up to 1 MiB, including extensionless files. Binary, undecodable, oversized, and protected files are skipped with reasons. Credentials, private-key material, links, virtual environments, and common generated/vendor directories are excluded. No PDF, Word, or image extraction is performed. Invalid programming-language syntax does not prevent text ingestion.

Chunks use generic paragraph, newline, and whitespace boundaries, with a default size of 3,000 characters and 300-character overlap. Long single lines are split into exact character ranges. There are no language parsers or semantic graphs.

Each build publishes a new immutable format-5 snapshot under `data/indices`, containing `files.json` and `chunks.json`. Older snapshots are retained and require rebuilding; they are not migrated. Retrieval uses captured source and works offline. `status` reports local changes; run `index` again to capture them. Automatic refresh and persistent evidence caching belong to later phases.

## Public GitHub imports

```powershell
.\.venv\Scripts\python.exe -m src.interfaces.cli import-github octocat/Hello-World --ref master
.\.venv\Scripts\python.exe -m src.interfaces.cli read README 1
```

Use a public GitHub URL or `owner/repo`. The optional ref selects a branch, tag, or commit; Ari resolves it to a full commit SHA and downloads into `data/repos`. Source links point to that captured commit and line range. Imports do not automatically follow newer commits. Re-import to select another revision. The UI refreshes GitHub sources by downloading their same pinned commit into a fresh directory.

## Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/interfaces/streamlit_app.py --server.address 127.0.0.1
```

The sidebar opens local folders, imports GitHub repositories, and selects saved snapshots. **Rebuild selected snapshot** creates a new text snapshot while preserving the old one. **Explore repository** browses text using line or character ranges. Skipped-file reasons remain visible.

**Ask Ari** shows plan steps and short findings, followed by the answer, compact citations, captured evidence, unresolved criteria, and model review. Follow-ups use recent same-repository conversation and revalidated excerpts. Completed turns remain visible after a provider failure.

The Phase 1 baseline retains the existing eight-lookup limit, one corrective cycle, and at most two reviews. Planning describes the request and its completion criteria; valid citations alone do not establish coverage. Later phases replace the lookup ceiling, add context gathering and persistent evidence reuse, and strengthen guardrails. No final answers are cached.

## Validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/evaluate.py
```

The unit suite uses offline repository fixtures and deterministic models. It covers text ingestion, chunk offsets, literal references, snapshot reopening, source quotes/citations, follow-ups, provider errors, and Streamlit behavior. It makes no Gemini requests.

The fixed 12-question input is `scripts/evaluation_questions.json`. `prepare_evaluation.py --snapshot NAME=PATH` builds separate evaluation snapshots without switching the active repository; use the names `vqa`, `bptree`, and `tinyxml2` for that set. Pinned GitHub snapshots are freshly imported during preparation. `evaluate.py` lists availability by default; `--live` sends the selected questions and captured evidence to the configured Gemini model. Run related questions together so their preceding turns are available. Results retain source fingerprints, provider usage, model/tool calls, model-visible excerpt volume, latency, citations, and fields for manual assessment. Unreviewed answers and provider failures remain unscored.

`benchmark_retrieval.py` separates snapshot loading, initial BM25 setup, and repeated queries. `summarize_evaluation.py` summarizes recorded runs without inferring correctness from the model's own review. Source-only baseline archives and phase reports live under `data/evaluations`.

## Source layout

```text
src/
  indexing/core/
    workspace.py        Bounded repository discovery and UTF-8 reading
    github_importer.py  Pinned public GitHub imports
    text.py             Generic chunks and exact source positions
    models.py           Text chunk records
    index.py            Format-5 snapshot construction and validation
    persistence.py      Immutable snapshots and active selection
  retrieval/
    search.py           BM25Plus ranking
    tools.py            Files, candidate references, and exact reads
  agent/                Planning, inspection, drafting, and review in LangGraph
  llm/client.py         Existing structured Gemini integration
  interfaces/           CLI and Streamlit
```
