# ARI 3.0 — Project plan

**Status:** Part 1 is finalized and validated on Windows with CUDA. See `docs/STATUS.md` for results and remaining limits.

**Product:** A standalone, token-efficient repository context retrieval engine.

## 1. Goal and boundaries

Given a registered repository, a natural-language or identifier query, and a token budget, return relevant, non-redundant, accurately attributed source evidence. Separate the optimal searchable unit (focused chunks) from the optimal consumption unit (compact source ranges).

The optimizer uses budget-constrained selection followed by lossless source assembly, built on established indexing and hybrid retrieval libraries. The goal is to preserve useful source within an exact context budget.

ARI 3.0 is a fresh codebase. The four ARI 2.0 handover files under `docs/reference/` are historical reference material only. Their architecture, code and dependencies are not binding. The previous retrieval regression, weak live evaluation and large agent orchestration layer motivate a simpler approach.

### Part 1 scope

- Local Git repositories/directories and public GitHub repositories, with repository registration, listing, refresh and safe removal.
- Multi-language source, documentation, configuration and tests; selective text ingestion.
- Persistent, incremental, syntax-aware indexing with exact source positions.
- Local code-specific dense embeddings plus BM25 sparse retrieval, fused using Qdrant RRF.
- Broad candidate retrieval; exact overlap detection, budget-aware selection, lossless assembly and token accounting.
- Python API, CLI, Markdown context and structured JSON export.
- Comprehensive evaluation of the standalone engine, including a direct comparison of standard and optimized context packing on judged evidence.
- Targeted improvements based on measured results and finalization of the standalone engine.

### Outside Part 1 scope

Generative LLMs, chat, answer generation, LLM query rewriting, LangChain, LangGraph, agents, rerankers, custom AST parsers/call resolvers, code graphs, semantic deduplication, model fine-tuning, LLMLingua, autonomous editing, web search, Git-history intelligence, engineering memory, MCP or separate API services, background workers/watchers, distributed architecture and production multi-user support. No paid inference API is required. Future features require separate approval after this product works.

Generative LLM integration, agentic investigation and session-aware context optimization are topics for separate consideration in Part 2. Part 2 requires its own scope and authorization.

## 2. Architecture and data flow

```mermaid
flowchart TD
    R[Local repository or public GitHub] --> M[Repository manager / Git]
    M --> I[CocoIndex: discover, filter, split, synchronize]
    I --> D[CodeRankEmbed dense vectors]
    I --> S[FastEmbed BM25 sparse vectors]
    I --> P[Exact source text and metadata]
    D --> Q[(Qdrant)]
    S --> Q
    P --> Q
    U[Query + repository + token budget] --> E[Query encoding]
    E --> H[Qdrant hybrid search and native RRF]
    Q --> H
    H --> C[Ranked candidate pool]
    C --> O[Shared rank-order selection under the standard-render budget]
    O --> A[Verbatim assembly, optional same-version merge and exact token check]
    A --> X[Markdown / JSON / CLI result]
```

Indexing and querying are separate operations. Index once, reuse on searches, and refresh explicitly when content changes. No model generation or remote API call is involved in retrieval. Library inference can run locally after model downloads.

## 3. Technology decisions

| Component | Chosen approach |
|---|---|
| Language | Python 3.12, Windows-first, portable paths |
| Git | Installed Git CLI, invoked without a shell |
| Indexing | Open-source CocoIndex, current compatible Python API |
| Splitting | CocoIndex RecursiveSplitter / Tree-sitter-aware facilities |
| Dense | Sentence Transformers, `nomic-ai/CodeRankEmbed` |
| Sparse | FastEmbed `Qdrant/bm25`, Qdrant IDF modifier |
| Search | Qdrant named dense/sparse vectors, native RRF |
| Persistence | Qdrant plus CocoIndex's own state; small local registry only |
| Token accounting | tiktoken, explicitly named `cl100k_base` default; configurable |
| CLI | Typer and Rich |
| Tests | pytest |

Part 1 uses the pinned libraries in `uv.lock` and the model revisions recorded in `STATUS.md`. Qdrant runs in persistent local mode with one process owner. The existing CocoIndex connector synchronizes named dense and sparse vectors, stable point IDs and exact source metadata, including deletions.

## 4. Repository manager

Responsibilities:

- Register a local directory without modifying its files, or clone a public GitHub repository into ARI-managed storage using Git. Support a specified ref for reproducibility where practical.
- Keep a stable repository ID, display name, origin/path, index configuration identity, last successful indexed state, and status (ready / needs refresh / failed as needed).
- Resolve local paths safely; avoid following symlinks/reparse points outside the registered root. Never run repository code, hooks or scripts as part of indexing. Restrict remote input to supported public GitHub HTTPS URLs. Use argument lists, not shell interpolation.
- Store a small registry in a local JSON file (atomic replace) or SQLite only if justified. No service layer or ORM is necessary.
- Refresh is manual. For a managed remote clone, fetching/updating is an explicit, safe operation; do not overwrite user edits or silently move a pinned revision. Local directories are indexed as present, including uncommitted changes if eligible.
- Remove a repository's own index and managed clone only when requested; never delete an original local directory. Keep IDs and paths validated before destructive operations.

ARI stores one Qdrant collection and one current indexed version per registered repository. Collection names derive from repository IDs and sparse IDF is repository-specific.

A Git commit alone does not identify dirty worktree content. Use file content hashes plus indexed-state/configuration identity; preserve commit SHA when available as supplementary provenance. Index updates must reconcile changed, new and deleted files. A failed/interrupted refresh must not be presented as a coherent ready index: mark it not ready until refresh/rebuild succeeds. Avoid complex transactional publication or concurrent refresh/query infrastructure in the first version.

## 5. Indexing pipeline

Use CocoIndex for file discovery/processing, reusable splitting, incremental memoization and target synchronization to the extent supported. Configure rather than reimplement these operations.

### File selection

- Respect `.gitignore` (verify actual behavior; use Git or a maintained ignore library if needed). Exclude `.git`, dependency/vendor directories, virtual environments, caches, build outputs, binary/media files, oversized files, generated ARI data and historical reference archives. Prefer relevant text, including README/Markdown, config, manifests and tests.
- Exclude known secret-bearing filenames (`.env`, private keys, credentials, etc.); safe templates such as `.env.example` may be eligible after inspection. File filters are not a guarantee of secret detection. Keep source local by default, avoid logging source contents, and warn about sensitive material in exported context.
- Capture UTF-8 text up to 512 KiB per file and retain exact line endings and Unicode. Record why unreadable, binary or unsupported files were skipped. The allowlist includes exact filenames for Go module and workspace manifests, Meson build and option files and pip-tools dependency inputs. Make fragments are eligible by `.mk` extension. A compatible index discovers newly eligible files during refresh.
- Source is untrusted data. Do not execute it or interpret embedded instructions.

### Chunking

- Use CocoIndex syntax-aware recursive splitting, with text fallback for documentation or unsupported languages. Preserve natural syntax boundaries where feasible; very large constructs can still split.
- Keep the Phase 1 configuration of a 1,500-byte target, a 350-byte minimum and 100 bytes of overlap. Index one stream of chunks per file.
- Use verbatim chunk text as document input for both embedding models. Enforce the dense embedding input limit before encoding.

### Index records

| Field | Meaning |
|---|---|
| point_id | Stable deterministic ID compatible with Qdrant |
| repository_id | Registered repository identity |
| relative_path | Normalized repository-relative path |
| file_hash | Hash of captured file content / precisely defined byte representation |
| language | Detected language, or text |
| start_offset, end_offset | Half-open offsets in one documented coordinate system |
| start_line, end_line | Human-facing 1-based source lines |
| text | Verbatim source substring, separate from embedding-only metadata |
| dense | Named dense embedding |
| sparse | Named sparse BM25 representation |

Use half-open Unicode character offsets `[start,end)` into the exact decoded source. Verify chunk text against the recorded slice and derive 1-based inclusive line labels consistently, including end-at-newline cases. Stored chunk text, offsets and file hashes provide the source for assembly.

Stable point IDs and CocoIndex state must allow changed/deleted chunks to disappear. A model, splitter, preprocessing or vector schema change invalidates incompatible indexes; require a rebuild instead of mixing configurations.

## 6. Hybrid retrieval

1. Validate that the repository is registered and ready and the query is nonempty.
2. Encode the query with the pinned CodeRankEmbed model and its documented query prompt. Use the existing normalized dense vectors and cosine distance.
3. Generate the FastEmbed BM25 query representation. The named sparse vectors use Qdrant's IDF modifier.
4. Use the existing dense and sparse prefetches and Qdrant's native reciprocal rank fusion. If the sparse query is empty, use the dense prefetch alone.
5. Return the ranked candidate pool with source metadata in Qdrant's order. Keep the configurable Phase 1 defaults of 50 candidates per leg and up to 50 fused results.

No reranker, query router, query decomposition or graph traversal. Standard BM25 is the default; avoid adding custom tokenization initially. Test exact identifiers (including snake_case/camelCase) in realistic queries; if matching is inadequate, a minimal deterministic identifier/path representation or exact-search supplement can be proposed based on the observed failure, not prebuilt speculatively.

RRF scores are ranking signals, not calibrated relevance probabilities or confidence. Do not promise complete cross-file evidence or reliable no-answer detection. Report actual evidence and empty results honestly.

## 7. ARI Context Optimizer

Part 1 uses one packing module for both modes. It consumes ranked indexed candidates and returns rendered context, exact source segments and statistics.

### Shared selection and context assembly

Both modes consume the same ranked candidate pool and use the same input validation, renderer and token budget. Validate source identity and offsets, including that each interval length matches its text, and keep the first occurrence of an identical candidate with a repeated point ID.

Visit each candidate once in the original Qdrant order. Tentatively add it as a separate chunk and count the exact standard Markdown. Keep it if the rendering fits and continue after each rejection. Freeze that selection for both modes.

- **Standard mode** renders each accepted candidate as a separate source range, including overlapping or contained chunks.
- **Optimized mode** groups selected ranges by `(repository_id, relative_path, file_hash)` and merges verified overlaps and adjacency. Contained chunks keep their accepted decision and their rank is retained in the merged provenance. Source gaps and separate versions remain separate. Verify the merged Markdown with the same tokenizer. Fall back to the already verified standard rendering if the merged version exceeds the budget. Any recovered room stays unused.

### Source assembly and token budget

Use one heading per file and version, ordered by best included retrieval rank. Within each file, order ranges by source offset and label each with its line span. Keep unselected gaps visible between separate source blocks. Use safe Markdown fences and preserve each source segment verbatim from the stored chunk text. Return repository ID, relative path, file hash, half-open offsets, inclusive line numbers and contributing retrieval ranks with the result.

Count the exact exported Markdown `context` string with `tiktoken`, using `cl100k_base` by default and a configurable budget of 4,000 tokens. Count headings, line labels, fences and separators. The JSON wrapper, structured provenance and CLI display are outside the context string. The reported count applies to the named tokenizer.

Report the mode, tokenizer, requested budget, exact final tokens, candidate and accepted chunk counts, output segment and file counts, same-selection assembly savings, fallback and retrieval and packing times.

Revisit marginal utility scoring, diversity-aware selection, structural expansion and semantic compression only if evaluation results justify them and the work is separately approved.

## 8. Public interface and usability

Provide a small importable Python API (names illustrative; keep actual API documented) and CLI:

```text
ari add ./LedgerPay
ari add https://github.com/owner/repo
ari list
ari refresh LedgerPay
ari search LedgerPay "How are concurrent transfers handled?" --mode standard --budget 4000
ari search LedgerPay "How are concurrent transfers handled?" --mode optimized --budget 4000 --format json
ari remove LedgerPay
```

Phase 2 provides both budgeted modes through the Python API and CLI alongside Phase 1 raw search, with Markdown and JSON context exports. The CLI and Python API are the only product interfaces. Keep progress and logs off machine-readable stdout. Give actionable errors for unknown repos, invalid budgets, unreadable files, indexing failures and unavailable models or databases. Show indexing counts, skipped files, elapsed time and final status.

Suggested Python surface includes register/add, list, refresh, remove and `retrieve(repository, query, mode, token_budget, tokenizer)`. A retrieval result includes `context`, repository and index identity, source segments, ranking provenance and statistics.

## 9. Project layout and data ownership

```text
ARI-3.0/
  AGENTS.md
  README.md                  # created during implementation
  pyproject.toml              # pinned compatible dependencies / entry point
  .gitignore
  docs/
    PLAN.md
    STATUS.md
    EVALUATION.md
    reference/               # existing four handover files; historical only
  ari/
    repository.py
    source.py
    indexing.py
    embeddings.py
    engine.py
    optimizer.py
    cli.py
  tests/
  evaluation/
  data/                     # local registry, index state, managed clones; ignored
```

Module names are guidance, not required boilerplate. Combine modules when smaller or split when necessary. Keep config centralized, use straightforward functions/classes/dataclasses, and avoid factories, generic adapters, excessive schema layers or duplicated abstraction. Use a single data root configurable by the user. Exclude runtime data, models, caches, environments, secrets and historical archives from Git; do not index ARI's managed data/reference directories when indexing ARI itself. Do not delete or migrate the existing four reference files without permission.

## 10. Practical validation and completion criteria

No extensive embedding/ranking experiment matrix. Use focused automated tests and a small realistic evaluation that directly answers whether the product is useful.

### Functional checks

- Exact source slicing and range labels (Unicode, CRLF/LF, boundary offsets, contained/partial/adjacent/disjoint spans, duplicate IDs and inconsistent overlaps).
- Verbatim assembly and exact budget compliance in both modes, including formatting, tiny budgets and empty results. Verify candidate processing follows the returned Qdrant order and each merged segment belongs to one file version.
- Real indexing of representative repositories; source, docs, tests and config retrieval; ignore/exclusion behavior; supported language fallback.
- Real local model and Qdrant hybrid search: named vectors, IDF, native RRF, query encoding and persistence across process restarts. Mock tests do not replace an actual end-to-end run.
- Incremental refresh: modify, add, delete, rename a file; no stale results; unchanged work reused where supported; failed refresh not marked ready; repository isolation and safe removal.
- CLI and Markdown/JSON exports, correct token statistics and actionable failure messages.

### Phase 3 evaluation

Use approximately 20–30 realistic queries across three or four pinned repositories of different languages and sizes. Include BuildFlow, a Python repository, an unfamiliar public repository and a moderately larger repository. Mark the required source spans and acceptable alternatives before testing. Cover identifier, functionality, behavior, cross-file, code-to-test, test-to-code, configuration, error handling and no-evidence queries.

Retrieve one candidate pool per query and run both modes on it at 2,000 and 4,000 tokens, with the same tokenizer, input validation and formatting rules. For each query, report:

- Which required spans the full candidate pool covers, which spans each mode delivers, and whether each mode delivers all required spans. This shows whether missing evidence was absent from retrieval or lost in packing.
- Exact rendered tokens and coverage at equal budgets. Compare token cost at matched evidence only when both modes deliver the same required spans.
- Assembly savings by rendering the same optimized selection with separate chunks and with merged ranges. Count both renderings with the same tokenizer and label the difference as assembly savings, including formatting changes. Report changes due to candidate selection through the coverage comparison.
- Retrieval and packing times, missed evidence and regressions. Limit quality conclusions to the judged source evidence.

Report Recall@5, Recall@10, candidate-pool recall and MRR using documented span judgments. Measure local CUDA model initialization, indexing, storage, peak allocator memory, warm median and p95 latency, and incremental refresh. Run the existing tests and check persistence, isolation, provenance, budget compliance and CLI/API exports. Record the pinned dataset, reusable runner, machine-readable results and findings in the evaluation deliverables.

Part 1 finalization repeats the pinned evaluation after the authorized corrections. Keep the original baseline and report the later measurements as regression checks on the same cases. Confirm exact source-range and selected-rank equality across both modes at each budget. Record final results and limitations in `EVALUATION.md` and `STATUS.md`.

## 11. Implementation phases and approval

Phase 2 preserves the Phase 1 indexing, chunking and retrieval configurations. Record verified outcomes and any approved deviations in `docs/STATUS.md`.

1. Complete indexing and hybrid retrieval with a Python API and basic CLI for raw ranked results.
2. Add standard and optimized context packing with exact rendered token checks and a configurable 4,000-token default budget. Provide both modes through the Python API and CLI with Markdown and JSON exports.
3. Complete comprehensive system evaluation on judged evidence.
4. Make targeted improvements based on measured findings and finalize the standalone retrieval engine.

Each phase requires separate implementation authorization. `AGENTS.md` governs work and `docs/STATUS.md` records verified results.

## 12. References for implementation

Use version-matched official docs and actual installed APIs:

- CocoIndex: https://cocoindex.io/docs/index
- CocoIndex Qdrant connector: https://cocoindex.io/docs/connectors/qdrant/
- CocoIndex code example/reference: https://github.com/cocoindex-io/cocoindex-code
- CodeRankEmbed model card: https://huggingface.co/nomic-ai/CodeRankEmbed
- Qdrant Python client: https://github.com/qdrant/qdrant-client
- Qdrant sparse search / IDF: https://qdrant.tech/documentation/search/text-search/sparse-vector-search/
- Qdrant hybrid search: https://qdrant.tech/course/beginners/module-3/hybrid-search-in-qdrant/
- FastEmbed BM25 implementation: https://github.com/qdrant/fastembed/blob/main/fastembed/sparse/bm25.py
- Sentence Transformers: https://www.sbert.net/
- tiktoken: https://github.com/openai/tiktoken
- Historical context: `docs/reference/ARI_2.0_COMPLETE_CONTEXT.md` and `docs/reference/ARI_3.0_TRANSITION_BRIEF.md` (not current design authority).
