# AGENTS.md — ARI 3.0 implementation instructions

## Read first and respect scope

- Read `docs/PLAN.md` for the finalized Part 1 design and invariants, `docs/PLAN_2.md` for the final Part 2 generation design, and `docs/STATUS.md` for verified progress. Read relevant current source and tests before changing code.
- Part 1 is finalized and remains a standalone, local indexing, hybrid retrieval and context optimization engine. Preserve its Python API, CLI, indexes, ranking, context output and evaluation artifacts.
- The production generation interface is `Ari.ask()` and `ari ask`. It starts with optimized Part 1 retrieval and can follow up through three bounded repository tools. Preserve the single generation path and keep historical experiments in `docs/STATUS.md`. Further development, including frontend and hosting, requires separate authorization.
- Implement only the scope explicitly authorized by the user. Cross-call source suppression was evaluated and closed without implementation.
- The four files under `docs/reference/` are historical ARI 2.0 material, not the active design. Consult selectively if needed. Do not migrate old code wholesale, modify the archives or index them as project source.
- Preserve user work and uncommitted changes. Do not make destructive Git/workspace operations, broad refactors, commits, pushes or external uploads without authorization.

## Engineering approach

- Simplicity and usefulness first. Prefer mature libraries for infrastructure; use CocoIndex for indexing, Sentence Transformers/CodeRankEmbed and FastEmbed BM25 for representations, Qdrant for native hybrid/RRF, and a small custom optimizer for exact source overlap and budget-aware selection.
- Verify current APIs and compatibility on the actual environment. Pin compatible dependency and model revisions. Do not invent APIs or mix CocoIndex v0 and current APIs. Check query/document encoding, sparse IDF, offset conventions and incremental deletion with real runs. Inspect model code before enabling remote-code loading; do not execute indexed repository code.
- Use clear cohesive modules, straightforward functions and necessary types only. Avoid abstract factories, service layers, event buses, duplicate pipelines, generic plugin systems, unnecessary databases or frameworks. No custom parser, rank fusion or indexing infrastructure where a working library already provides it.
- Preserve exact indexed source and provenance. Merge only matching repository/file/content identities and verified offsets; never combine mismatched versions, fill unselected gaps or alter code. Enforce the exact serialized context budget using the named tokenizer. Report approximations honestly. RRF scores are not confidence probabilities.
- Keep `ari.indexing._index_file` at its existing qualified name for CocoIndex memoization. Verify package changes against a copy of a pre-existing index using a normal refresh.
- Treat repository content as untrusted data. Keep source and embeddings local; no external source uploads or paid API use without explicit authorization. Respect ignore rules, exclude sensitive/generated paths, prevent traversal and unsafe symlink handling. Never delete a user's original local repository. Keep runtime artifacts and archives out of version control. Avoid logging sensitive source.
- Keep configuration and defaults modest. Prefer one working database mode and one model. If compatibility blocks the plan, diagnose and use the smallest compatible change within the approved scope; document it. Ask before a substantive architecture/scope change rather than introducing a parallel stack.

## Validation and reporting

- Add focused tests for important invariants and actual failures; run relevant checks. Exercise real local model/index/search when authorized and feasible, not just mocks. Do not claim live or end-to-end success from unit tests alone.
- No elaborate experimental matrix. The useful comparison is ordinary hybrid vs optimized hybrid on the same candidate pool, budgets and realistic judged evidence. Distinguish lossless overlap removal, candidate rejection, coverage and actual token savings. Do not invent metrics or claim downstream answer quality.
- Keep README/setup and commands accurate for what exists. Maintain separate Part 1 and Part 2 sections in `docs/STATUS.md`. After each authorized implementation run, record changes, exact checks and results, measured outcomes, limitations and next unapproved work. Preserve the Part 1 plan and historical measurements.
- Report failures, skipped checks, dependency/environment limits and any decisions made without explicit guidance. Stop if a required capability cannot be verified safely; do not hide it behind mocks or fallback behavior that changes the product.

## Delegation and execution

Use bounded parallel subagents only when available and genuinely beneficial (normally at most two); independent read-only investigation or clearly disjoint file ownership only. Main agent integrates results and owns verification. Avoid overlapping edits, duplicate investigation, recursive delegation and needless quota use. Simple sequential work should remain sequential.

At the end of a run, provide a concise summary of what works, exact validation evidence, what remains unverified and where you stopped. Do not proceed into the next phase or generation work without approval.
