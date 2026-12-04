# ARI 3.0 — Implementation status

## Part 1 — Finalized

Finalized after Phase 4 regression checks on Windows with CUDA, 2026-12-04. The paths below describe the Part 1 layout at the time of each check.

### Implemented scope

- `pyproject.toml`, `uv.lock` and `.gitignore` provide a reproducible Python 3.12 project and exclude runtime files and historical archives. The workspace has no Git metadata. The four entries under `docs/reference/` were left in place.
- `ari/repository.py` and `ari/engine.py` implement local registration, shallow public GitHub cloning, listing, initial indexing, explicit incremental refresh, search and removal. An atomic JSON registry persists metadata and marks interrupted or failed updates unavailable for search. Per-repository Qdrant collections provide isolation and repository-specific sparse IDF.
- `ari/source.py` and `ari/indexing.py` use CocoIndex LocalFS, language detection, recursive Tree-sitter-aware splitting, memoization and the built-in Qdrant connector. Git handles worktree ignore rules. Plain directories use PathSpec. Captured bytes drive the memoized input so a same-size, same-mtime edit is visible. Indexed payloads preserve SHA-256, exact half-open Unicode character offsets, inclusive source lines and verbatim text.
- `ari/embeddings.py` loads CodeRankEmbed lazily under Sentence Transformers, with CUDA selection and CPU fallback. The default maximum embedding batch is 16 and can be changed using `ARI_EMBED_BATCH_SIZE`. A CUDA memory error lowers the effective batch for that instance. BM25, Qdrant and source processing use the CPU. Retrieval uses two Qdrant prefetches and Qdrant RRF. Empty sparse queries use the available dense prefetch through Qdrant.
- `ari/cli.py` exposes a Typer CLI with raw text and JSON search output. `README.md` covers setup and normal use. `tests/test_phase1.py` covers offsets, ignore and removal behavior, plus an opt-in fixture with real models and Qdrant.

### Environment and model pins

Windows x64, Python 3.12.4, Git 2.51.0.windows.2 and uv 0.11.6. Direct pins of note are CocoIndex 1.0.25, Qdrant Client 1.17.1, Sentence Transformers 3.4.1, Transformers 4.49.0, FastEmbed 0.7.4, Hugging Face Hub 0.30.2, PyTorch 2.7.1, PathSpec 0.12.1, Typer 0.24.1, Rich 14.3.3 and pytest 8.4.2. `uv.lock` records the exact platform wheel builds and transitive dependency versions.

| Asset | Pinned revision |
| --- | --- |
| `nomic-ai/CodeRankEmbed` | `3c4b60807d71f79b43f3c4363786d9493691f8b1` |
| `Qdrant/bm25` English stopwords | `22b8d2af71a76161e18dd432d2cee0eefa66e412` |

ARI downloads the reviewed CodeRankEmbed revision to ordinary local files. This avoids Windows symlink privileges and uses the revision-pinned SafeTensors branch of the custom loader. Both reviewed Python files are checksum-verified. Query encoding uses the model's declared instruction and document encoding uses source text alone. Chunk size, minimum and overlap are 1,500, 350 and 100 bytes. Exact payload coordinates use character offsets. Local Qdrant and CocoIndex's LMDB state require no separate services.

### Setup and validation commands

- `uv sync --python "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"` installed Windows PyTorch `2.7.1+cu126`. `uv sync --locked --offline`, `uv lock --check --offline`, `uv pip check` and `.venv\Scripts\python.exe -m compileall -q ari tests` passed.
- `.venv\Scripts\python.exe -m pytest -q --basetemp .uv-cache/pytest-final` with `ARI_TEST_MODEL_CACHE` set to `data/models`, `HF_HUB_OFFLINE=1` and `ARI_TEST_DEVICE=cuda` passed all four tests in 62.81 s after the Windows cleanup fix. The earlier real CPU fixture also passed all four. They covered ignore rules and junction exclusion, source offsets and line labels, native Qdrant IDF/RRF, a same-size/same-mtime edit, deletion, addition, rename, unchanged-file reuse, process restart, isolation, and original-local-source preservation on removal.
- With `CUDA_VISIBLE_DEVICES=-1`, the installed `2.7.1+cu126` build reported CUDA unavailable and generated a 768-dimensional document vector and BM25 weights on CPU. The same check verified `ARI_EMBED_BATCH_SIZE=3`.
- A separate offline run deliberately used an empty model cache. Indexing failed, the registry blocked search, and an explicit refresh recovered to a valid empty index.
- The managed Windows sandbox blocked Python's loopback socket. Local index integration was rerun with loopback access and `HF_HUB_OFFLINE=1` after model setup. The archive tree was excluded from pytest collection with `testpaths = ["tests"]` after the initial broad discovery collected legacy tests.
- The CLI cloned the public tag via `ari add https://github.com/pallets/itsdangerous --ref 2.2.0`. A fresh process returned three results with `ari search itsdangerous TimestampSigner --limit 3 --format json`. A separate `ari refresh buildFlow` processed zero files in 0.34 s. `ari remove itsdangerous` initially hit a read-only Git pack file on Windows. After adding a retry limited to the validated managed directory, the command removed the clone, registry entry, CocoIndex state and Qdrant collection. `ari remove smoke-source` preserved the registered local directory. The BuildFlow collection remains ready with 226 chunks.

### GPU and real-repository results

NVIDIA GeForce RTX 2050, 4 GB VRAM, driver 610.91, compute capability 8.6. PyTorch `2.7.1+cu126` reported CUDA available with runtime 12.6. Both the model parameters and a measured 16 × 389-token input batch were on CUDA. One model instance served both indexes and all queries in the run.

| Repository | Eligible files | Chunks | GPU index time | PyTorch peak allocated / reserved | Unchanged refresh |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pallets/itsdangerous` `2.2.0` (`096c8d4`) | 52 | 117 | 34.24 s | 903.0 / 1,344.0 MiB | 0 files processed, 0.64 s |
| Local BuildFlow (`453dc1b`) | 57 | 226 | 19.36 s | 1,044.2 / 1,696.0 MiB | 0 files processed, 0.51 s |

The GPU run used `Ari.index(..., rebuild=True)`, followed by `Ari.search(..., limit=5)` and `Ari.refresh(...)` on each repository. The first index time includes loading the cached model and initializing CUDA. The second reuses the model. Peaks are PyTorch allocator measurements reset before each index. The separate batch-16 forward pass peaked at 905.0 MiB allocated. This was a single validation run.

| Warm query | Time | Observed evidence in the top five |
| --- | ---: | --- |
| How does timestamp validation reject an expired signature? | 142 ms | `docs/timed.rst`, `tests/test_itsdangerous/test_timed.py`, `src/itsdangerous/timed.py` |
| `TimestampSigner` | 126 ms | `docs/timed.rst` ranked first and `src/itsdangerous/timed.py` followed |
| How does the scheduler select tasks whose dependencies are complete? | 148 ms | `docs/DESIGN.md`, `src/graph/task_graph.cpp`, `src/scheduler/scheduler.cpp` |
| `parse_depfile` | 129 ms | `tests/depfile_test.cpp` ranked first and `src/scanner/depfile.cpp` followed |

Every returned result in those four queries matched its source character slice, SHA-256 and line ranges. These checks establish functional retrieval on two repositories. Judged evidence coverage and performance benchmarks remain Phase 3 work.

### Limits and phase boundary

Local Qdrant is intended for modest repositories and one ARI operation at a time per data directory. Refresh scans eligible files to verify captured content, including when modification times are unchanged. Reported skipped-file counts exclude whole pruned directories. File selection is path-based and covers common UTF-8 source formats up to 512 KiB. Refresh indexes the current managed checkout. GitHub fetching, model downloads and repository registration are explicit operations. The broad retrieval pool is raw ranked source and RRF scores are ranking signals.

The Phase 1 Windows checks are complete. Other platforms, large repositories and deliberate CUDA out-of-memory testing remain unverified.

### Phase 2 implementation

- `ari/optimizer.py` implements standard and optimized rank-order packing over indexed text. Both modes validate source identity, interval length, source labels and point IDs. Conflicting text under the same file identity produces a provenance error. Optimized mode skips containment and merges matching overlapping or adjacent intervals. Results retain exact source text, character ranges, line ranges and contributing ranks.
- `ari/engine.py` and `ari/__init__.py` expose `Ari.retrieve(...)` and `pack_context(...)`. Raw search and context retrieval use the same Qdrant query. `retrieve` captures index metadata in the same operation as candidate retrieval. `pack_context` accepts an existing pool for paired comparisons.
- `ari/cli.py` adds `search --mode standard|optimized`, `--budget`, `--tokenizer`, `--format markdown|json` and `--output`. Raw search remains the default.
- `pyproject.toml` and `uv.lock` pin `tiktoken==0.14.0`, the sole new runtime dependency. Token counting uses `encode_ordinary` and the final Markdown string, including fences, file headings, line labels and gaps. The default is `cl100k_base` and 4,000 tokens. The `cl100k_base` asset was cached in `data/tokenizers` and used from fresh processes inside the network-restricted sandbox. Set `TIKTOKEN_CACHE_DIR` to that directory to reuse it.
- `README.md` documents the options, Python API, tokenizer cache and the distinction between removal of duplicate source and candidate exclusion. `tests/test_phase2.py` covers overlap, containment, adjacency, interval bridging, file version and repository isolation, inconsistent provenance, repeated points, Unicode and CRLF, fence and special-token literals, exact budgets, rejection and statistics.

#### Phase 2 checks

- `uv sync --locked --offline`, `uv lock --check --offline`, `uv pip check` and `.venv\Scripts\python.exe -m compileall -q ari tests` passed. The initial dependency install needed PyPI access outside the managed network sandbox.
- `.venv\Scripts\python.exe -m pytest -q tests/test_phase2.py --basetemp .uv-cache/pytest-phase2-focused` passed all nine tests with `TIKTOKEN_CACHE_DIR` set to `data/tokenizers`.
- `.venv\Scripts\python.exe -m pytest -q tests/test_phase1.py --basetemp .uv-cache/pytest-phase2-regression` passed all four tests in 111.27 s with `ARI_TEST_MODEL_CACHE` pointing to `data/models`, `HF_HUB_OFFLINE=1`, `ARI_TEST_DEVICE=cuda` and loopback available for CocoIndex. This includes the real incremental indexing and RRF test.
- Fresh CLI processes searched BuildFlow for `parse_depfile` with cached models and tokenizer assets. Raw JSON preserved the first retrieved point. Standard Markdown on stdout contained 1,187 tokens at a budget of 1,200. Optimized Markdown written with `--output` matched the UTF-8 bytes of the optimized JSON `context` field and independently recounted to 1,130 tokens.

#### BuildFlow comparison

The existing index for commit `453dc1b` supplied 226 chunks. Each query was issued once for the comparison with the existing 50 prefetch and 50 fused-result limits, and yielded 50 ranked candidates. Both packing modes used that same pool at 4,000 and 1,200 tokens. The check matched candidate and assembled text against BuildFlow file hashes and exact source slices, checked that each set of segments covered exactly the accepted source ranges, and independently recounted every rendered context. A separate `Ari.retrieve(...)` call verified index metadata and timing in the public Python API.

| Query | Budget | Standard tokens / accepted | Optimized tokens / accepted | Same-selection assembly savings | Merged overlap chars | Packing ms, standard / optimized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| How does the scheduler select tasks whose dependencies are complete? | 4,000 | 4,000 / 14 | 3,972 / 14 | 28 tokens | 67 | 134.26 / 165.59 |
| Scheduler query | 1,200 | 1,167 / 4 | 1,167 / 4 | 0 tokens | 0 | 63.82 / 63.33 |
| `parse_depfile` | 4,000 | 3,966 / 17 | 3,954 / 16 | 146 tokens | 384 | 171.40 / 164.29 |
| `parse_depfile` | 1,200 | 1,187 / 6 | 1,130 / 6 | 57 tokens | 143 | 75.29 / 69.44 |

Warm retrieval took 160.50 ms for the scheduler query and 127.06 ms for `parse_depfile`. Packing times include candidate validation, rendering, token counts and metrics after the tokenizer is loaded. Timings are single-run observations. The scheduler's top five included `docs/DESIGN.md`, `src/graph/task_graph.cpp` and `src/scheduler/scheduler.cpp`. The identifier query's top five included `tests/depfile_test.cpp`, `src/scanner/depfile.cpp` and `src/scanner/depfile.hpp`.

Both modes covered the same source offsets in three comparisons. At 4,000 tokens, optimized `parse_depfile` context covered 1,309 characters absent from standard context, and standard context covered 867 characters absent from optimized context. The 146-token assembly saving uses the optimized selection in both renderings. The two packed outputs differ by 12 tokens, alongside the difference in selected evidence. These observations establish functional behavior on the local index. Judged evidence coverage and broader performance evaluation are Phase 3 work.

#### Limits observed in Phase 2

Packing is greedy and whole-chunk based. It can leave unused budget, and merging can change which later chunks fit. Token counts apply to the exported Markdown under the selected encoding. The Phase 2 checks exercised `cl100k_base` on Windows.

The CLI and Python API are the only product interfaces. The Phase 2 measurements above describe the original packing behavior.

Generative LLM integration, agentic investigation and session-aware context optimization are topics for separate consideration in Part 2.

### Phase 3 evaluation

- `evaluation/dataset.json` pins BuildFlow, humanize and Chi. Its 24 queries and exact source judgments were fixed before evaluation retrieval. `evaluation/run.py` builds isolated indexes, scores fixed candidate pools at 2,000 and 4,000 tokens and checks the two production interfaces. `evaluation/results.json` records the measured baseline. [EVALUATION.md](EVALUATION.md) contains the tables, methodology, replay instructions and diagnoses.
- `docs/PLAN.md` now records the evaluation scope and the CLI/Python-only decision. Phase 3 exercised the existing ranking, splitter, models and optimizer at their current settings.
- On the 21 positive queries, macro Recall@5/10/pool was 60.3% / 67.5% / 89.7%, with MRR 0.509. The pool missed four full requirements, including one excluded manifest and three indexed cross-file requirements. All three negative probes returned a full pool.
- Standard versus optimized required-evidence recall was 69.8% versus 67.5% at 2,000 and 72.2% versus 69.8% at 4,000. One query regressed at both budgets. Same-selection assembly saved 449 and 1,007 tokens across the positive queries, respectively.
- Initial indexing covered 136–329 chunks per repository in 13.83–41.19 s after model initialization. Warm raw search took 125.98 ms median and 238.62 ms p95 across 72 searches. Unchanged refresh processed zero files and took 0.63–0.94 s. Edit/add/rename/delete refreshes took 0.93–1.08 s and reconciled the point IDs and hashes.

#### Phase 3 checks

- `.venv\Scripts\python.exe -m pytest -q --basetemp .uv-cache/pytest-phase3` with `ARI_TEST_MODEL_CACHE=data/models`, `TIKTOKEN_CACHE_DIR=data/tokenizers`, `HF_HUB_OFFLINE=1` and `ARI_TEST_DEVICE=cuda` passed **13 tests in 40.61 s**. The cache directories were supplied as absolute paths.
- `.venv\Scripts\python.exe -m evaluation.run --sources data/eval-sources --model-cache data/models --run data/phase3-baseline --output evaluation/results.json` completed on the RTX 2050 with cached assets and the configured tokenizer cache. It checked 691 stored payloads, 1,200 candidate records, 96 packed outputs, 72 repeated-order search trials, and fresh-process API/CLI and Markdown/JSON consistency for all three collections. An extra replay verified 48 same-selection token savings calculations from persisted payloads.
- `uv --cache-dir .uv-cache lock --check --offline`, `uv --cache-dir .uv-cache pip check` and `.venv\Scripts\python.exe -m compileall -q ari tests evaluation` passed. The workspace-local uv cache bypassed a permission failure on the configured external uv cache. The public clone commands and Windows local loopback needed sandbox escalation. The benchmark used local models with Hugging Face access disabled.
- The baseline covers one machine, three repositories and up to 329 indexed chunks. Peak CUDA allocator reservation is recorded separately from dedicated GPU memory residency, which was unmeasured. Independent ranking-leg attribution, larger collections, other platforms, unseen-repository generalization and Part 2 remain open. The run stopped after evaluation.

### Phase 4 and Part 1 finalization

- `ari/optimizer.py` now uses one rank-order selection path. Optimized mode merges only the frozen standard selection, retains its contributing ranks and returns the standard context if the merged token count exceeds the budget. This removes mode-specific candidate selection. The `contained` decision status was removed because contained selected chunks remain accepted. JSON reports `assembly_fallback`, and `contained_source_chars_skipped` counts fully covered characters omitted as separate output during assembly.
- `ari/source.py` recognizes exact Go, Meson and pip-tools filenames and `.mk` includes. The existing filtering and index schema apply. A normal refresh on a copied Phase 3 Chi index added three `go.mod` files, increasing the collection from 329 to 332 points and preserving the previously indexed point IDs and source hashes. A second refresh processed zero files.
- The missing BuildFlow evidence was below the fused result cutoff, despite entering the dense prefetch. Chi's missing router chunk was below both prefetch cutoffs. Expanding prefetch for diagnosis still left all missing evidence below the production result cutoff. Production ranking, model revisions, chunking and defaults retain the measured configuration.
- The focused review confirmed the CLI commands against installed help and checked runtime dependencies, including `einops` and `transformers` used by the pinned model loader. The dependency lock stays in use. Scratch repositories, model caches, database files and diagnostics are under ignored paths. The original dataset and results retain their SHA-256 digests.

#### Phase 4 checks

- `.venv\Scripts\python.exe -m pytest -q --basetemp .uv-cache/pytest-phase4-final` passed **16 tests in 67.02 s** with `ARI_TEST_MODEL_CACHE=data/models`, `TIKTOKEN_CACHE_DIR=data/tokenizers` supplied as absolute paths, `HF_HUB_OFFLINE=1` and `ARI_TEST_DEVICE=cuda`. The focused additions cover frozen selection, budget fallback and filename eligibility. The live test checks supported-file bytes, offsets and digests after refresh alongside ignored, binary and oversized files.
- An initial unit assertion expected the earlier rank-order containment statistic. A live assertion expected the file's trailing newline outside the indexed source range. The final suite passed after correcting both assertions to match verified source and the new assembly semantics.
- `uv --cache-dir .uv-cache lock --check --offline`, `uv --cache-dir .uv-cache pip check`, `.venv\Scripts\python.exe -m compileall -q ari tests evaluation` and `.venv\Scripts\ari.exe --help` completed successfully. Live indexing used sandbox escalation for CocoIndex's local loopback.
- `.venv\Scripts\python.exe -m evaluation.run --sources data/eval-sources --model-cache data/models --run data/phase4-final --output evaluation/results-final.json` completed with the pinned CUDA environment. The runner verified 694 indexed payloads, 1,200 candidates and 96 budgeted outputs. All 48 standard/optimized pairs had equal selected ranks and exact source coverage. Persistence, isolation, refresh, and fresh-process Markdown and JSON parity passed on all three repositories. A separate replay of the 48 comparisons used the saved original candidate pools and isolated the recovery of the `naturaltime` evidence.

#### Phase 4 regression results and limits

- Recall@5, Recall@10 and pool recall were 65.1%, 72.2% and 94.4%, versus 60.3%, 67.5% and 89.7% originally. The root `go.mod` was the single regained pool requirement. MRR rose from 0.509 to 0.525.
- Both revised modes delivered 74.6% of requirements at 2,000 tokens and 77.0% at 4,000, with complete evidence on 13 and 14 of 21 positive queries. Revised optimized assembly saved 380 and 922 tokens across those queries at the two budgets, respectively.
- The standalone rerun measured higher warm latency. An interleaved check on the same saved pools held optimized packing medians within 4 ms of the baseline, while optimized p95 was 13–17 ms higher. Interleaved raw search with shared models measured 288.15 ms baseline and 288.64 ms revised median. The measurements and conditions are in [EVALUATION.md](EVALUATION.md).
- The three indexed cross-file requirements remain retrieval misses. Unsupported premises still receive ranked results. Performance evidence is limited to one Windows machine and collections of up to 332 chunks. Part 2 is a separately authorized scope.

## Part 2

The production interface is now `Ari.ask()` and `ari ask`. The phase entries below preserve the experiments that led to it. See [Final single generation path](#final-single-generation-path) for the current implementation and validation.

### Phase 0 — Package organization and compatibility

Completed on Windows with CUDA on 2026-12-04.

- `ari/indexing/` now contains repository lifecycle, source capture and the existing CocoIndex pipeline. `ari/retrieval/` contains the embeddings and `ari/context/` contains the optimizer. `ari/engine.py` still owns the public `Ari` facade and Qdrant query. `ari/errors.py` provides the shared `AriError` without a circular import.
- `ari.embeddings`, `ari.optimizer`, `ari.repository` and `ari.source` resolve to their relocated implementations. Existing imports from `ari` and `ari.indexing` still work. Hatch's existing `packages = ["ari"]` setting includes the subpackages in the wheel.
- CocoIndex 1.0.25 incorporates the module name, qualified name and function body in the memoization fingerprint. The pipeline lives in `ari/indexing/__init__.py` so the decorated function keeps the name `ari.indexing._index_file`. Its fingerprint remained `40ba75377a701729ee9e021f3d6e6a66`. The CocoIndex app name and context keys, ARI index key, Qdrant collection names and payload format remain the same.
- The workspace has no Git metadata. The pre-refactor code, tests, plans and evaluation files were copied to `.uv-cache/part2-phase0/part1` before editing. Validation used copies of the three finalized Part 1 indexes.

#### Regression checks

- `.venv\Scripts\python.exe -m pytest -q --basetemp .uv-cache/part2-phase0/pytest` passed all 16 tests in 122.90 s on Windows, including the real CUDA model, Qdrant RRF, and incremental indexing fixture. The run used cached assets, `ARI_TEST_DEVICE=cuda`, `HF_HUB_OFFLINE=1` and local loopback access for CocoIndex.
- `uv --cache-dir .uv-cache lock --check --offline`, `uv --cache-dir .uv-cache pip check`, and `.venv\Scripts\python.exe -m compileall -q ari tests evaluation` passed. The offline wheel build initially failed in the sandbox's default Windows temporary directory. It passed with workspace-local `TEMP` and `TMP` using `uv --cache-dir .uv-cache build --link-mode copy --offline --wheel --out-dir .uv-cache/part2-phase0/dist`. An isolated Python process imported the wheel, its legacy module paths and its CLI module.
- CLI help lists `add`, `list`, `index`, `refresh`, `search` and `remove`. The CLI opened the copied registry and listed all three repositories as ready.
- A fresh process opened copies of the existing indexes and called `Ari.refresh` without rebuild. BuildFlow reused all 57 eligible files and kept 226 chunks. Chi reused all 89 files and kept 332 chunks. humanize reused all 47 files and kept 136 chunks. The stored point IDs, payloads and vectors matched before and after refresh.
- The existing evaluation runner's `refresh_check` edited, added, renamed and deleted files in a copy of the registered BuildFlow worktree. The copied Part 1 index processed three files and kept the prior point IDs and hashes for untouched paths. Restoring the files processed three files and recovered the original point IDs, hashes and 226 chunks.
- Pickled Part 1 public types and objects loaded through the legacy import paths, which the Part 1 tests and evaluation runner also exercise.
- All 24 raw Python API rankings and scores matched on the three copied indexes. All 96 packed API results matched at 2,000 and 4,000 tokens in both modes, excluding retrieval and packing timings. Fresh CLI processes returned identical raw JSON and standard and optimized Markdown bytes for BuildFlow's `parse_depfile` at a 1,200-token packing budget. Packed CLI JSON matched except for the two timing fields, and its `context` matched the Markdown bytes.
- The original evaluation registry, CocoIndex LMDB files and Qdrant stores retained their SHA-256 hashes, as did both plans, `docs/EVALUATION.md`, the dataset and both saved evaluation results. The dependency manifest and lockfile also matched the snapshot.

#### Package cleanup follow-up

- Consolidated the four legacy module aliases in `ari/__init__.py` and removed their standalone files.
- Verified legacy imports from the source tree and offline wheel, Part 1 pickle compatibility, and the CocoIndex fingerprint. A fresh CLI search matched the saved optimized JSON and Markdown after excluding timing fields. `ari refresh buildflow` on the copied index processed zero of 57 files and retained 226 chunks. The full suite was not rerun, per the user's request.
- Moved the CLI, engine facade and shared errors into `ari/core/`. Legacy imports for all three resolve through `ari/__init__.py`, and `ari.cli:app` remains the CLI entry point. Verified imports, the package root, the CocoIndex fingerprint and `ari --help`.

Work stopped at Phase 0. Part 2 Phase 1, generation and Serena require separate authorization.

### Phase 1 — Grounded generation

- `Ari.ask` and `ari ask REPOSITORY QUESTION` use a single optimized `Ari.retrieve` result. `--budget` controls the same 4,000-token `cl100k_base` packing budget used by Part 1. The JSON prompt carries run-local IDs, path and line labels, and verbatim selected source. JSON results retain the index identity and the full segment provenance, including SHA-256, character bounds, line bounds and contributing ranks.
- The single Pydantic AI agent uses Gemini native structured output. Every claim carries one or more evidence IDs and an inference flag. Local validation checks current-run IDs and consistency between the status, claims and limitations. It can request one correction, with at most two model responses. Empty retrieval reports insufficient evidence locally. Gemini output uses a 2,048-token cap, a 30-second request timeout and a 60-second generation deadline. The SDK's automatic retries are disabled. The preserved retrieval engine performs no generation work.
- `generation` is an optional extra pinned to `pydantic-ai-slim[google]==2.78.0`. The lock selected `google-genai==2.34.0`. Every existing dependency record except the ARI project metadata matched the baseline. PyTorch remained `2.7.1+cu126` with CUDA runtime 12.6 and `torch.cuda.is_available()` returned `True` on the RTX 2050. The release wheel includes the generation modules and excludes `.env`.
- Default model `gemini-3.1-flash-lite` is configurable through `ARI_GEMINI_MODEL`, `ari ask --model` and `Ari.ask(model=...)`. An authenticated model lookup returned version `3.1-flash-lite-05-2026` and confirmed `generateContent` access. The provider response identified `gemini-3.1-flash-lite`. Google's listed standard paid rates are $0.25 per million text input tokens and $1.50 per million output tokens including thinking, with a free tier and project-specific quotas. [Model capabilities and pricing](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite) · [Gemini API quotas](https://ai.google.dev/gemini-api/docs/rate-limits)

#### Live Gemini checks on public repositories

On 2026-12-04, the Python API and fresh CLI processes used copies of the finalized indexes for humanize (`2968d44280a68f775db73ddeb2f2fc6c05edac84`) and Chi (`71307f9b7e4e9527638bc951c42b782cd1560331`). Before generation, all 468 stored chunks were checked against the pinned Git blobs for exact text, SHA-256, offsets and line labels. The credential was loaded into the process with `uv run --no-sync --env-file .env`.

| Question | Returned status | Manual review | Local context tokens | Gemini input / output tokens | Generation time |
| --- | --- | --- | ---: | ---: | ---: |
| humanize `naturaltime` tense and `now` | Answered | Cited the datetime/timedelta branch and `a moment` case. The answer omitted the `when` override and numeric-input behavior. | 3,743 | 5,327 / 247 | 2.98 s |
| humanize three-item list formatting | Answered | Markdown CLI cited `lists.py` and correctly described comma joining and the final `and`. | — | 6,010 / 100 | 2.63 s |
| Chi `URLParamFromCtx` | Answered | JSON CLI cited `context.go` and identified the routing-context lookup. It omitted the empty-string fallback. | 3,859 | 6,377 / 203 | 2.90 s |
| humanize `intcomma` locale parsing and rendering | Answered | Correctly explained separator lookup. Retrieval omitted essential parsing and rendering spans, and the answer did not acknowledge that gap. | 3,944 | 6,082 / 263 | 3.01 s |
| Chi `GetHead` handoff to the router | Answered | Correctly described the middleware fallback. The cited middleware shows the override and handoff, while the router's lookup and handler dispatch implementation was absent from the packed evidence. | 3,921 | 6,224 / 233 | 3.17 s |
| Chi custom `X-Trace-Id` handling and `TestRequestID` | Answered | Cited the implementation and test. Both support reading the configured header, storing the supplied ID and checking its downstream value. | 3,986 | 6,272 / 269 | 3.56 s |
| humanize IPv6 compression helper | Insufficient evidence | Returned zero claims with an explicit evidence gap. | 3,959 | 5,505 / 39 | 2.30 s |
| humanize `naturaltime` tense plus IPv6 compression | Partial | Explained the supported tense rules and identified the missing IPv6 evidence. | 3,970 | 5,678 / 162 | 3.06 s |

The table uses the last result for repeated cases. The seven initial answers and five follow-up answers all carried valid run-local IDs where claims were present, and each reported one structured model response. JSON results recorded zero reported cached or reasoning tokens. The successful public-repository calls used 70,716 input and 2,318 output tokens including the follow-ups. Part 1 counts the packed Markdown locally. Gemini counts its full prompt and schema under the provider tokenizer. The Markdown CLI check recorded the provider counts. Generation time includes the provider round trip and output validation, outside retrieval and packing time.

The first public-repository request timed out. A model lookup and two small synthetic structured-output requests succeeded before the public run was retried. An invalid-key CLI request returned HTTP 400, exit code 1 and empty stdout. The displayed error gave configuration guidance without echoing the provider body or the credential. The offline suite exercises rate limits, network and timeout errors, invalid citations, malformed output and bounded correction. The live smoke tests did not deliberately induce a rate limit or model-correction request.

The follow-up prompt explicitly asked Gemini to assess each requested step and identify missing implementation. `intcomma` and `GetHead` still returned `answered` with incomplete evidence. These cases show why successful citation-ID validation cannot establish that the citations support every claim or that an answer covers every part of a question.

#### Offline and compatibility checks

- `.venv\Scripts\python.exe -m pytest -q tests/test_grounded_generation.py --basetemp .uv-cache/part2-phase1/pytest-focused-verified` passed 14 cases in 11.40 s with `TIKTOKEN_CACHE_DIR=data/tokenizers`. The focused checks used offline Pydantic AI function models. The managed sandbox produced a Windows invalid-handle exit during shutdown after printing 14 passed. The rerun outside the sandbox exited 0.
- After `uv --cache-dir .uv-cache sync --locked --no-extra generation --offline`, the base environment had neither the generation package nor credentials loaded. `Ari.search` returned the same 50 BuildFlow `parse_depfile` candidates as the Phase 0 snapshot. CLI `search --mode optimized --budget 1200 --format json` matched the Phase 0 JSON excluding timing, and its 1,130-token Markdown context matched byte for byte. `ari ask` reported the missing extra on stderr and exited 1. The extra was restored from cache with `uv --cache-dir .uv-cache sync --locked --extra generation --offline`.
- `.venv\Scripts\python.exe -m pytest -q --basetemp .uv-cache/part2-phase1/pytest` passed all 30 tests in 89.00 s, including the 16 Part 1 regressions and the real CUDA incremental indexing and Qdrant hybrid retrieval fixture. It ran with `ARI_TEST_MODEL_CACHE=data/models`, `TIKTOKEN_CACHE_DIR=data/tokenizers`, `ARI_TEST_DEVICE=cuda`, `HF_HUB_OFFLINE=1` and CocoIndex loopback access. Typer emitted two deprecation warnings for Click's stream helpers.
- `uv --cache-dir .uv-cache lock --check --offline`, `uv --cache-dir .uv-cache pip check`, `.venv\Scripts\python.exe -m compileall -q ari tests evaluation` and an offline wheel build passed. Both plans, the Part 1 evaluation documentation and data, and the installed PyTorch version file retained their SHA-256 digests.

The implementation and validation run stopped after Phase 1 on 2026-12-04. Phase 2 repository navigation and bounded investigation await separate authorization.

### Phase 2 — Agentic repository investigation

The Phase 2 authorization added `Ari.investigate` and `ari investigate` alongside the existing one-shot `ask`. A single Pydantic AI agent uses Gemini function calls to choose follow-up tools. The run-local ledger records verbatim source, repository and file identity, half-open Unicode offsets, line ranges, tool and round. A final claim can cite an ID only after a successful model request included that tool's source response. Markdown shows claims, limitations and cited paths. JSON also records the ledger, individual tool timings, model timings, usage and termination.

Hybrid search reuses optimized Part 1 retrieval. Literal search uses ripgrep 15.2.0 in the Windows check. Exact search and Serena operate on temporary projections of currently eligible indexed files. Scope checks reject traversal, links, ignored and excluded files. ARI checks current hashes before returning source from any tool. A changed or unindexed file requires a refresh. Serena receives a minimal Go module declaration and version for local imports, with module downloads and automatic toolchain selection disabled.

The defaults allow 8 model responses, 6 repository tool calls, 2,000 `cl100k_base` tokens per serialized tool response, 30,000 cumulative Gemini input tokens, 4,096 cumulative output tokens and a 90-second deadline. The Gemini Developer API token-counting implementation in Pydantic AI 2.78.0 omits the tool schemas and system instruction from its preflight request. ARI uses provider-reported cumulative usage checks after each response and caps the next output request by the remaining output budget. Deadline cancellation can wait for a running local embedding operation to return.

#### Serena on Windows

Serena 2.1.0 ran in a separate Python 3.12 environment. The optional ARI `navigation` extra pins MCP 2.2.0. The adapter uses a fixed stdio tool allowlist for symbol definitions, references and file outlines. It turns available line locations into source evidence through ARI's own hash-checked reads and retains outlines as navigation metadata. The Windows probe exercised each operation through the adapter on both repositories and observed process cleanup after the calls.

With BasedPyright 1.39.9, the adapter located humanize's `intcomma` definition at `src/humanize/number.py:113–178`, returned 12 references at the adapter's result cap, and returned the file outline. With Go 1.27.4 and gopls 0.24.0, the initial unscoped Chi `GetHead` lookup timed out. The file-scoped lookup located `middleware/get_head.go:10–39`, the reference query located `TestGetHead` at `middleware/get_head_test.go:13`, and the outline returned `GetHead`. The reference probe checked that each returned line contained the requested identifier.

BuildFlow's CMake configuration targets Linux. Windows clangd 21.1.4 returned `invalid AST` on definitions, references and outlines, both without a compilation database and with a synthetic compilation database in a temporary projection. A real Linux-generated compilation database was unavailable to this run. ARI enables Python and Go symbol navigation. BuildFlow uses hybrid, exact and source-range tools. The exact-search check returned `src/scanner/depfile.cpp:33` for `parse_depfile`.

#### Targeted evidence recovery

The public fixtures were humanize `2968d44280a68f775db73ddeb2f2fc6c05edac84` and Chi `71307f9b7e4e9527638bc951c42b782cd1560331`. The preflight matched all 468 indexed chunks across 135 files to clean pinned Git contents, including SHA-256, source ranges and line labels. The local comparison used the existing 4,000-token one-shot retrieval and then prescribed follow-ups using the real Phase 2 tools and CUDA retrieval. Counts below use the existing judged evidence requirements.

| Question | One-shot evidence | First investigation search | After prescribed follow-up | Follow-up source |
| --- | ---: | ---: | ---: | --- |
| humanize `intcomma` locale parsing and rendering | 1/3 | 1/3 | 3/3 | `src/humanize/number.py:144–178` completed the normalization and rendering requirements. |
| Chi `GetHead` router handoff | 1/2 | 1/2 | 2/2 | `mux.go:458–485` completed the routing-method lookup and dispatch requirement. |

The humanize sequence ran hybrid search, literal search and two range reads in 2.24 s of local tool time. It serialized 2,966 local tool-response tokens. The Chi sequence ran hybrid search, literal search and one range read in 2.45 s and serialized 2,315 local tool-response tokens. Both local tool checks used prescribed queries and ranges.

#### Regression and packaging checks

- `.venv\Scripts\python.exe -m pytest -q -rs --tb=short --basetemp .uv-cache/part2-phase2/pytest-cuda` passed all 40 tests in 128.48 s. The run used cached models with `HF_HUB_OFFLINE=1`, `ARI_TEST_DEVICE=cuda`, `ARI_TEST_MODEL_CACHE=data/models` and `TIKTOKEN_CACHE_DIR=data/tokenizers`. It included 16 Part 1 checks, 14 Phase 1 generation checks and 10 Phase 2 checks. Two Typer deprecation warnings were reported. The earlier sandboxed run passed 38 tests, skipped one junction test and failed the CUDA fixture's junction creation. The permitted rerun outside the sandbox exercised both junction checks.
- `uv --cache-dir .uv-cache lock --check --offline`, `uv --cache-dir .uv-cache pip check`, `.venv\Scripts\python.exe -m compileall -q ari tests evaluation` and an offline wheel build passed. The build used a workspace-local temporary directory after Windows blocked the initial sandbox trampoline setup. Every existing dependency lock record matched except the ARI project metadata. The installed PyTorch remained 2.7.1+cu126. Both plans and the Part 1 evaluation documentation, dataset and result artifacts retained their SHA-256 digests.
- An offline CLI smoke check on the pinned humanize index parsed the structured JSON result, rendered its source citation in Markdown, and verified that Markdown diagnostics reached stderr. The final wheel contained all investigation and navigation modules and excluded credentials, runtime data and tests.

#### Live Gemini comparison

After the explicit live-validation authorization, `AGENTS.md` was updated and `uv --cache-dir .uv-cache sync --locked --extra generation --extra navigation` installed MCP 2.2.0 in the existing `.venv`. The locked environment check and `uv pip check` passed. Pydantic AI 2.78.0, Google Gen AI 2.34.0 and PyTorch 2.7.1+cu126 stayed pinned. Before each batch, the runner rechecked the public origins, clean checkout SHAs and all 468 indexed chunks against the Git blobs.

Both modes used `gemini-3.1-flash-lite` and the original Part 1 dataset questions `hu04` and `chi03`. `ask` used its default 4,000-token retrieval. `investigate` used its default limits with Serena enabled. The runner supplied only the question to each entry point. It recorded Gemini's tool arguments and judged evidence coverage after the run. Wall times include initialization and local work. Provider tokens count successful responses with usage, including responses before a later transport failure.

The first pass timed out on both one-shot calls. For `intcomma`, Gemini chose `search_repository("intcomma")` and `file_outline("src/humanize/number.py")` before a timeout. The two responses used 4,219 input and 40 output tokens over 21.51 s wall time. Zero of three evidence requirements were complete. For `GetHead`, Gemini chose `search_repository("GetHead middleware")` and received the middleware evidence before HTTP 503. The one response used 1,094 input and 18 output tokens over 17.79 s wall time. One of two requirements was complete. Both returned `insufficient_evidence`. The next `intcomma` investigation stopped on HTTP 503 before any successful response or tool call, after 2.86 s wall time.

On the retry, both one-shot answers completed. The `intcomma` answer correctly explained the locale lookup and marked itself `partial` because normalization and rendering were absent from the evidence. Its one response used 6,082 input and 309 output tokens, with 3.77 s generation time and 14.74 s wall time including the cold embedding model load. It received and cited 1 of 3 evidence requirements. The next two default-transport `intcomma` investigations timed out. The first had zero successful responses at 5.79 s wall time. The second completed one `search_repository("intcomma")`, recovering part of the normalization span, and stopped on a confirmed read timeout at 42.35 s wall time with 1,083 input and 17 output tokens. Both returned insufficient evidence.

| `GetHead` run | Status | Requirements delivered / cited | Responses / tools | Gemini input / output | Gemini / tools / wall seconds |
| --- | --- | --- | --- | --- | --- |
| `ask` | Answered | 1 of 2 / 1 of 2 | 1 / 0 | 6,224 / 252 | 2.99 / 0.36 retrieval / 3.47 |
| `investigate --serena` | Answered, completed | 1 of 2 / 1 of 2 | 7 / 6 | 25,221 / 397 | 16.90 / 26.22 / 44.37 |

Gemini selected, in order, `search_repository("GetHead middleware")`, `file_outline("middleware/get_head.go")`, `read_source("middleware/get_head.go", 1, 39)`, `find_symbol("RouteContext")`, `find_symbol("Context")`, and `read_source("context.go", 45, 79)`. The outline and both symbol lookups succeeded through Serena. The final answer cited only `middleware/get_head.go:1–39`. It correctly described the HEAD match, the GET routing-context override and the original request handoff. It asserted that the router used the override and dispatched the original request without retrieving or citing `mux.go:465–481`. The one-shot answer also marked its incomplete trace answered. The completed investigation used all six tool calls and independently recovered no additional judged evidence for this question. Both completed runs reported zero cached and reasoning tokens.

The unsupported IPv6 premise produced `insufficient_evidence` in both modes. The baseline abstained after one response with 5,505 input and 52 output tokens in 3.91 s wall time. The agent chose four hybrid searches, an outline of `src/humanize/__init__.py`, then attempted to read lines 1–50 of that file. The cumulative input check stopped execution before the last read. Six responses used 39,418 input tokens, including 12,154 cached tokens, and 137 output tokens in 24.35 s wall time. The run returned no claims with `usage_limit`. The 30,000 input threshold is checked after each response, which accounts for the measured overrun.

Two responses in that live run measured 2,001 local tokens against the 2,000-token per-tool cap. The serializer now checks the final envelope after setting the truncation status and removes the last entries if needed, keeping the ledger aligned with what was returned. A focused regression covers that boundary.

After the fix and MCP install, `.venv\Scripts\python.exe -m pytest -q -rs --tb=short --basetemp .uv-cache/part2-phase2/pytest-live-final` passed all 41 tests in 70.74 s, including the CUDA fixture. The lock check, dependency check, compilation and rebuilt offline wheel also passed.

#### Follow-up on transport failures

The diagnostics confirmed both connection and read timeouts. A validation-only pass gave both modes 15 s to connect and 55 s to read. The original prompts, model, retrieval, tools and whole-run limits stayed the same. These timeouts were set in the comparison runner. The application defaults stayed the same.

| Case and mode | Result | Requirements delivered / cited | Responses / tools | Gemini input / output | Gemini / wall seconds |
| --- | --- | --- | --- | --- | --- |
| `intcomma`, one-shot | Partial, completed | 1 of 3 / 1 of 3 | 1 / 0 | 6,082 / 316 | 9.55 / 22.15 |
| `intcomma`, investigation | Insufficient evidence, HTTP 503 | 0 of 3 / 0 of 3 | 4 / 4 | 11,550 / 100 | 14.73 / 31.58 |
| Chi custom RequestID and `TestRequestID`, one-shot | Answered, completed | 2 of 2 / 2 of 2 | 1 / 0 | 6,272 / 333 | 8.03 / 8.79 |
| Chi custom RequestID and `TestRequestID`, investigation | Insufficient evidence, HTTP 503 | 2 of 2 / 0 of 2 | 2 / 2 | 4,472 / 54 | 61.17 / 63.53 |

For `intcomma`, the agent selected `search_repository("intcomma")`, `file_outline("src/humanize/number.py")`, `find_symbol("thousands_separator")`, and `read_source("src/humanize/i18n.py", 183, 193)`. The tool sequence took 15.11 s and covered part of the normalization and locale lookup requirements. It did not retrieve the missing normalization or rendering spans before HTTP 503. The one-shot answer again correctly identified the missing spans. For RequestID, `search_repository("RequestID middleware Chi")` recovered both judged requirements. Gemini then chose `read_source("middleware/request_id.go", 1, 60)` before HTTP 503. The one-shot answer correctly linked the header lookup, context propagation and test assertion. Both cases reported zero cached and reasoning tokens in this pass.

In the symbol-reference check, Gemini chose `search_repository("URLParamFromCtx")`, `exact_search("URLParamFromCtx")`, `file_outline("mux_test.go")`, and `read_source("mux_test.go", 960, 1000)`. It collected 2 of 2 evidence requirements, including `context.go:18–22` and the test handlers passing `hubID` and `hubSlug` at `mux_test.go:982` and `988`. HTTP 503 interrupted synthesis. Four responses used 11,611 input and 95 output tokens over 69.81 s in Gemini, 15.97 s in tools and 87.71 s wall time, with zero cached or reasoning tokens. Earlier attempts on this question and on RequestID had stopped on timeouts before returning evidence.

For the standalone `URLParamFromCtx` functionality question, a default-transport attempt found the required definition with `search_repository("URLParamFromCtx")` before a read timeout. It returned no claims and used 1,066 input and 19 output tokens in 33.08 s wall time. The longer-timeout run stopped at 56.00 s before any successful response. These provider failures prevented live review of final answers for the standalone functionality and symbol-reference questions.

One last autonomous `intcomma` attempt allowed one SDK retry per request with a 15 s connect timeout and the usual 30 s read timeout for that validation run. Gemini returned HTTP 503 again. It generated no usable response and executed no repository tools. The run ended after 36.92 s wall time with `provider_error` and `insufficient_evidence`. The run reported zero successful responses and therefore supplied no provider usage counts.

The live comparison established that the agent can choose and execute Serena, exact search and source-range calls. It found both the definition and test evidence in the symbol-reference case before a provider failure. It did not improve grounded completeness for `GetHead` in the completed pair. Independent recovery of all `intcomma` evidence remains unverified because every autonomous run ended at a provider error or timeout. The prescribed local evidence recovery above provides a separate check that the missing ranges are accessible through ARI.

The working comparison runner and per-run JSON, including actual tool arguments and evidence IDs, are in `.uv-cache/part2-phase2/compare.py` and `.uv-cache/part2-phase2/live-20261204-*` respectively. The live validation run stopped at Phase 2.

#### Simplified investigation follow-up

The existing agent now exposes only hybrid search, case-sensitive literal search and source-range reads. The `investigate` CLI and Python entry point dropped the Serena option. The standalone adapter and previously documented C++ limitation are retained. The application still uses the same Gemini model, Pydantic AI loop and citation validator. Tool responses carry evidence ID, path, line range and verbatim source in a JSON object, with status and a message when needed. Full hashes and offsets remain in the local evidence ledger.

Hybrid search is capped at 1,000 `cl100k_base` tokens, or the configured tool cap if smaller. Literal search and targeted reads retain the configured cap, 2,000 tokens by default. Reads can return a complete requested range above 100 lines when it fits. The shorter instructions direct Gemini to check named function bodies and follow the code that consumes a value, reuse visible lines and name missing implementation steps.

The live comparison used `gemini-3.1-flash-lite` and the same pinned public fixtures and original questions `hu04` and `chi03`. The runner reverified 468 chunks before generation. In the first simplified `intcomma` attempt, Gemini selected both missing parsing and rendering ranges and cited 2 of 3 requirements. The locale lookup and defaults requirement was missing. It returned `answered` after six tools and seven responses, using 16,544 input and 495 output tokens in 52.71 s wall time. The runner then failed while serializing a Decimal in the per-turn usage log. The summary was recoverable, but the answer text and tool arguments were unavailable from that partial file. The runner was corrected to store integer token fields, and the two-question comparison was rerun.

The offline CUDA regression command `.venv\Scripts\python.exe -m pytest -q -rs --tb=short --basetemp .uv-cache/part2-phase2/pytest-simplified` passed all 41 tests in 81.14 s. The checks include the three-tool surface, the hybrid cap, the native object response, a full 161-line targeted read, source provenance and the existing citation rules. The lock check, installed-dependency check and compilation also passed. The Part 1 plan and evaluation artifacts retained their recorded digests.

The verified rerun used the application defaults and saved complete traces in `.uv-cache/part2-phase2/live-20261204-simplified-verified`. The comparison rows for `ask` and the prior agent come from the saved Phase 2 runs on the same questions, model and revisions. These are individual observations. Wall times include startup and any cold local embedding load.

| Question and run | Requirements delivered / cited | Responses / tools | Gemini input / output | Gemini / wall seconds | Result |
| --- | --- | --- | --- | --- | --- |
| `intcomma`, one-shot `ask` | 1 of 3 / 1 of 3 | 1 / 0 | 6,082 / 309 | 3.77 / 14.74 | Partial |
| `intcomma`, prior agent's longest tool sequence | 0 of 3 / 0 of 3 | 4 / 4 | 11,550 / 100 | 14.73 / 31.58 | HTTP 503 |
| `intcomma`, simplified verified rerun | 2 of 3 / 0 of 3 | 5 / 5 | 9,785 / 155 | 12.66 / 35.38 | HTTP 503 |
| `GetHead`, one-shot `ask` | 1 of 2 / 1 of 2 | 1 / 0 | 6,224 / 252 | 2.99 / 3.47 | Answered with missing dispatch evidence |
| `GetHead`, prior agent | 1 of 2 / 1 of 2 | 7 / 6 | 25,221 / 397 | 16.90 / 44.37 | Answered with missing dispatch evidence |
| `GetHead`, simplified agent | 1 of 2 / 1 of 2 | 2 / 1 | 1,980 / 362 | 7.28 / 9.18 | Answered with missing dispatch evidence |

For `intcomma`, the verified sequence was `search_repository("intcomma")`, `read_source("src/humanize/number.py", 146, 165)`, `search_repository("def thousands_separator():")`, `read_source("src/humanize/i18n.py", 1, 45)` and `read_source("src/humanize/i18n.py", 56, 85)`. The targeted read covered normalization. The second hybrid search returned `number.py:149–178`, covering rendering. The `i18n.py` reads missed the helper bodies and defaults. HTTP 503 prevented a final model answer. The application returned `insufficient_evidence` with no claims.

For `GetHead`, the agent performed one `search_repository("GetHead middleware")` and received `middleware/get_head.go:1–39` plus `middleware/get_head_test.go:1–42`. It completed with only the middleware cited. Its limitation explicitly acknowledged that the router's use of the override was assumed, while its status was still `answered`. The run used less input and elapsed time than the prior agent and recovered the same evidence. The largest hybrid payload in the verified pair was 830 local tokens. Neither run reported cached or reasoning tokens.

The simplified path repeatedly recovered the missing `intcomma` implementation ranges in this sample. Grounded completeness remains unresolved for both questions. These checks stopped at Phase 2.

### Final single generation path

On 2026-12-04, `Ari.ask()` and `ari ask` became the only generation entry points. They begin with the existing optimized Part 1 retrieval and send the question plus evidence IDs, paths, line ranges and verbatim text to a single Pydantic AI Gemini agent. The same agent can submit an answer directly or use hybrid, literal or line-range follow-ups. File version hashes, character offsets and the full citation ledger remain local. The generation result retains provider usage and latency and adds follow-up call records and the termination reason.

The default initial context budget remains 4,000 `cl100k_base` tokens. The loop allows up to three repository calls and five model responses, including one output correction. Hybrid tool responses are capped at 1,000 tokens. Literal and targeted read responses are capped at 2,000 tokens. Requests use a 30-second timeout and the generation loop uses a 90-second deadline. Gemini SDK retries are disabled. Empty initial context returns a local `insufficient_evidence` result.

The separate `investigate` entry points and Serena adapter were removed. The navigation extra and MCP dependency were dropped from the lock. Literal search still uses the existing ripgrep integration. Cross-call suppression was closed after the saved-trace replay estimated a 260-token net reduction across the successful requests in the two complete simplified traces. Part 1 keeps its existing within-response merging.

#### Regression checks

- The full Windows CUDA suite passed 41 tests in 124.98 s with cached models, `HF_HUB_OFFLINE=1` and `ARI_TEST_DEVICE=cuda`. The command was `.venv\Scripts\python.exe -B -m pytest -q -rs --tb=short --basetemp .uv-cache/part2-final/pytest-cuda`. The first sandboxed run hit the Windows junction restriction in two fixtures. The permitted rerun exercised both. The tests cover direct answers, follow-up visibility and citations, a rejected oversized tool batch, the three-call/five-response boundary, serialized budgets, source access and real incremental indexing.
- A CUDA replay on copied indexes matched the prior raw rankings and all 12 packed outputs for `bf01`, `hu04` and `chi03` across both packing modes at 2,000 and 4,000 tokens, excluding timing fields. A normal humanize refresh reused all 47 eligible files and preserved the stored points and vectors for 136 chunks. The CocoIndex fingerprint, original index store hashes and Part 1 plan and evaluation files matched their saved copies.
- The offline lock check, wheel build, wheel-content check and Python compilation passed. The wheel exposes the `generation` extra and the same CLI entry point. CLI help exposes `ask` and the existing Part 1 commands.

- After the offline environment sync removed MCP and its unused dependencies, the lock and sync checks and installed-dependency check passed. PyTorch remained `2.7.1+cu126` and Pydantic AI remained `2.78.0`. Importing the base application did not load Pydantic AI. The post-sync focused command `.venv\Scripts\python.exe -B -m pytest -q tests/test_grounded_generation.py tests/test_agentic_investigation.py --basetemp .uv-cache/part2-final/pytest-post-sync-verified` passed all 25 tests in 12.70 s.

#### Live Gemini smoke test

The smoke runner verified both public origins, pinned Git revisions and all 468 indexed chunks against the Git blobs before sending source. The model was `gemini-3.1-flash-lite`. All cases used the production prompts, tools and limits with the default 4,000-token initial budget, except the targeted Chi case, which used the existing budget option at 700 tokens. Earlier attempts encountered connection failures in the network sandbox and timeouts on the permitted run. The successful targeted and unsupported checks used a validation-only transport with a 15-second connect and 55-second request timeout.

| Case | Model responses / repository calls | Gemini input / output tokens | Gemini / wall seconds | Observed result |
| --- | ---: | ---: | ---: | --- |
| Chi `URLParamFromCtx` | 1 / 0 | 6,676 / 144 | 2.40 / 41.66 | Direct answer, cited the definition and fallback in `context.go:1–44`. |
| Chi test-handler lookup | 4 / 3 | 12,236 / 470 | 14.24 / 36.13 | Initial evidence included both call sites. After two hybrid calls, a read of `mux_test.go:900–1000` added the enclosing `bigMux` declaration at line 948. The answer cited the read for the handlers and their enclosing function. |
| humanize unsupported IPv6 premise | 4 / 3 | 28,934 / 129 | 8.34 / 11.54 | Returned `insufficient_evidence` with no claims and no citations. The response used 8,119 cached input tokens and all three follow-ups. Its search result should be read as insufficient support for the premise. |
| Chi `GetHead` | 1 / 0 | 6,461 / 328 | 3.35 / 6.64 | Cited 1 of 2 judged requirements. Gemini marked the answer `answered` and asserted the router handoff without the dispatch code at `mux.go:465–481`. |
| humanize `intcomma` | 0 / 0 | Unavailable | Unavailable / 8.68 and 8.14 | Both permitted default-transport attempts timed out before a model response. Live answer completeness remains unverified. |

Successful citations resolved to supplied source. The targeted tool payloads used 973 and 646 local tokens for the two hybrid results and 1,454 for the read. The unsupported case also stayed under its per-response caps. Its limitation described searches for matching source, and the trace shows three bounded hybrid searches. Cold model initialization contributes to wall time. This small smoke test verifies direct answers, targeted tool use and abstention, with a known grounded-completeness gap for `GetHead` and variable provider availability. The app validates citation IDs and status shape. It relies on the model to judge whether its claims fully cover the question.

The local runner and snapshots are under `.uv-cache/part2-final/`. Work stopped after consolidating and validating the generation path.

### Local developer setup

The standard install includes the Gemini provider and `python-dotenv` at their existing locked versions. A local checkout loads its root `.env` without replacing variables already set in the process. Storage defaults to the checkout's `data/` directory. An explicit data directory takes precedence over `ARI_DATA_DIR`.

- `uv lock --check --offline` passed. The lockfile changes affect only the project's dependency declarations. The installed PyTorch reported `2.7.1+cu126`, CUDA `12.6`, and an available GPU.
- `uv run ari list` found the existing BuildFlow index with 226 chunks. A separate Python check from outside the checkout verified `.env` loading, environment precedence, and the data-directory default and overrides.
- The two existing offline generation test modules passed all 25 tests with `.env` disabled and a fresh Windows temporary directory outside the checkout. Initial runs exposed interference from local credentials and Git ignore rules for fixtures inside the checkout.
- Live `ari ask` verification was deferred during the developer setup change. The follow-up check is recorded below.

### Investigation follow-through

The agent now allows up to eight repository calls and ten model responses, reserving two responses for the answer and a possible citation correction. The prompt directs Gemini to read the missing lines of truncated functions and search for missing definitions or references before reporting a gap. It also directs Gemini to answer as soon as it has sufficient evidence and avoid redundant lookups.

The existing 30-second request timeout, 90-second generation deadline, 30,000-input and 4,096-output cumulative token thresholds, and per-tool caps remain in force. A long context or a slow model response can exhaust those limits before the eighth call.

The focused offline command `.venv\Scripts\python.exe -B -m pytest -q -rs --tb=short tests/test_grounded_generation.py tests/test_agentic_investigation.py --basetemp <external-temp>` passed all 25 tests in 14.29 s with `.env` disabled and the final prompt. The updated boundary cases verify eight consecutive calls followed by an answer and a citation correction, and reject a nine-call batch before any tool runs.

The BuildFlow smoke test ran `uv run ari ask buildFlow "How does run_workers coordinate threads?" --format json` with the default model and context budget. After an initial HTTP 503, the next run received `src/scheduler/scheduler.cpp:1–45` and `79–108` in initial retrieval. A hybrid search returned only source already present. Gemini then read lines 36–77 and cited the result for the condition-variable wait, the unlock around task execution, the dependency updates, and notification. It returned `answered` after two tool calls and three model responses, with 18,901 input tokens and 297 output tokens. The read repeated lines 36–45, so the prompt was tightened to read a known file first and start at the first missing line.

With the final prompt, Gemini chose `read_source` twice and made no searches. It reread visible lines 36–45, then independently fetched the entire missing range at lines 46–78. It cited those missing lines for the wait predicate, mutex release and reacquisition around task execution, successor enqueueing, and worker notification. The result was `answered` with four claims and no declared limitations. The run used three model responses, 17,476 input tokens, 365 output tokens, and 12.80 s of model time. The extra read shows that the instruction to skip visible lines is still advisory. This check covers one BuildFlow question.

### Reserved answer synthesis

The cumulative input-token cap is disabled by default. `ARI_INPUT_TOKEN_LIMIT` enables it for deployments that need an input budget. The eight-tool and per-tool caps are unchanged. Investigation sets aside one model request, up to 30 seconds of the existing 90-second deadline, and at least 1,024 of the existing 4,096 output tokens. When a configured input limit is present, ARI estimates the next request's cost before continuing and gives synthesis priority for the reserved input budget.

If investigation stops without a valid answer, the same agent gets one tools-disabled request with the collected evidence and the existing citation validator. Synthesis can return a supported partial answer. Diagnostics distinguish tool and token limits, timeout, and provider error. Terminal provider errors still exit with a sanitized diagnostic. Provider input counts are available only after responses, so a configured input limit can detect an overrun after it has been billed.

The two focused generation test modules passed all 28 tests in 26.44 s using `.venv\Scripts\python.exe -B -m pytest -q -rs --tb=short tests/test_grounded_generation.py tests/test_agentic_investigation.py --basetemp <external-temp>` with `.env` disabled. The simulated 36,130-input-token run completed after five responses and four tool calls with the default configuration. With a 12,000-token input limit, the simulated run stopped at one tool call and synthesized a cited partial answer at 7,700 total input tokens. Additional checks exercised the output reserve, citation rejection without a second synthesis attempt, the tool limit, the investigation deadline, and transient and terminal provider failures. No live provider call was used for this change.
