# ARI 3.0

ARI is a standalone repository retrieval engine with a CLI and Python API. CocoIndex discovers files, splits source and incrementally synchronizes persistent local Qdrant. CodeRankEmbed and BM25 supply the dense and sparse search vectors. Qdrant combines the two rankings using reciprocal rank fusion (RRF). ARI can return ranked chunks or assemble verbatim source into budgeted Markdown and JSON.

The `ask` command answers repository questions with Gemini. It starts with optimized retrieval and can fetch additional source before citing the evidence it used.

## Install on Windows

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the ARI directory, run:

```powershell
uv python install 3.12
uv sync --locked
```

The lockfile selects the CUDA 12.6 PyTorch wheel on Windows. CodeRankEmbed uses CUDA when PyTorch detects an available GPU and uses the CPU otherwise. The first index downloads approximately 550 MB of model files from Hugging Face. Later indexing and search can use those files offline. BM25, file processing and Qdrant run on the CPU. Qdrant runs in-process and stores data on disk.

## Use the CLI

```powershell
uv run --locked ari add D:\projects\my-repository
uv run --locked ari add https://github.com/pallets/itsdangerous --ref 2.2.0
uv run --locked ari list
uv run --locked ari index itsdangerous
uv run --locked ari search itsdangerous "How does timestamp validation reject expired signatures?" --limit 5
uv run --locked ari search itsdangerous "TimestampSigner" --limit 5 --format json
uv run --locked ari refresh itsdangerous
uv run --locked ari remove itsdangerous
```

Use the repository ID from `ari list` when names collide. `refresh` reconciles the files in the registered working directory, including uncommitted changes. A GitHub registration is a shallow checkout of the default branch or the supplied branch or tag. Refresh uses that checkout as it exists on disk. Use `ari index REPOSITORY --rebuild` when the index format changes or you need to recreate an index. `remove` deletes the repository's index and registry entry, plus the clone for a GitHub registration. A registered original local directory stays in place.

## Pack and export context

```powershell
uv run --locked ari search itsdangerous "TimestampSigner" --mode standard --budget 4000
uv run --locked ari search itsdangerous "TimestampSigner" --mode optimized --format markdown --output context.md
uv run --locked ari search itsdangerous "TimestampSigner" --mode optimized --budget 1200 --format json --output context.json
```

Both modes select the same chunks in Qdrant rank order using the exact cost of standard Markdown. Standard renders the selected chunks separately. Optimized then merges overlapping or adjacent ranges from the same indexed file version and keeps the original selection and its ranks. It returns the standard rendering if merged Markdown exceeds the budget. The renderer orders file versions by their best accepted rank, shows ranges in source order, and marks gaps. `search` without `--mode` returns raw results.

Packed output defaults to Markdown on stdout. Use `--output` to write a new UTF-8 file. JSON includes the exact Markdown `context`, segment text and source locations, index identity, rank decisions and statistics. The budget counts the full Markdown string with `cl100k_base`, including formatting. JSON metadata is outside the context budget. A budget of zero or one too small for any candidate yields empty context. `--tokenizer` selects a different available tiktoken encoding.

The first use of a tokenizer can download its vocabulary. For a persistent offline cache, set `TIKTOKEN_CACHE_DIR` before the first packed search and reuse the same path in later sessions. For example, from the project root, set `$env:TIKTOKEN_CACHE_DIR = Join-Path (Get-Location) 'data\tokenizers'`. The Python API uses the same cache setting.

`same_selection_assembly_savings_tokens` is the standard token count minus the final token count for the same selection. `duplicate_source_chars_eliminated` counts repeated characters removed during assembly. Its subset `contained_source_chars_skipped` counts characters in fully covered ranges omitted as separate segments. Their ranks remain part of the merged provenance and their decisions remain `accepted`. `assembly_fallback` records whether optimized mode returned the standard rendering because the merged version exceeded the budget.

## Ask a repository question

The standard install includes the Gemini provider. Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in the environment or in the project-root `.env` file. ARI loads that file automatically and preserves variables already set in the process environment. Keep the file private. Git ignores `.env` files. [Google AI Studio key setup](https://ai.google.dev/gemini-api/docs/api-key)

```powershell
uv run ari list
uv run ari ask itsdangerous "How does timestamp validation reject expired signatures?"
uv run ari ask itsdangerous "Where is TimestampSigner implemented?" --budget 2000 --format json
```

`ask` sends the question, selected source text, repository-relative paths and line labels to the Gemini API. Use it with public source or source you have permission to send to Google. Indexing and `search` run locally after setup.

The default model is `gemini-3.1-flash-lite`. Set `ARI_GEMINI_MODEL`, pass `--model`, or use the Python `model=` argument to choose another Gemini model that supports function calling. `--budget` defaults to 4,000 `cl100k_base` tokens of optimized Markdown. ARI supplies the selected verbatim segments as JSON with evidence IDs, paths and line numbers. Provider input tokens are counted separately from the local packing budget.

Gemini answers directly when the initial evidence is sufficient and can make up to eight follow-up calls to fill gaps. `search_repository` retrieves related source with a 1,000-token response cap. `exact_search` finds case-sensitive literal matches and `read_source` reads inclusive line ranges, including the missing lines of a truncated function. Both use a 2,000-token response cap. Install ripgrep to enable literal search. Follow-up source is checked against the indexed file hash. After editing a worktree, run `ari refresh REPOSITORY` to ask about the new version. [Install ripgrep](https://github.com/BurntSushi/ripgrep#installation)

An answer can use up to ten model responses. If investigation hits a limit before producing a valid answer, ARI reserves one request with repository tools disabled and asks Gemini to answer from the collected evidence. The 90-second generation deadline sets aside up to 30 seconds for synthesis, and each Gemini request has a 30-second timeout. ARI also sets aside output tokens within the 4,096-token cumulative output limit. An active local embedding operation can delay shutdown. If initial retrieval selects no source, ARI returns `insufficient_evidence` locally.

Markdown answers include claims, cited paths and line ranges, evidence gaps, and why investigation stopped. JSON also includes the exact source slices, offsets, file hashes, index identity, packing statistics, follow-up timings and provider token usage. Stop reasons distinguish `tool_limit`, `token_limit`, `timeout`, and `provider_error`. Citation validation checks that every ID was supplied to the model. Terminal provider failures are reported on stderr with a nonzero exit code.

```python
from ari import Ari

result = Ari().ask("itsdangerous", "Where is TimestampSigner implemented?", token_budget=2000)
print(result.to_markdown(), end="")
```

The Python API uses the same environment and `.env` settings. Run your script with `uv run python your_script.py`.

## Configuration

| Setting | Default | Purpose |
| --- | --- | --- |
| `ARI_DATA_DIR` | Project-root `data/` | Registry, managed clones, CocoIndex state, Qdrant and model downloads. For a local checkout, the default is resolved from the ARI source location. `ari --data-dir PATH` takes precedence over `ARI_DATA_DIR`. |
| `ARI_INPUT_TOKEN_LIMIT` | Unset | Optional positive cumulative Gemini input-token limit for production. ARI estimates when to stop investigation and reserves room for synthesis. Gemini's reported counts are checked after each response. |
| `ARI_EMBED_BATCH_SIZE` | `16` | Maximum inputs per CodeRankEmbed batch. Set a smaller positive value for less VRAM use. ARI halves the effective batch and retries after a CUDA out-of-memory error. |
| `search --limit` | `50` | Maximum fused candidates returned. |
| `search --prefetch` | `50` | Candidate limit for each retrieval leg. |
| `search --budget` | `4000` | Maximum rendered context tokens for standard and optimized modes. |

Use a dedicated data directory and run one ARI operation at a time per directory. Once the model assets are cached, `HF_HUB_OFFLINE=1` makes subsequent use explicitly offline. To select the CPU for a session, set `$env:CUDA_VISIBLE_DEVICES = '-1'` before starting ARI.

## Python API

```python
from dataclasses import asdict

from ari import Ari, pack_context

ari = Ari()
repository = ari.add(r"D:\projects\my-repository")
ari.index(repository.id)
query = "How are tasks scheduled?"
result = ari.retrieve(repository.id, query, mode="optimized", token_budget=1200)
print(result.context, end="")
metadata = asdict(result)

# Compare both modes on one retrieved pool.
pool = ari.search(repository.id, query)
standard = pack_context(pool, mode="standard", token_budget=1200)
optimized = pack_context(pool, mode="optimized", token_budget=1200)

ari.refresh(repository.id)
```

Reuse the `Ari` instance to keep the loaded model in memory. Each result includes verbatim text, a repository ID, a relative path, a SHA-256 hash of the file bytes, and a ranking score. Offsets use half-open Unicode character positions in the decoded file, including any UTF-8 BOM. Line numbers are 1-based and inclusive. A higher RRF score indicates a higher fused ranking.

File selection covers common source, documentation, configuration and test formats, including `go.mod`, `go.work`, `meson.build`, `meson.options`, `requirements.in` and `.mk` files. Refresh picks up these paths in an existing compatible index. Discovery honors ignore rules, excludes links and reparse points, and skips non-UTF-8, binary and oversized files. The limit is 512 KiB per file. Known credential filenames and generated directories are filtered by path. Keep the worktree stable during refresh and use ignore rules for sensitive files with ordinary names.

## Evaluation and limits

The CUDA evaluation used 24 queries across pinned BuildFlow, humanize and Chi checkouts. In the post-correction regression, candidate-pool recall reached 94.4% across the 21 positive queries. Optimized packing preserved standard's selected source in every pair and saved about 1% of rendered tokens at the tested budgets. The comparison uses the same cases that informed the corrections. [Evaluation report and reproduction commands](docs/EVALUATION.md)

Hybrid search can miss parts of a cross-file dependency and can return ranked chunks for unsupported premises. RRF scores indicate rank. The greedy packer works with whole chunks, and optimized mode leaves space recovered during assembly unused. Validation covers modest local repositories on Windows.

## Tests

```powershell
uv run --locked pytest -q
```

The live fixture uses the same model assets and persistent Qdrant mode as normal indexing, with disposable index state. To enable it after the first index, point it at the model cache from your ARI data directory:

```powershell
$env:ARI_TEST_MODEL_CACHE = Join-Path (Get-Location) 'data\models'
$env:HF_HUB_OFFLINE = '1'
uv run --locked pytest -q
```

In a separate shell, set `$env:PYTHON_DOTENV_DISABLED = '1'` and clear any `GEMINI_API_KEY` or `GOOGLE_API_KEY` variables before running the offline generation tests with `uv run --locked pytest -q tests/test_grounded_generation.py tests/test_agentic_investigation.py`. Keep pytest's temporary fixtures outside the checkout so the project's Git ignore rules leave them visible to the tests. Generation validation and historical experiments are recorded in [Implementation status](docs/STATUS.md#part-2).
