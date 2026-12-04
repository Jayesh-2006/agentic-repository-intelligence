# ARI 3.0

Agentic Repository Intelligence indexes a repository and retrieves relevant source code, documentation, and tests. Use the CLI or Python API to inspect ranked results, export source context within a token budget, or ask Gemini a question with file and line citations.

## How it works

1. **Index.** Register a local directory or clone a public GitHub repository. CocoIndex discovers eligible files, splits source, and updates an on-disk Qdrant index. Chunks retain verbatim source, file hashes, and source positions.
2. **Retrieve.** CodeRankEmbed supplies dense vectors and FastEmbed BM25 supplies sparse vectors. Qdrant combines the two result lists with reciprocal rank fusion.
3. **Pack.** Standard and optimized modes select the same chunks in rank order under a Markdown token budget. Optimized mode merges verified overlapping or adjacent ranges from the same file version while retaining their provenance. It preserves gaps and uses the standard rendering if the merged output exceeds the budget.
4. **Answer.** The optional Gemini workflow starts with optimized context. It can run another hybrid search, find a literal identifier with ripgrep, or read a specific line range. Answers cite supplied evidence and can report where it was insufficient.

## Install

Windows PowerShell is the validated setup. Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the ARI checkout.

```powershell
uv python install 3.12
uv sync --locked
uv run --locked ari --help
```

The Windows lock uses the CUDA 12.6 PyTorch build. CodeRankEmbed uses CUDA when available and falls back to CPU. The first index downloads about 550 MB of model files. The first packed search may also download tokenizer data. Qdrant runs in-process, and subsequent indexing and retrieval can run offline with the assets cached.

## Index and search

```powershell
uv run --locked ari add https://github.com/pallets/itsdangerous --ref 2.2.0
uv run --locked ari index itsdangerous
uv run --locked ari search itsdangerous "How does timestamp validation reject expired signatures?" --limit 5
uv run --locked ari search itsdangerous "TimestampSigner" --mode optimized --budget 2000 --format markdown --output context.md
```

To use a local repository, pass its directory to `ari add`. Use `ari list` to find the repository name or ID. Run `ari refresh REPOSITORY` after editing the registered checkout. A GitHub registration is a shallow clone, and refresh indexes the working tree as it exists on disk.

Packed output supports Markdown and JSON. JSON includes the rendered context, source ranges, file hashes, ranking provenance, and token counts. The budget applies to the full rendered Markdown, including headings and fences, using `cl100k_base` by default.

ARI stores its registry, managed clones, indexes, and model cache in `data/`. Set `ARI_DATA_DIR` or pass `ari --data-dir PATH` to use another location. For a reusable tokenizer cache, set `TIKTOKEN_CACHE_DIR` before the first packed search.

## Ask a question

Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in the environment or in a private `.env` file at the ARI checkout root. Install [ripgrep](https://github.com/BurntSushi/ripgrep#installation) to enable literal search.

```powershell
uv run --locked ari ask itsdangerous "Where is TimestampSigner implemented?" --format json
```

The default model is `gemini-3.1-flash-lite`. Use `--model` or `ARI_GEMINI_MODEL` to override it. The default initial context budget is 4,000 tokens. Follow-up tools and model requests have separate budgets and time limits. ARI sends the question, selected source, relative paths, and line ranges to Gemini. Use source you have permission to send to that provider. Local search and context export work without a Gemini key.

## Python API

```python
from ari import Ari

ari = Ari()
repo = ari.add(r"C:\path\to\your-repo")
ari.index(repo.id)

query = "Where are requests validated?"
result = ari.retrieve(repo.id, query, mode="optimized", token_budget=2000)
print(result.context, end="")
```

Use `ari.search(repo.id, query)` for raw ranked chunks or `ari.ask(repo.id, query)` for a Gemini answer with citations.

## Evaluation

The [retrieval evaluation](docs/EVALUATION.md) used 24 queries across pinned versions of BuildFlow, humanize, and Chi. The post-correction run used the same cases, including 21 with judged source requirements and three unsupported premises. Reproducing the BuildFlow cases requires a checkout at the recorded revision.

| Metric | Result |
| --- | ---: |
| Judged evidence recall in the top 10 | 72.2% |
| Judged evidence recall in the candidate pool | 94.4% |
| Judged evidence delivered at 2,000 tokens | 74.6% |
| Judged evidence delivered at 4,000 tokens | 77.0% |

Optimized packing preserved the exact source coverage of standard packing in all 48 query-and-budget comparisons. On the positive queries, it used 0.92% fewer rendered tokens at 2,000 tokens and 1.11% fewer at 4,000 tokens. The [implementation status](docs/STATUS.md#part-2) records Gemini smoke tests and their outcomes separately.

### Limitations

- The evaluation used modest repositories on one Windows CUDA machine. Some cross-file requirements remained outside the candidate pool.
- Unsupported premises can still return ranked chunks. Fusion scores express rank, and additional source may be needed to answer a question.
- Citation validation checks that the cited evidence was supplied to the model. The model can still overstate what that evidence establishes, as observed in a live smoke test.

## Previous versions

The original ARI offered a Streamlit interface for repository investigation. ARI 2.0 explored plain-text snapshots, BM25Plus retrieval, and Gemini answers with source citations. ARI 3.0 makes local hybrid retrieval and budgeted context export available through a CLI and Python API. [Original ARI source](https://github.com/Jayesh-2006/agentic-repository-intelligence/tree/81dc17ada186ad01965b13516a892c53645d8612)
