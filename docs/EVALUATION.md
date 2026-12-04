# ARI evaluation and Part 1 regression

The original Phase 3 baseline appears below. The [Part 1 finalization](#part-1-finalization) section compares it with the post-correction run on the same dataset.

## Method

The [dataset](../evaluation/dataset.json) contains 24 queries across three pinned repositories. There are 21 positive queries and three plausible queries for features absent from the corresponding source tree. BuildFlow contributes C++ scheduling and caching, humanize contributes Python formatting and localization, and Chi contributes Go routing and middleware. Chi is the larger repository in this sample. Public sources are pinned to the [humanize 4.12.3 release](https://github.com/python-humanize/humanize/releases/tag/4.12.3) and [Chi v5.2.1 release](https://github.com/go-chi/chi/releases/tag/v5.2.1).

Source evidence was identified by inspecting the pinned trees before running any evaluation retrieval. Each requirement names one or more acceptable alternatives. An alternative may need multiple spans, including spans in different files. All ranges are 1-based and inclusive in the dataset. The scorer converts them to character offsets, trims leading and trailing whitespace on each line, ignores blank lines, and unions overlapping retrieved or delivered ranges so duplicate text receives no extra credit.

- **Recall@5, Recall@10 and pool recall** are the fraction of fully covered requirements at each cutoff, averaged equally across positive queries. A requirement is full when the union of available source ranges covers one entire alternative. **All evidence** counts queries with every requirement full.
- **Partial coverage** is the covered fraction of annotated characters in the best alternative for each requirement, averaged across requirements and then across queries. Interior whitespace counts. This gives credit when a chunk boundary cuts a required span or a multi-span requirement is only partly covered.
- **MRR** averages the reciprocal rank of the first individual chunk that fully covers at least one annotated span. A positive query with no such chunk contributes zero. This measures the first relevant hit even when more spans are required to satisfy the query.
- **Coverage stages** compare the persisted index, the fused pool and the packed output. An index miss is unavailable to the ranker. Evidence in the index but absent from the pool is a retrieval miss. Evidence in the pool but missing from packed output is a packing miss. No-evidence queries are reported separately.
- **Assembly savings** compare separate-chunk and merged renderings of the identical accepted optimized selection. This includes reduced Markdown framing. Duplicate source is counted in characters. Fully contained chunks skipped before acceptance are reported separately. Both packed outputs are also compared at equal budgets and on the subset with equal judged coverage.

Each query uses the current 50-per-leg prefetch and up to 50 fused results. The first ranked pool is reused for both modes at both budgets. Two further searches measure warm latency and check order stability. Packing runs three times per mode and budget, alternating which mode runs first. It uses the exact rendered Markdown under `cl100k_base`; JSON framing is outside that budget. Reported p95 is the nearest-rank percentile. The single cold initialization of the cached model and the first CUDA forward pass are timed separately. Initial indexes are built sequentially from clean Git checkouts with one warm model instance, before performance and reliability checks on each repository.

The span-first method follows the general idea of judging retrieval directly from evidence, as in ContextBench and Agent Retrieval Bench. This evaluation uses its own requirements and covers the standalone engine. [ContextBench](https://arxiv.org/abs/2602.05892) · [Agent Retrieval Bench](https://arxiv.org/abs/2607.24882)

## Retrieval quality

| Repository | Positive queries | Recall@5 | Recall@10 | Pool recall | MRR | All evidence in pool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BuildFlow | 7 | 61.9% | 69.0% | 90.5% | 0.457 | 6/7 |
| humanize | 7 | 54.8% | 69.0% | 100.0% | 0.416 | 7/7 |
| Chi | 7 | 64.3% | 64.3% | 78.6% | 0.653 | 5/7 |
| **Overall** | **21** | **60.3%** | **67.5%** | **89.7%** | **0.509** | **18/21** |

Overall partial coverage was 60.7% at five, 67.8% at ten and 89.7% in the pool. By requirement count, the full index covered 34 of 35, the pool covered 31, and the top ten covered 23. The four pool misses consisted of one indexing exclusion and three requirements that were present in the index but absent from the pool.

| Query category | Positive queries | Recall@5 | Recall@10 | Pool recall | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact identifier | 3 | 100.0% | 100.0% | 100.0% | 0.778 |
| Functionality | 2 | 100.0% | 100.0% | 100.0% | 0.750 |
| Behavior | 2 | 25.0% | 50.0% | 100.0% | 0.153 |
| Cross-file | 3 | 38.9% | 38.9% | 61.1% | 0.467 |
| Code-to-test | 3 | 83.3% | 83.3% | 100.0% | 0.778 |
| Test-to-code | 3 | 66.7% | 66.7% | 100.0% | 0.424 |
| Configuration | 3 | 0.0% | 33.3% | 66.7% | 0.069 |
| Error handling | 2 | 75.0% | 75.0% | 100.0% | 0.667 |

- **Successful retrieval.** `bf04` found both required lost-worker reassignment and single-publication assertions in the top-ranked `tests/attempts_test.cpp` chunk. `chi01` found `URLParamFromCtx` in the top-ranked `context.go` chunk.
- **Cross-file retrieval misses.** `bf03` found depfile generation in the local executor but missed the readback into `TaskResult` and the parser's path handling. `chi03` ranked the GET fallback middleware first and missed the corresponding routing method and dispatch code in `mux.go`. The persisted index contained all of these spans.
- **Configuration ingestion miss.** `chi06` needed the root `go.mod` directive. The persisted index contained no chunk for that path. The current text allowlist does not include `.mod` or the exact name `go.mod`. The CI matrix ranked third and provides evidence about tested versions.
- **No-evidence probes.** All three returned 50 candidates. Their packed contexts ranged from 1,915 to 1,973 tokens at 2,000 and from 3,927 to 3,999 at 4,000. These probes establish that the current interface can fill a context for an unsupported premise. The small set and non-exhaustive positive judgments do not support a precision or calibrated abstention rate.

## Packing quality and token savings

Coverage and token totals below use the 21 positive queries. The three no-evidence queries also ran through both modes and budgets.

| Budget | Mode | Required evidence recall | Partial coverage | All evidence delivered | Mean rendered tokens | Mean budget used |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2,000 | Standard | 69.8% | 72.4% | 12/21 | 1,976.0 | 98.8% |
| 2,000 | Optimized | 67.5% | 67.8% | 12/21 | 1,971.7 | 98.6% |
| 4,000 | Standard | 72.2% | 76.8% | 13/21 | 3,943.2 | 98.6% |
| 4,000 | Optimized | 69.8% | 72.3% | 13/21 | 3,962.7 | 99.1% |

| Budget | Fully covered in pool | Pool requirements lost in packing, standard / optimized | Fully delivered, standard / optimized | Improved / preserved / reduced with optimization |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 31/35 | 7 / 8 | 24 / 23 | 0 / 20 / 1 |
| 4,000 | 31/35 | 6 / 7 | 25 / 24 | 0 / 20 / 1 |

| Budget | Same-selection assembly savings | Median per query | Duplicate source removed | Optimized output vs. standard |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 449 of 41,854 tokens (1.07%) | 18 | 1,028 characters | 91 fewer total (4.3 fewer/query) |
| 4,000 | 1,007 of 84,224 tokens (1.20%) | 33 | 2,243 characters | 409 more total (19.5 more/query) |

The optimized renderer saved tokens on 12 of 21 positive queries at 2,000 and 17 of 21 at 4,000 using its accepted selection in both renderings. The optimized packer skipped zero fully contained chunks in these positive runs. Across the 20 queries with equal judged coverage at each budget, optimized output used 92 fewer tokens in total at 2,000 and 362 more at 4,000. These figures measure Markdown delivered by ARI.

`hu03` illustrates why assembly savings and delivered evidence diverge. The chunk at rank 18 (`src/humanize/time.py:265–278`) supplied the complete phrase-selection requirement and 91.4% of the tense requirement in standard mode at both budgets. The optimized mode used space freed by merging to fit an earlier test chunk (rank 9 at 2,000 and rank 12 at 4,000), after which rank 18 did not fit. It delivered neither requirement despite saving 120 and 199 same-selection tokens at the two budgets. Separately, both packers missed the BuildFlow profiling-flag evidence in `bf06` and the Chi duplicate-mount guard in `chi05`, which first appeared at ranks 12 and 14 respectively.

## System performance

One Windows 11 machine ran Python 3.12.4, Git 2.51.0, CocoIndex 1.0.25, Qdrant Client 1.17.1 in persistent local mode, FastEmbed 0.7.4, Sentence Transformers 3.4.1, Transformers 4.49.0 and tiktoken 0.14.0. Hardware was a Core i5-12450H and a 4 GiB RTX 2050 with driver 610.91. PyTorch 2.7.1+cu126 used CUDA 12.6 for CodeRankEmbed. The batch stayed at 16. Cached dense initialization took 10.13 s, sparse initialization 0.15 s, and the first query-encoding warmup 0.30 s.

| Repository | Pinned commit | Tracked files / KiB | Indexed files / chunks | Initial index | Persistent state | Peak CUDA allocated / reserved | Warm search median / p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BuildFlow | `453dc1b` | 57 / 226 | 57 / 226 | 18.84 s | 2.31 MiB | 1,044 / 1,646 MiB | 89.74 / 199.34 ms |
| humanize | `2968d44` | 83 / 343 | 46 / 136 | 13.83 s | 1.39 MiB | 1,266 / 2,756 MiB | 120.48 / 208.29 ms |
| Chi | `71307f9` | 94 / 336 | 86 / 329 | 41.19 s | 3.28 MiB | 1,620 / 4,388 MiB | 161.49 / 256.37 ms |

humanize had 47 eligible files, one with no chunks. Storage is the logical file size of each Qdrant collection and CocoIndex state, excluding caches, source trees and shared metadata. The GPU readings are PyTorch allocator statistics. Chi's reserved reading exceeded dedicated VRAM under Windows WDDM. The run did not measure dedicated residency or establish whether allocations spilled to system memory.

| Warm operation | Samples | Median | p95 |
| --- | ---: | ---: | ---: |
| Raw search | 72 | 125.98 ms | 238.62 ms |
| Standard packing, 2,000 | 72 | 50.35 ms | 78.45 ms |
| Optimized packing, 2,000 | 72 | 50.87 ms | 81.34 ms |
| Standard packing, 4,000 | 72 | 90.15 ms | 129.42 ms |
| Optimized packing, 4,000 | 72 | 94.62 ms | 142.80 ms |

Each row pools all 24 queries. Raw search includes query encoding, opening the persistent local client, RRF and constructing results. Packing times use the loaded tokenizer and exclude retrieval. Setup and process startup are excluded from warm timings.

| Repository | Unchanged refresh | Edit + add + rename + delete | Restore original source |
| --- | ---: | ---: | ---: |
| BuildFlow | 0.63 s | 1.08 s | 1.95 s |
| humanize | 0.68 s | 0.93 s | 1.39 s |
| Chi | 0.94 s | 1.00 s | 0.89 s |

Unchanged refresh processed zero files each time. The changed refresh processed three file inputs per repository and removed the deleted and renamed-old points. The restored refresh reconciled the exact original point IDs and content hashes.

## Reliability

- The original Phase 1 and Phase 2 suites passed all **13 tests in 40.61 s**, including the real CUDA fixture. Compilation, the offline lock check and dependency compatibility passed.
- The runner verified all 691 persisted payloads against pinned files and checked source identity, SHA-256, offsets and line labels for all 1,200 returned pool candidates. All 96 paired outputs preserved exactly the selected source-range union and met their independently counted budgets.
- A separate replay read the accepted optimized point IDs from the results and rendered their persisted payloads in standard mode at a nonbinding budget. All 48 same-selection token counts and differences matched the recorded values.
- All 72 warm searches returned the same order as the corresponding first call within the same persisted index. Fresh CLI processes reopened all three collections and reproduced the raw candidate lists without a refresh. Every inspected payload matched its registered repository identity.
- One representative identifier query per repository matched between the CLI and Python API for index metadata, candidates, segments, decisions and non-timing statistics. The exported UTF-8 Markdown matched the JSON context byte for byte.
- Refresh checks validated stale-point removal and new content hashes against the scratch clones, then restored the original bytes and points. The input clones and original BuildFlow checkout were available as read-only sources for the evaluation.

## Findings and next decisions

The engine is a usable foundation for a separately approved Part 2 on modest local repositories. It delivers verifiable source within the budget, persists across restart and reconciles edits. Standard packing is the stronger evidence-coverage baseline on this sample. Cross-file completeness and behavior on unsupported premises deserve attention before treating the output as sufficient context for a consumer.

| Priority | Observed limitation | Smallest improvement to investigate | Expected benefit and effort |
| --- | --- | --- | --- |
| 1 | Three indexed requirements were missing from cross-file pools. Another eight requirements were complete in the pool and incomplete in the top ten. | Inspect dense and sparse ranks for the frozen failures. Evaluate a targeted symbol or path lookup for an explicit missing hop on fresh judged cases. | May recover specific dependencies and move relevant source earlier. Diagnosis is low effort and changing retrieval is medium effort. |
| 2 | One configuration requirement was excluded at ingestion because `go.mod` is unsupported. | Add exact-name support for `go.mod` with existing safety filters, then check manifest retrieval on other Go projects. | Restores eligibility for a demonstrably useful manifest. Low effort. Ranking benefit remains unmeasured. |
| 3 | Merging saved about 1% on a fixed selection, while greedy reselection made one query worse at both budgets. | Compare a variant that takes the standard selection and only merges it for output. Use the `naturaltime` case as a regression and judge the variant on fresh evidence before adoption. | Preserves the chosen source union and tests whether assembly alone yields enough savings. Low effort for comparison. Better selection remains an open question. |
| 4 | Three unsupported queries still received near-budget context. | Expand the negative set and evaluate an explicit evidence-sufficiency signal before exposing abstention. | May prevent a later consumer from taking full-looking contexts as sufficient. Medium effort for labeling and validation. |

The dataset is small, manually annotated and limited to one machine and three repositories. The largest indexed collection had 329 chunks. Chi's longer indexing and retrieval times establish performance at that size only. The results describe the combined hybrid pipeline. Individual retrieval-leg contributions, behavior on unseen repositories and downstream LLM outcomes remain unmeasured. Session-aware reuse remains Part 2 work subject to separate approval.

## Part 1 finalization

### Cross-file retrieval diagnosis

Two original queries accounted for all three indexed requirements missing from the baseline pool. The diagnostic used their original stored collections, the same query encodings and Qdrant's own dense, sparse and RRF queries. It reproduced the published 50-candidate order, then read the native per-leg ranks and the fused tail. The widened prefetch was diagnostic only.

| Missing requirement | Evidence chunk | Dense rank | BM25 rank | RRF rank with prefetch 50 | RRF rank with full prefetch |
| --- | --- | ---: | ---: | ---: | ---: |
| `bf03`, read depfile into `TaskResult` | `local.cpp:99–123` | 37 | 54 | 63 | 57 |
| `bf03`, resolve dependency paths | `depfile.cpp:35–58` | 34 | 126 | 61 | 65 |
| `bf03`, resolve dependency paths | `depfile.cpp:1–36` | 38 | 132 | 65 | 71 |
| `chi03`, apply the routing method and dispatch | `mux.go:446–499` | 102 | 165 | Outside both prefetches | 151 |

BuildFlow's parser requirement crossed two overlapping chunks. Their union contained the entire span, and both chunks entered the dense prefetch. Fusion ranked them and the executor readback below the 50-result cutoff. Chi's two spans were already together in one chunk. Its input specified `GetHead`, while the missing router chunk used `RouteMethod` and `FindRoute`. That vocabulary difference is a possible contributor. The observed failure was weak ranking in both legs, and the chunk remained outside the top 50 even with full prefetch. These two cases give no strong basis for a general ranking or chunking change. Production retrieval retained its 50-per-leg prefetch and 50-result cap.

### File discovery and compatibility

The file matcher uses exact basenames and a bounded text extension allowlist. Chi's manifest had neither an accepted exact basename nor an accepted extension. Part 1 adds exact-name support for `go.mod`, `go.work`, `meson.build`, `meson.options` and `requirements.in`, plus the conventional `.mk` extension. Git ignore rules, sensitive and generated paths, binary filtering and the 512 KiB limit still apply. [Go modules and workspaces](https://go.dev/ref/mod) · [Meson build options](https://mesonbuild.com/Build-options.html) · [pip-tools dependency inputs](https://pip-tools.pypa.io/en/stable/) · [GNU Make includes](https://www.gnu.org/software/make/manual/html_node/Include.html)

A refresh of a copy of the Phase 3 Chi index picked up three `go.mod` files, from 329 to 332 chunks. All existing point IDs and file hashes stayed the same, the root manifest was returned by hybrid search, and a second refresh processed zero files. This verifies the upgrade via normal refresh on a compatible index.

### Packing correction

Both modes now complete the same budget check against standard Markdown before assembly. Optimized mode merges only the frozen selection, including the provenance of fully covered chunks. Recovered room stays unused. The exact merged token count is checked and the already verified standard rendering is returned if the merged context exceeds the budget. The regression runner checks identical selected ranks and exact source-range unions in every pair.

To isolate packing from the expanded index, the revised optimizer also repacked all 24 saved Phase 3 candidate pools at both budgets using source slices from the pinned checkouts. All 48 outputs matched the original standard selection and judged coverage. The `naturaltime` query was the only coverage change relative to the original optimized output, and the evidence displaced in Phase 3 was restored at both budgets. Token savings on the frozen pools totaled 380 at 2,000 and 922 at 4,000 across the positive queries.

The post-correction test suite passed **16 tests in 67.02 s** with the pinned CUDA models. Focused cases cover budget refill prevention, an over-budget merged rendering, and discovery and filtering of new file types. Two initial fixture assertions assumed the previous containment count and a trailing newline outside the recorded source slice. They were corrected to check the new assembly statistics and exact indexed offsets.

### Post-correction retrieval results

The CUDA rerun uses the same 24 queries, annotated source spans, pinned repository commits, retrieval limits and token budgets as Phase 3. These are post-evaluation regression measurements on the cases that informed the changes. The original results and dataset are preserved.

| Retrieval measure | Original | Revised |
| --- | ---: | ---: |
| Recall@5 | 60.3% | 65.1% |
| Recall@10 | 67.5% | 72.2% |
| Pool recall | 89.7% | 94.4% |
| MRR | 0.509 | 0.525 |
| All evidence in pool | 18/21 | 19/21 |

All retrieval-quality changes come from the Chi manifest query. The newly indexed root `go.mod` ranked third and was delivered at both budgets. The three cross-file requirements still missed the pool. All three unsupported queries again returned 50 candidates.

### Delivered evidence and token cost

The table totals cover the 21 positive queries. Each evidence recall cell also gives the number of queries with all requirements delivered.

| Budget | Run | Standard recall / complete | Optimized recall / complete | Standard / optimized rendered tokens | Same-selection tokens saved |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,000 | Original | 69.8% / 12 | 67.5% / 12 | 41,496 / 41,405 | 449 |
| 2,000 | Revised | 74.6% / 13 | 74.6% / 13 | 41,497 / 41,117 | 380 |
| 4,000 | Original | 72.2% / 13 | 69.8% / 13 | 82,808 / 83,217 | 1,007 |
| 4,000 | Revised | 77.0% / 14 | 77.0% / 14 | 82,795 / 81,873 | 922 |

Revised partial coverage was 77.2% at 2,000 and 81.6% at 4,000 in both modes. The only coverage changes relative to the original optimized run were the restored `naturaltime` evidence and the new manifest evidence. On the revised selection, final token savings equal same-selection assembly savings, **0.92%** at 2,000 and **1.11%** at 4,000. Merging removed 868 and 2,066 repeated source characters, respectively. Comparing the original and revised optimized totals also captures a change in which chunks were chosen.

All 48 mode pairs kept the same selected ranks and exact source-range union. All 96 primary outputs met their budgets. The runner checked 694 stored payloads and 1,200 candidate records against the source. Fresh CLI processes reproduced raw rankings, JSON and Markdown matched the Python API, and all three collections reconciled an edit, addition, rename and deletion before restoring the original points. No merged rendering triggered fallback in the replay. The focused test covers that branch.

### Latency

| Warm operation | Original median / p95 | Revised median / p95 |
| --- | ---: | ---: |
| Raw search | 125.98 / 238.62 ms | 170.52 / 330.86 ms |
| Standard packing, 2,000 | 50.35 / 78.45 ms | 61.76 / 144.34 ms |
| Optimized packing, 2,000 | 50.87 / 81.34 ms | 61.83 / 151.41 ms |
| Standard packing, 4,000 | 90.15 / 129.42 ms | 121.25 / 247.03 ms |
| Optimized packing, 4,000 | 94.62 / 142.80 ms | 123.68 / 251.15 ms |

Each row has 72 warm samples per run. The final index took 18.71 s for BuildFlow, 13.46 s for humanize and 42.22 s for Chi, excluding initialization. The changed-worktree refreshes took 0.77–1.07 s. The separate revised run showed higher warm latency even in raw search on the unchanged BuildFlow corpus.

To check the optimizer's contribution, the two implementations were also alternated in one process on the same saved baseline pools and tokenizer. Each mode and budget used 72 samples per implementation. The original token counts reproduced exactly in this diagnostic.

| Interleaved packing | Original median / p95 | Revised median / p95 |
| --- | ---: | ---: |
| Standard, 2,000 | 106.35 / 160.21 ms | 106.19 / 152.52 ms |
| Optimized, 2,000 | 107.84 / 135.65 ms | 104.22 / 152.29 ms |
| Standard, 4,000 | 177.13 / 257.80 ms | 178.58 / 237.88 ms |
| Optimized, 4,000 | 185.63 / 242.89 ms | 183.80 / 256.28 ms |

The interleaved optimized medians stayed within 4 ms of the original medians. Revised optimized p95 was 17 ms higher at 2,000 and 13 ms higher at 4,000 in this diagnostic. These single-machine measurements warrant tracking tail latency, and the much larger slowdown from the separate runs did not reproduce at matched-pool medians.

The baseline and revised indexes were also queried in alternating order in one process with a shared warmed CUDA model, 72 searches per index set. Raw search was 288.15 / 380.24 ms median / p95 on the baseline collections and 288.64 / 375.15 ms on the revised collections. The median increase from the separate runs did not reproduce in this comparison.

### Part 1 conclusion

Part 1 adopts frozen-selection assembly because it removed the observed coverage regression and preserved source coverage on every pair. The filename additions fixed the manifest omission through normal refresh. Cross-file ranking and evidence sufficiency remain limitations of the retrieval stage. The CLI and Python API provide a validated local foundation for a separately approved Part 2 on modest repositories.

## Reproduce

From the ARI root in PowerShell, use the existing CUDA environment and the pinned model and tokenizer caches described in the [README](../README.md). Populate the inputs once, then choose a fresh run directory and output path to repeat the revised engine. The runner checks out the exact commits in scratch clones and performs refresh edits only in those clones.

```powershell
New-Item -ItemType Directory -Force data/eval-sources
git clone --no-hardlinks E:/buildFlow data/eval-sources/buildflow
git clone --depth 1 --branch 4.12.3 https://github.com/python-humanize/humanize.git data/eval-sources/humanize
git clone --depth 1 --branch v5.2.1 https://github.com/go-chi/chi.git data/eval-sources/chi
$env:TIKTOKEN_CACHE_DIR = (Resolve-Path data/tokenizers).Path
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -m evaluation.run --sources data/eval-sources --model-cache data/models --run data/phase4-replay --output data/phase4-replay.json
```

The [original baseline](../evaluation/results.json) and [post-correction results](../evaluation/results-final.json) record the dataset hash, per-query candidate provenance, evidence fractions in requirement order, exact token counts, selected ranks, timing samples and reliability outcomes. BuildFlow can come from any local clone that contains the pinned commit.
