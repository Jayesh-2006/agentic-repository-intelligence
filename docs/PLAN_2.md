# ARI 3.0 — Part 2 generation design

ARI answers repository questions against the finalized Part 1 index. The CLI entry point is `ari ask` and the Python entry point is `Ari.ask()`. The standard install includes Pydantic AI and its Gemini provider. [Part 1 design](PLAN.md)

## Request flow

1. Validate the question and run `Ari.retrieve` in optimized mode with the existing ranking and a 4,000-token default context budget.
2. Package the selected verbatim segments with run-local evidence IDs, repository-relative paths and inclusive line labels. If nothing fits, return `insufficient_evidence` locally.
3. Run one Pydantic AI agent. Gemini answers when the evidence is sufficient, reads missing lines of truncated functions, and searches for missing definitions or references. It attempts to resolve identifiable gaps before returning a partial answer and avoids searches and reads that repeat evidence it already has.
4. Validate citations and render the answer with sources. Keep file hashes, character offsets, retrieval provenance and timing locally.

## Repository tools

| Tool | Behavior | Response budget |
| --- | --- | ---: |
| `search_repository(query)` | Run Part 1 hybrid search with optimized packing. | 1,000 tokens |
| `exact_search(identifier)` | Find case-sensitive literal matches with ripgrep over verified indexed files. | 2,000 tokens |
| `read_source(path, start_line, end_line)` | Read an inclusive line range from an indexed file. | 2,000 tokens |

The caps count the full compact JSON tool response with `cl100k_base`. Follow-ups stay within the selected repository and check source against indexed file hashes and path filters. The initial retrieval uses the indexed snapshot. Index changes detected by follow-up access require a new question against the updated index.

## Execution and answers

Pydantic AI manages the tool loop. Each answer permits up to eight follow-up repository calls and ten model requests. The last request is reserved for synthesis if investigation stops before a valid answer. The same agent receives collected evidence in a fresh prompt with repository tools disabled and uses the same citation validator. The synthesis request has no output retry. A recoverable provider failure after a follow-up can also trigger this request.

Each request has a 30-second timeout. The 90-second generation deadline sets aside up to 30 seconds for synthesis, and the cumulative 4,096-output-token limit reserves at least 1,024 before another investigation request. `ARI_INPUT_TOKEN_LIMIT` optionally sets a positive cumulative input-token limit. The default has no cumulative input cap. With a configured cap, ARI estimates input headroom before sending another investigation request and fits whole evidence entries into the remaining synthesis budget. Provider counts are checked after responses, so the estimates can differ from billed use. Gemini SDK retries are disabled.

The answer schema uses `answered` for fully supported answers, `partial` for supported claims with specific evidence gaps and `insufficient_evidence` when no claim is supported. The application checks that cited IDs reached the model and that claims and limitations match the answer status. Partially supported answers can carry a `tool_limit`, `token_limit`, `timeout`, or `provider_error` stop reason. JSON reports the run's evidence, tool calls, provider usage and generation time.

The default model is `gemini-3.1-flash-lite`. Set `ARI_GEMINI_MODEL` or pass an explicit override. Gemini receives the question and evidence needed to answer it. Use public source or source authorized for that provider.

## Validation record

The prior one-shot, Serena and simplified investigation results remain in the implementation status. The cross-call feasibility replay found 260 local tokens of savings across successful requests in the two complete simplified traces, after reference overhead. Cross-call suppression was dropped. The existing Part 1 context assembly stays in use. [Implementation status and experiment results](STATUS.md#part-2)
