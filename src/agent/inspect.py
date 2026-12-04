"""Run a text lookup against the captured repository snapshot."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from ..indexing.core.index import RepositoryIndex
from ..retrieval.search import search
from ..retrieval.tools import SourceExcerpt, find_files, find_references, read_excerpt
from .decision import Decision

_MAX_ROWS = 6
_MAX_ROW_CHARS = 300


@dataclass(frozen=True)
class ToolResult:
    summary: str
    excerpt: SourceExcerpt | None = None
    finding: str = ""
    success: bool = True
    excerpts: tuple[SourceExcerpt, ...] = ()


def inspect(index: RepositoryIndex, decision: Decision) -> ToolResult:
    args = decision.arguments.model_dump(exclude_none=True)
    try:
        match decision.tool:
            case "search":
                return _rows(f"{hit.path}:{hit.line or '?'} [characters {hit.start_offset}:{hit.end_offset}] {hit.text}"
                             for hit in search(index,**args,limit=_MAX_ROWS+1))
            case "files":
                return _rows(f"{path} ({len(index.files[path].source)} characters, "
                             f"{sum(1 for _ in index.files[path].lines())} lines)"
                             for path in find_files(index,**args))
            case "references":
                result = _rows(f"{ref.path}:{ref.line}:{ref.column} [characters {ref.start_offset}:{ref.end_offset}] {ref.text}"
                               for ref in find_references(index,**args,limit=_MAX_ROWS+1))
                return ToolResult("Candidate literal text references (not resolved relationships).\n"+result.summary,
                                  finding=result.finding,success=result.success)
            case "read":
                excerpt = read_excerpt(index,**args)
                location = f"{excerpt.path}:{excerpt.start_line}-{excerpt.end_line} [characters {excerpt.start_offset}:{excerpt.end_offset}]"
                return ToolResult(location,excerpt,finding=f"Read {location}.")
            case _:
                raise ValueError(f"Expected a repository lookup, received {decision.tool}.")
    except ValueError as exc:
        return ToolResult(f"Lookup failed: {str(exc)[:600]}",finding=str(exc)[:250],success=False)


def _rows(rows: Iterable[str]) -> ToolResult:
    results = list(islice(rows,_MAX_ROWS+1))
    if not results:
        return ToolResult("No matching results in the captured index.",finding="No matching locations were found.",success=False)
    summary = [row.replace("\r","\\r").replace("\n","\\n")[:_MAX_ROW_CHARS] for row in results[:_MAX_ROWS]]
    if len(results)>_MAX_ROWS:
        summary.append("More matches are available. Narrow the text or path pattern.")
    return ToolResult("\n".join(summary),finding=f"Found {len(results)}{' or more' if len(results)>_MAX_ROWS else ''} matching locations.")
