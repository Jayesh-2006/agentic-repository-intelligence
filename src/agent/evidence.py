"""Record captured source and resolve its citation."""

from dataclasses import dataclass

from ..retrieval.tools import SourceExcerpt


@dataclass(frozen=True)
class Evidence:
    id: str
    repository: str
    excerpt: SourceExcerpt


def citation(evidence: Evidence, *, local_href: str | None = None, label: str | None = None) -> str:
    excerpt = evidence.excerpt
    lines = str(excerpt.start_line)
    if excerpt.start_line != excerpt.end_line:
        lines += f"-{excerpt.end_line}"
    location = f"{excerpt.path}:{lines}"
    href = excerpt.url or local_href
    if href:
        display = (label or location).replace("[", r"\[").replace("]", r"\]")
        return f"[{display}]({href})"
    return f"`{location}`"
