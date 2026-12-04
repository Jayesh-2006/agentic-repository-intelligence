"""Command-line interface for repository indexing and retrieval."""

import json
from dataclasses import asdict
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console
from rich.table import Column, Table
from rich.text import Text

from ..context.optimizer import DEFAULT_BUDGET, DEFAULT_TOKENIZER, Mode
from .engine import Ari, IndexReport
from .errors import AriError

app = typer.Typer(no_args_is_help=True, help="Index and search local repository source.")
out = Console()
err = Console(stderr=True)


class Output(str, Enum):
    text = "text"
    json = "json"
    markdown = "markdown"


class SearchMode(str, Enum):
    raw = "raw"
    standard = "standard"
    optimized = "optimized"


class AnswerFormat(str, Enum):
    markdown = "markdown"
    json = "json"


def _handle_errors(function):
    @wraps(function)
    def run(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except AriError as exc:
            err.print(Text(str(exc), style="red"))
            raise typer.Exit(1) from exc
        except (OSError, RuntimeError) as exc:
            err.print(Text(f"ARI operation failed ({type(exc).__name__}). {exc}", style="red"))
            raise typer.Exit(1) from exc

    return run


@app.callback()
def main(ctx: typer.Context, data_dir: Annotated[Path | None, typer.Option(help="ARI data directory.")] = None):
    ctx.obj = Ari(data_dir)


@app.command()
@_handle_errors
def add(ctx: typer.Context, source: str, ref: Annotated[str | None, typer.Option(help="GitHub branch or tag.")] = None):
    """Register a local directory or clone a public GitHub repository."""
    repo = ctx.obj.add(source, ref=ref)
    out.print(Text(f"Added {repo.name} ({repo.id}). Run `ari index {repo.id}` to index it."))


@app.command("list")
@_handle_errors
def list_repositories(ctx: typer.Context):
    """List registered repositories and their index states."""
    table = Table(
        "Name", Column("ID", no_wrap=True, min_width=32), "Status", "Chunks", Column("Source", overflow="fold")
    )
    for repo in ctx.obj.list():
        table.add_row(Text(repo.name), repo.id, repo.status, str(repo.chunks), Text(repo.url or repo.path))
    out.print(table)


def _show_index(report: IndexReport) -> None:
    repo = report.repository
    out.print(Text(
        f"{repo.name}: {repo.chunks} chunks from {report.files} eligible files. "
        f"Processed {report.processed_files} files in {report.elapsed_seconds:.2f}s."
    ))
    if report.skipped:
        skipped = ", ".join(f"{reason.replace('_', ' ')}: {count}" for reason, count in report.skipped.items())
        out.print(Text(f"Skipped files ({skipped})."))


@app.command()
@_handle_errors
def index(ctx: typer.Context, repository: str, rebuild: Annotated[bool, typer.Option(help="Replace the index.")] = False):
    """Index the repository's current working directory."""
    _show_index(ctx.obj.index(repository, rebuild=rebuild))


@app.command()
@_handle_errors
def refresh(ctx: typer.Context, repository: str):
    """Incrementally index added, edited and deleted files."""
    _show_index(ctx.obj.refresh(repository))


@app.command()
@_handle_errors
def search(
    ctx: typer.Context, repository: str, query: str,
    limit: Annotated[int, typer.Option(min=1, help="Maximum number of fused candidates.")] = 50,
    prefetch: Annotated[int, typer.Option(min=1, help="Candidate limit for each retrieval leg.")] = 50,
    mode: Annotated[SearchMode, typer.Option(help="Raw chunks or a context packing mode.")] = SearchMode.raw,
    budget: Annotated[int | None, typer.Option(min=0, help=f"Context token budget (default {DEFAULT_BUDGET}).")] = None,
    tokenizer: Annotated[str | None, typer.Option(help=f"Context tokenizer (default {DEFAULT_TOKENIZER}).")] = None,
    output: Annotated[Output | None, typer.Option("--format", help="Output format.")] = None,
    output_path: Annotated[Path | None, typer.Option("--output", help="Write context to a new UTF-8 file.")] = None,
):
    """Search for raw ranked chunks or assemble budgeted context."""
    if mode != SearchMode.raw:
        if output == Output.text:
            raise AriError("Choose --format markdown or --format json for packed context.")
        result = ctx.obj.retrieve(
            repository, query, mode=cast(Mode, mode.value), token_budget=DEFAULT_BUDGET if budget is None else budget,
            tokenizer=DEFAULT_TOKENIZER if tokenizer is None else tokenizer, limit=limit, prefetch=prefetch,
        )
        content = json.dumps(asdict(result), ensure_ascii=False, indent=2) + "\n" if output == Output.json else result.context
        if output_path is None:
            typer.get_binary_stream("stdout").write(content.encode("utf-8"))
        else:
            with output_path.open("xb") as stream:
                stream.write(content.encode("utf-8"))
        return
    if budget is not None or tokenizer is not None or output == Output.markdown or output_path is not None:
        raise AriError("Use --mode standard or --mode optimized for context options.")
    candidates = ctx.obj.search(repository, query, limit=limit, prefetch=prefetch)
    if output == Output.json:
        typer.echo(json.dumps([asdict(candidate) for candidate in candidates], indent=2))
        return
    if not candidates:
        out.print("No indexed chunks found.")
    for row in candidates:
        out.print(Text(f"{row.relative_path}:{row.start_line}-{row.end_line}  RRF {row.score:.4f}", style="bold"))
        out.print(Text(row.text), soft_wrap=True, end="\n\n")


@app.command()
@_handle_errors
def ask(
    ctx: typer.Context, repository: str, question: str,
    budget: Annotated[int, typer.Option(min=0, help="Initial evidence budget in Part 1 tokenizer tokens.")] = DEFAULT_BUDGET,
    model: Annotated[str | None, typer.Option(help="Gemini model ID. Overrides ARI_GEMINI_MODEL.")] = None,
    output: Annotated[AnswerFormat, typer.Option("--format", help="Answer output format.")] = AnswerFormat.markdown,
):
    """Answer with Gemini from indexed source and read-only follow-ups."""
    result = ctx.obj.ask(repository, question, token_budget=budget, model=model)
    content = result.model_dump_json(indent=2) + "\n" if output == AnswerFormat.json else result.to_markdown()
    typer.get_binary_stream("stdout").write(content.encode("utf-8"))


@app.command()
@_handle_errors
def remove(ctx: typer.Context, repository: str):
    """Remove the registry entry, index and any ARI-managed clone."""
    repo = ctx.obj.remove(repository)
    out.print(Text(f"Removed {repo.name} ({repo.id})."))
