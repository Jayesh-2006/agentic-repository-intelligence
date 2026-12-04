"""Inspect UTF-8 repository text from the terminal."""

import argparse
import io
import sys
from pathlib import Path

from ..indexing.core.github_importer import import_github_repo
from ..indexing.core.index import RepositoryIndex
from ..indexing.core.persistence import active_index_path, save_active_index
from ..indexing.core.workspace import IMPORTED_REPOS_DIR, INDEX_DIR, LocalRepository
from ..retrieval.search import search
from ..retrieval.tools import SourceExcerpt, find_files, find_references, read_excerpt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.interfaces.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index", help="Capture a local repository's UTF-8 text")
    build.add_argument("repository", type=Path)
    github = commands.add_parser("import-github", help="Import a public GitHub repository at a pinned commit")
    github.add_argument("repository", help="GitHub URL or owner/repo")
    github.add_argument("--ref", "--branch", help="Branch, tag, or commit SHA")
    commands.add_parser("status", help="Compare captured files with the local source")
    files = commands.add_parser("files", help="List captured paths matching a glob")
    files.add_argument("pattern", nargs="?", default="*")
    lookup = commands.add_parser("search", help="Rank repository text with BM25")
    lookup.add_argument("query")
    lookup.add_argument("--limit", type=int, default=10)
    references = commands.add_parser("references", help="Find candidate literal text references")
    references.add_argument("text")
    references.add_argument("--pattern", default="*")
    references.add_argument("--limit", type=int, default=100)
    read = commands.add_parser("read", help="Read inclusive lines, or zero-based character offsets (end exclusive)")
    read.add_argument("path")
    read.add_argument("start", type=int, nargs="?")
    read.add_argument("end", type=int, nargs="?")
    read.add_argument("--start-offset", type=int)
    read.add_argument("--end-offset", type=int)
    ask = commands.add_parser("ask", help="Investigate a question using Gemini and the active snapshot")
    ask.add_argument("question")
    ask.add_argument("--model", help="Override the Gemini model")
    args = parser.parse_args(argv)
    try:
        if args.command in {"index", "import-github"}:
            if args.command == "import-github":
                imported = import_github_repo(args.repository, repos_dir=IMPORTED_REPOS_DIR, ref=args.ref)
                index = RepositoryIndex.build(LocalRepository.open(imported.root), github=imported.revision)
                print(f"Imported {imported.revision.slug} at {imported.revision.commit}.")
            else:
                index = RepositoryIndex.build(LocalRepository.open(args.repository))
            snapshot = save_active_index(index, INDEX_DIR)
            print(f"Captured {len(index.files)} text files and {len(index.chunks)} chunks from {index.root}.")
            print(f"Saved format 5 snapshot to {snapshot}.")
            for path, reason in index.skipped.items():
                print(f"Skipped {path}: {reason}", file=sys.stderr)
            return 0
        snapshot = active_index_path(INDEX_DIR)
        if snapshot is None:
            raise ValueError("Build a snapshot first with index or import-github.")
        _show_result(RepositoryIndex.load(snapshot), args)
    except (OSError, ValueError) as exc:
        print(f"Ari: {exc}", file=sys.stderr)
        return 1
    return 0


def _show_result(index: RepositoryIndex, args: argparse.Namespace) -> None:
    if args.command == "ask":
        _show_investigation(index, args.question, args.model)
    elif args.command == "status":
        status = index.status()
        if index.github:
            print(f"GitHub {index.github.slug} at {index.github.commit}")
        print(f"Repository {index.root}")
        changes = (("Added", status.added), ("Modified", status.modified),
                   ("Removed", status.removed), ("Unreadable", status.unreadable))
        if not any(paths for _, paths in changes):
            print("Snapshot matches the current files.")
        for label, paths in changes:
            for path in paths:
                print(f"{label}: {path}")
    elif args.command == "files":
        _print_matches(find_files(index, args.pattern))
    elif args.command == "search":
        _print_matches([f"{hit.path}:{hit.line or 1} [characters {hit.start_offset}:{hit.end_offset}] {hit.text}"
                        for hit in search(index, args.query, limit=args.limit)])
    elif args.command == "references":
        print("Candidate literal text references; these are not resolved call relationships or definitions.")
        _print_matches([f"{hit.path}:{hit.line}:{hit.column} [characters {hit.start_offset}:{hit.end_offset}] {hit.text}"
                        for hit in find_references(index, args.text, pattern=args.pattern, limit=args.limit)])
    elif args.command == "read":
        end = args.start if args.end is None else args.end
        _print_excerpt(read_excerpt(index, args.path.replace("\\", "/"), args.start, end,
                                    start_offset=args.start_offset, end_offset=args.end_offset))


def _show_investigation(index: RepositoryIndex, question: str, model_name: str | None) -> None:
    from ..agent.workflow import investigate
    from ..llm.client import GeminiClient
    if not question.strip():
        raise ValueError("Enter a repository question.")
    model = GeminiClient(model_name)
    try:
        for event in investigate(index, model, question):
            if event.node == "plan":
                for step in event.update["plan"]:
                    print(f"{step.id}. {step.title} — {step.description}", flush=True)
            elif event.node == "inspect":
                item = event.update["observations"][-1]
                print(f"Step {item.decision.step_id or '?'}: {item.decision.description or item.decision.tool}", flush=True)
                print(item.finding or "Lookup complete.", flush=True)
            elif event.node == "finalize":
                print(f"\n{event.update['answer']}", flush=True)
    finally:
        model.close()


def _print_excerpt(excerpt: SourceExcerpt) -> None:
    print(f"Captured {excerpt.path}:{excerpt.start_line}:{excerpt.start_column}-"
          f"{excerpt.end_line}:{excerpt.end_column} [characters {excerpt.start_offset}:{excerpt.end_offset}]")
    if excerpt.url:
        print(excerpt.url)
    for number, line in enumerate(io.StringIO(excerpt.text, newline=""), excerpt.start_line):
        print(f"{number:>4} | {line.rstrip(chr(13) + chr(10))}")


def _print_matches(rows: list[str]) -> None:
    print("\n".join(rows) if rows else "No matches in the index.")


if __name__ == "__main__":
    raise SystemExit(main())
