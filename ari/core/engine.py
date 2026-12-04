"""Public Python API for repository management and hybrid retrieval."""

from __future__ import annotations

import asyncio
import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import portalocker
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from ..context.optimizer import (
    DEFAULT_BUDGET, DEFAULT_TOKENIZER, ContextIndex, ContextResult, Mode, pack_context, validate_packing_options,
)
from ..indexing import INDEX_KEY, update_index
from ..indexing.repository import (
    Repository, clean_directory, find_repository, managed_path, read_registry,
    register_repository, write_registry,
)
from ..indexing.source import source_commit
from ..retrieval.embeddings import DENSE_SIZE, Embeddings
from .errors import AriError

if TYPE_CHECKING:
    from ..investigation import AskResult


@dataclass(frozen=True)
class IndexReport:
    repository: Repository
    files: int
    processed_files: int
    skipped: dict[str, int]
    elapsed_seconds: float


@dataclass(frozen=True)
class Candidate:
    point_id: str
    score: float
    repository_id: str
    file_hash: str
    relative_path: str
    language: str
    start_offset: int
    end_offset: int
    start_line: int
    end_line: int
    text: str


class Ari:
    def __init__(self, data_dir: str | Path | None = None) -> None:
        project_root = Path(__file__).resolve().parents[2]
        load_dotenv(project_root / ".env", override=False)
        default_data_dir = project_root / "data"
        self.data_dir = Path(data_dir or os.environ.get("ARI_DATA_DIR") or default_data_dir).expanduser().resolve()
        self._embeddings = Embeddings(self.data_dir / "models")

    @contextmanager
    def _locked(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        lock = portalocker.Lock(self.data_dir / "registry.lock", timeout=1)
        try:
            lock.acquire()
        except portalocker.exceptions.LockException as exc:
            raise AriError("Another ARI operation is using this data directory. Retry when it finishes.") from exc
        try:
            yield read_registry(self.data_dir)
        finally:
            lock.release()

    @contextmanager
    def _client(self):
        client = QdrantClient(path=str(self.data_dir / "qdrant"), force_disable_check_same_thread=True)
        try:
            yield client
        finally:
            client.close()

    def add(self, source: str | Path, *, ref: str | None = None) -> Repository:
        """Register a local directory or clone and register a public GitHub repository."""
        with self._locked() as records:
            repo = register_repository(self.data_dir, records, source, ref)
            records[repo.id] = repo
            try:
                write_registry(self.data_dir, records)
            except BaseException:
                if repo.url:
                    clean_directory(self.data_dir, "clones", repo.id)
                raise
            return repo

    def list(self) -> list[Repository]:
        with self._locked() as records:
            return sorted(records.values(), key=lambda repo: (repo.name.casefold(), repo.id))

    def index(self, repository: str, *, rebuild: bool = False) -> IndexReport:
        """Index the current worktree. Use rebuild to replace an incompatible index."""
        started = perf_counter()
        with self._locked() as records:
            repo = find_repository(records, repository)
            if repo.index_key not in {None, INDEX_KEY} and not rebuild:
                raise AriError("This index uses an incompatible configuration. Run `ari index REPOSITORY --rebuild`.")
            path = Path(repo.path)
            if not path.is_dir() or path.resolve() != path:
                raise AriError("The registered source directory is missing or now resolves to a different path.")
            if repo.url and path != managed_path(self.data_dir, "clones", repo.id):
                raise AriError("The managed clone path does not match the repository registry.")
            if not repo.url and path.is_relative_to(self.data_dir):
                raise AriError("Index source outside the ARI data directory.")
            state_path = managed_path(self.data_dir, "index-state", repo.id)
            records[repo.id] = replace(repo, status="indexing")
            write_registry(self.data_dir, records)
            try:
                git_worktree, commit = source_commit(path)
                with self._client() as client:
                    has_collection = client.collection_exists(repo.collection)
                    has_state = (state_path / "mdb" / "data.mdb").is_file()
                    if rebuild or has_collection != has_state:
                        if has_collection:
                            client.delete_collection(repo.collection)
                        clean_directory(self.data_dir, "index-state", repo.id)
                    elif has_collection:
                        _check_schema(client, repo)
                    records[repo.id] = replace(records[repo.id], index_key=INDEX_KEY)
                    write_registry(self.data_dir, records)
                    files, processed, skipped = asyncio.run(update_index(
                        repo, self.data_dir, state_path, client, self._embeddings, git_worktree,
                    ))
                    count = client.count(repo.collection, exact=True).count
                indexed = replace(
                    records[repo.id], commit=commit, chunks=count, status="ready",
                    indexed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
                records[repo.id] = indexed
                write_registry(self.data_dir, records)
                return IndexReport(indexed, files, processed, skipped, perf_counter() - started)
            except BaseException:
                records[repo.id] = replace(records[repo.id], status="failed")
                write_registry(self.data_dir, records)
                raise

    def refresh(self, repository: str) -> IndexReport:
        """Incrementally reconcile the registered working directory as it exists now."""
        return self.index(repository)

    def search(self, repository: str, query: str, *, limit: int = 50, prefetch: int = 50) -> list[Candidate]:
        """Return raw candidates from Qdrant dense and BM25 reciprocal rank fusion."""
        return self._search(repository, query, limit, prefetch)[1]

    def retrieve(
        self, repository: str, query: str, *, mode: Mode = "optimized",
        token_budget: int = DEFAULT_BUDGET, tokenizer: str = DEFAULT_TOKENIZER, limit: int = 50, prefetch: int = 50,
    ) -> ContextResult:
        """Retrieve one ranked pool and pack it into budgeted Markdown context."""
        validate_packing_options(mode, token_budget, tokenizer)
        started = perf_counter()
        repo, candidates = self._search(repository, query, limit, prefetch)
        retrieval_seconds = perf_counter() - started
        result = pack_context(candidates, mode=mode, token_budget=token_budget, tokenizer=tokenizer)
        return replace(
            result, index=ContextIndex(repo.id, INDEX_KEY, repo.indexed_at, repo.commit),
            stats=replace(result.stats, retrieval_seconds=retrieval_seconds),
        )

    def ask(
        self, repository: str, question: str, *, token_budget: int = DEFAULT_BUDGET, model: str | None = None,
    ) -> AskResult:
        """Answer from indexed source with optional read-only Gemini follow-ups."""
        try:
            from ..investigation.generation import generate_answer
        except ModuleNotFoundError as exc:
            if exc.name != "pydantic_ai":
                raise
            raise AriError("Install the project dependencies with `uv sync --locked`.") from None

        question = question.strip()
        if not question:
            raise AriError("Enter a nonempty question.")
        context = self.retrieve(repository, question, mode="optimized", token_budget=token_budget)
        return generate_answer(self, question, context, model=model)

    def _search(self, repository: str, query: str, limit: int, prefetch: int) -> tuple[Repository, list[Candidate]]:
        query = query.strip()
        if not query:
            raise AriError("Enter a nonempty search query.")
        if limit < 1 or prefetch < 1:
            raise AriError("Search limit and prefetch must be positive integers.")
        with self._locked() as records, self._client() as client:
            repo = find_repository(records, repository)
            if repo.status != "ready" or not client.collection_exists(repo.collection):
                raise AriError("This repository has no ready index. Run `ari index` or `ari refresh`.")
            if repo.index_key != INDEX_KEY:
                raise AriError("This index uses an incompatible configuration. Run `ari index REPOSITORY --rebuild`.")
            _check_schema(client, repo)
            if not repo.chunks:
                return repo, []
            dense, sparse = self._embeddings.query(query)
            legs = [models.Prefetch(query=dense, using="dense", limit=prefetch)]
            if sparse.indices:
                legs.append(models.Prefetch(query=sparse, using="sparse", limit=prefetch))
            points = client.query_points(
                repo.collection, prefetch=legs, query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit, with_payload=True,
            ).points
            return repo, [Candidate(point_id=str(point.id), score=point.score, **point.payload) for point in points]

    def remove(self, repository: str) -> Repository:
        """Remove ARI state and, for a GitHub registration, its managed clone."""
        with self._locked() as records:
            repo = find_repository(records, repository)
            managed_path(self.data_dir, "index-state", repo.id)
            if repo.url and Path(repo.path) != managed_path(self.data_dir, "clones", repo.id):
                raise AriError("The managed clone path does not match the repository registry.")
            records[repo.id] = replace(repo, status="removing")
            write_registry(self.data_dir, records)
            with self._client() as client:
                if client.collection_exists(repo.collection):
                    client.delete_collection(repo.collection)
            clean_directory(self.data_dir, "index-state", repo.id)
            if repo.url:
                clean_directory(self.data_dir, "clones", repo.id)
            del records[repo.id]
            write_registry(self.data_dir, records)
            return repo


def _check_schema(client: QdrantClient, repo: Repository) -> None:
    params = client.get_collection(repo.collection).config.params
    dense = params.vectors.get("dense") if isinstance(params.vectors, dict) else None
    sparse = (params.sparse_vectors or {}).get("sparse")
    if not dense or dense.size != DENSE_SIZE or dense.distance != models.Distance.COSINE or not sparse or (
        sparse.modifier != models.Modifier.IDF
    ):
        raise AriError("The Qdrant collection is incompatible. Run `ari index REPOSITORY --rebuild`.")
