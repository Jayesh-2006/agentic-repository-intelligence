"""CocoIndex splitting, memoization and Qdrant target reconciliation.

Keep the memoized operation at ``ari.indexing._index_file``. CocoIndex includes
its qualified name in the fingerprint stored in existing indexes.
"""

import asyncio
import hashlib
import os
import re
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid5

os.environ.setdefault("COCOINDEX_DISABLE_USAGE_TRACKING", "1")

import cocoindex as coco
import numpy as np
from cocoindex.connectors import qdrant
from cocoindex.ops.text import RecursiveSplitter, detect_code_language
from cocoindex.resources.schema import VectorSchema
from qdrant_client import QdrantClient

from ..core import AriError
from ..retrieval.embeddings import DENSE_MODEL, DENSE_REVISION, DENSE_SIZE, SPARSE_MODEL, SPARSE_REVISION, Embeddings
from .repository import Repository
from .source import SourceMatcher, captured_files

# Bump the schema version when source selection, splitting or encoding changes incompatibly.
INDEX_KEY = f"1:{DENSE_MODEL}@{DENSE_REVISION}/{DENSE_SIZE}:{SPARSE_MODEL}@{SPARSE_REVISION}"
_CHUNK_BYTES, _MIN_CHUNK_BYTES, _OVERLAP_BYTES = 1500, 350, 100
_SPLITTER = RecursiveSplitter()
_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_DB = coco.ContextKey[QdrantClient]("ari-qdrant")


@dataclass
class _IndexRun:
    repository: Repository
    matcher: SourceMatcher
    embeddings: Embeddings
    files: int = 0
    processed: int = 0


_RUN = coco.ContextKey[_IndexRun]("ari-index-run")


def source_chunks(source: str, path: str):
    language = detect_code_language(filename=path)
    line_starts = [match.end() for match in _LINE_BREAK.finditer(source)]
    for chunk in _SPLITTER.split(
        source, chunk_size=_CHUNK_BYTES, min_chunk_size=_MIN_CHUNK_BYTES,
        chunk_overlap=_OVERLAP_BYTES, language=language,
    ):
        start, end = chunk.start.char_offset, chunk.end.char_offset
        if not 0 <= start < end <= len(source) or source[start:end] != chunk.text:
            raise AriError("CocoIndex returned a chunk with invalid source offsets.")
        yield {
            "text": chunk.text,
            "language": language or "text",
            "start_offset": start,
            "end_offset": end,
            "start_line": bisect_right(line_starts, start) + 1,
            "end_line": bisect_right(line_starts, end - 1) + 1,
        }


@coco.fn(memo=True)
async def _index_file(item: tuple[str, str, bytes], target):
    path, source, raw = item
    run = coco.use_context(_RUN)
    run.processed += 1
    if not source.strip():
        return
    chunks = list(source_chunks(source, path))
    if not chunks:
        return
    # The private event loop uses a single executor because persistent local Qdrant
    # and the shared CPU model must not receive concurrent calls.
    dense, sparse = await asyncio.to_thread(run.embeddings.documents, [chunk["text"] for chunk in chunks])
    digest = hashlib.sha256(raw).hexdigest()
    namespace = UUID(run.repository.id)
    for chunk, dense_vec, sparse_vec in zip(chunks, dense, sparse, strict=True):
        point_id = uuid5(namespace, f"{path}\0{digest}\0{chunk['start_offset']}:{chunk['end_offset']}")
        target.declare_point(qdrant.PointStruct(
            id=str(point_id),
            vector={"dense": dense_vec, "sparse": sparse_vec},
            payload={**chunk, "repository_id": run.repository.id, "relative_path": path, "file_hash": digest},
        ))


async def _index_repository():
    run = coco.use_context(_RUN)
    schema = await qdrant.CollectionSchema.create(vectors={
        "dense": qdrant.QdrantVectorDef(VectorSchema(dtype=np.dtype(np.float32), size=DENSE_SIZE), distance="cosine"),
        "sparse": qdrant.QdrantSparseVectorDef(modifier="idf"),
    })
    target = await qdrant.mount_collection_target(_DB, run.repository.collection, schema)

    async def rows():
        async for row in captured_files(run.matcher):
            run.files += 1
            yield row

    await (await coco.mount_each(_index_file, rows(), target)).ready()


async def update_index(
    repo: Repository, data_root: Path, state_path: Path, client: QdrantClient, embeddings: Embeddings,
    git_worktree: bool,
) -> tuple[int, int, dict[str, int]]:
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    skipped: Counter[str] = Counter()
    run = _IndexRun(repo, SourceMatcher(Path(repo.path), data_root, git_worktree, skipped), embeddings)
    context = coco.ContextProvider()
    context.provide(_DB, client)
    context.provide(_RUN, run)
    errors: list[BaseException] = []

    def record_error(exc: BaseException, _context: coco.ExceptionContext) -> None:
        errors.append(exc)

    state_path.mkdir(parents=True, exist_ok=True)
    env = coco.Environment(
        coco.Settings(db_path=state_path, lmdb_map_size=64 * 1024**2),
        context_provider=context, exception_handler=record_error,
    )
    try:
        app = coco.App(coco.AppConfig(name="ari", environment=env), _index_repository)
        handle = app.update()
        await handle
        stats = handle.stats()
        if errors or (stats and stats.total.num_errors):
            cause = errors[0] if errors else None
            if isinstance(cause, AriError):
                raise cause
            detail = f" ({type(cause).__name__})" if cause else ""
            raise AriError(f"CocoIndex could not finish the update{detail}. Run `ari refresh` to retry.") from cause
        return run.files, run.processed, dict(sorted(skipped.items()))
    finally:
        env.close()
