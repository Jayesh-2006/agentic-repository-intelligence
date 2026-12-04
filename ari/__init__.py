"""ARI repository indexing and hybrid retrieval."""

import sys

from .context import ContextResult, optimizer, pack_context
from .core import AriError, cli, engine, errors
from .core.engine import Ari, Candidate, IndexReport
from .indexing import repository, source
from .indexing.repository import Repository
from .retrieval import embeddings

# Keep the legacy module paths importable. Both paths share the same module object.
sys.modules.update({
    f"{__name__}.cli": cli,
    f"{__name__}.embeddings": embeddings,
    f"{__name__}.engine": engine,
    f"{__name__}.errors": errors,
    f"{__name__}.optimizer": optimizer,
    f"{__name__}.repository": repository,
    f"{__name__}.source": source,
})

__all__ = ["Ari", "AriError", "Candidate", "ContextResult", "IndexReport", "Repository", "pack_context"]
