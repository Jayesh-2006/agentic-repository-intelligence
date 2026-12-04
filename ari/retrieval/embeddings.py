"""Pinned local embedding models and their query/document conventions."""

import hashlib
import json
import os
from functools import cached_property
from pathlib import Path

from huggingface_hub import snapshot_download
from qdrant_client.models import SparseVector

from ..core import AriError

DENSE_MODEL = "nomic-ai/CodeRankEmbed"
DENSE_REVISION = "3c4b60807d71f79b43f3c4363786d9493691f8b1"
DENSE_SIZE = 768
QUERY_PREFIX = "Represent this query for searching relevant code: "
SPARSE_MODEL = "Qdrant/bm25"
SPARSE_REVISION = "22b8d2af71a76161e18dd432d2cee0eefa66e412"

_CODE_HASHES = {
    "configuration_hf_nomic_bert.py": "8632792e922e62ab1a6feaab15baf406e223c0547a21de23ab4f520b2b36d674",
    "modeling_hf_nomic_bert.py": "502ccfb9c2d5dac976109ac2f04dc3125d8540329e5d4af92bc587d6dc65edcd",
}
_DENSE_FILES = (
    *_CODE_HASHES, "model.safetensors", "config.json", "config_sentence_transformers.json", "modules.json",
    "sentence_bert_config.json", "1_Pooling/config.json", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.txt",
)


def _snapshot(cache: Path, repo_id: str, revision: str, files: tuple[str, ...]) -> Path:
    path = cache / repo_id.replace("/", "--") / revision
    try:
        if not all((path / name).is_file() for name in files):
            snapshot_download(repo_id, revision=revision, local_dir=path, allow_patterns=files, token=False)
        if all((path / name).is_file() for name in files):
            return path
    except Exception as exc:
        raise AriError(f"Cannot download or open the pinned {repo_id} snapshot. Check network and cache access.") from exc
    raise AriError(f"The pinned {repo_id} snapshot is incomplete.")


class Embeddings:
    def __init__(self, cache: Path) -> None:
        self.cache = cache

    @cached_property
    def batch_size(self) -> int:
        try:
            size = int(os.environ.get("ARI_EMBED_BATCH_SIZE", "16"))
        except ValueError as exc:
            raise AriError("ARI_EMBED_BATCH_SIZE must be a positive integer.") from exc
        if size < 1:
            raise AriError("ARI_EMBED_BATCH_SIZE must be a positive integer.")
        return size

    @cached_property
    def dense(self):
        path = _snapshot(self.cache, DENSE_MODEL, DENSE_REVISION, _DENSE_FILES)
        for name, expected in _CODE_HASHES.items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
                raise AriError(f"Reviewed CodeRankEmbed code checksum failed for {name}.")
        config = json.loads((path / "config.json").read_bytes())
        if (path / "pytorch_model.bin").exists() or config.get("auto_map") != {
            "AutoConfig": "configuration_hf_nomic_bert.NomicBertConfig",
            "AutoModel": "modeling_hf_nomic_bert.NomicBertModel",
        }:
            raise AriError("Unexpected CodeRankEmbed checkpoint or model configuration.")

        os.environ.setdefault("HF_MODULES_CACHE", str(self.cache / "modules"))
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        model = SentenceTransformer(str(path), device=device, trust_remote_code=True, local_files_only=True)
        if model.get_sentence_embedding_dimension() != DENSE_SIZE or model.prompts.get("query") != QUERY_PREFIX:
            raise AriError("CodeRankEmbed dimensions or query instructions do not match the index configuration.")
        return model

    @cached_property
    def sparse(self):
        from fastembed import SparseTextEmbedding

        path = _snapshot(self.cache, SPARSE_MODEL, SPARSE_REVISION, ("english.txt",))
        return SparseTextEmbedding(
            model_name=SPARSE_MODEL, specific_model_path=str(path), local_files_only=True
        )

    def _dense(self, texts: list[str], prefix: str = "") -> list[list[float]]:
        import torch

        batch_size = self.batch_size
        model = self.dense
        lengths = model.tokenizer(
            [prefix + text for text in texts], truncation=False, return_length=True, verbose=False
        )["length"]
        if max(lengths) > model.max_seq_length:
            raise AriError(f"An embedding input exceeds the CodeRankEmbed limit of {model.max_seq_length} tokens.")
        while True:
            try:
                return model.encode(
                    texts, prompt=prefix, normalize_embeddings=True, show_progress_bar=False, batch_size=batch_size
                ).tolist()
            except torch.cuda.OutOfMemoryError as exc:
                if model.device.type != "cuda" or batch_size == 1:
                    raise AriError("CodeRankEmbed ran out of memory while embedding a single input.") from exc
            batch_size = max(1, batch_size // 2)
            self.batch_size = batch_size
            torch.cuda.empty_cache()

    def documents(self, texts: list[str]) -> tuple[list[list[float]], list[SparseVector]]:
        return self._dense(texts), [_sparse_vector(row) for row in self.sparse.embed(texts)]

    def query(self, text: str) -> tuple[list[float], SparseVector]:
        return self._dense([text], QUERY_PREFIX)[0], _sparse_vector(next(self.sparse.query_embed(text)))


def _sparse_vector(row) -> SparseVector:
    return SparseVector(indices=row.indices.tolist(), values=row.values.tolist())
