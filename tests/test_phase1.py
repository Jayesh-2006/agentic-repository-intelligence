import hashlib
import json
import os
import stat
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path, PurePath

import pytest
from qdrant_client import QdrantClient, models

from ari import Ari, AriError
from ari.indexing import source_chunks
from ari.repository import github_url
from ari.source import MAX_FILE_BYTES, SourceMatcher


def test_cocoindex_offsets_preserve_unicode_and_newlines():
    source = "\ufeff# café 😀\r\n" + "".join(
        f'def example_{i}():\r\n    return "résumé {i} 🧪"\r\n\r\n' for i in range(100)
    )
    chunks = list(source_chunks(source, "sample.py"))
    assert len(chunks) > 1
    for row in chunks:
        start, end = row["start_offset"], row["end_offset"]
        assert row["text"] == source[start:end]
        assert row["start_line"] == 1 + source[:start].count("\r\n")
        assert row["end_line"] == 1 + source[:end - 1].count("\r\n")
        assert row["language"] == "python"


def test_plain_directory_ignore_and_safety(tmp_path):
    (tmp_path / ".gitignore").write_text("*.skip.py\n!public.skip.py\nignored/\n", encoding="utf-8")
    (tmp_path / "ignored").mkdir()
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested/.gitignore").write_text("/public.skip.py\n", encoding="utf-8")
    for name in ("local.skip.py", "public.skip.py", "nested/public.skip.py", ".env", ".env.example", "logo.png"):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    matcher = SourceMatcher(tmp_path, tmp_path / "unused", False, Counter())
    assert not matcher.is_file_included(PurePath("local.skip.py"))
    assert matcher.is_file_included(PurePath("public.skip.py"))
    assert not matcher.is_file_included(PurePath("nested/public.skip.py"))
    assert not matcher.is_dir_included(PurePath("ignored"))
    assert not matcher.is_file_included(PurePath(".env"))
    assert matcher.is_file_included(PurePath(".env.example"))
    assert not matcher.is_file_included(PurePath("logo.png"))


def test_source_adjacent_build_and_dependency_files(tmp_path):
    supported = ("go.mod", "go.work", "meson.build", "meson.options", "requirements.in", "rules.mk")
    rejected = ("audio.mod", "unrelated.in", "credentials.mk", "private/go.mod")
    (tmp_path / "private").mkdir()
    (tmp_path / ".gitignore").write_text("/private/go.mod\n", encoding="utf-8")
    for name in supported + rejected:
        (tmp_path / name).write_text("fixture\n", encoding="utf-8")
    matcher = SourceMatcher(tmp_path, tmp_path / "unused", False, Counter())
    assert all(matcher.is_file_included(PurePath(name)) for name in supported)
    assert not any(matcher.is_file_included(PurePath(name)) for name in rejected)


def test_github_url_and_local_removal(tmp_path):
    assert github_url("https://github.com/pallets/itsdangerous/") == "https://github.com/pallets/itsdangerous.git"
    for bad in ("https://example.com/a/b", "https://github.com/a/b/tree/main", "https://u@github.com/a/b", "file:///tmp/a"):
        with pytest.raises(AriError):
            github_url(bad)
    path = tmp_path / "source"
    path.mkdir()
    (path / "keep.py").write_text("print(1)\n", encoding="utf-8")
    ari = Ari(tmp_path / "state")
    repo = ari.add(path)
    assert Ari(tmp_path / "state").list() == [repo]
    managed = ari.data_dir / "index-state" / repo.id
    managed.mkdir(parents=True)
    readonly = managed / "state.bin"
    readonly.write_bytes(b"index state")
    readonly.chmod(stat.S_IREAD)
    ari.remove(repo.id)
    assert ari.list() == []
    assert not managed.exists()
    assert (path / "keep.py").is_file()


@pytest.mark.skipif(not os.getenv("ARI_TEST_MODEL_CACHE"), reason="requires downloaded CodeRankEmbed and BM25 assets")
def test_real_incremental_hybrid_workflow(tmp_path):
    path = tmp_path / "fixture"
    path.mkdir()
    subprocess.run(["git", "init", str(path)], check=True, capture_output=True)
    (path / ".gitignore").write_text("ignored.py\nignored/go.mod\n", encoding="utf-8")
    (path / ".git/info/exclude").write_text("local_only.py\n", encoding="utf-8")
    first = '# café\r\ndef pebble_digest(value):\r\n    return "river" + value\r\n'
    (path / "digest.py").write_bytes(first.encode())
    (path / "remove.py").write_text("def unique_mink_marker():\n    return 1\n", encoding="utf-8")
    (path / "README.md").write_text("A project that computes pebble digests.\n", encoding="utf-8")
    (path / "config.toml").write_text('prefix = "river"\n', encoding="utf-8")
    (path / "test_sample.py").write_text("def test_marker():\n    assert True\n", encoding="utf-8")
    for name in ("ignored.py", "local_only.py", ".env", "credentials.json"):
        (path / name).write_text("excluded_marker = 1\n", encoding="utf-8")
    (path / "binary.py").write_bytes(b"not\0text")
    for name, raw in (("ignored", b"go 1.22\n"), ("binary", b"go\0"),
                      ("oversized", b"x" * (MAX_FILE_BYTES + 1))):
        (path / name).mkdir()
        (path / name / "go.mod").write_bytes(raw)
    private = tmp_path / "outside"
    private.mkdir()
    (private / "leak.py").write_text("out_of_tree_marker = 1\n", encoding="utf-8")
    link = path / "external"
    if os.name == "nt":
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(link), str(private)], check=True, capture_output=True)
    else:
        link.symlink_to(private, target_is_directory=True)

    data = tmp_path / "state"
    ari = Ari(data)
    ari._embeddings.cache = Path(os.environ["ARI_TEST_MODEL_CACHE"]).resolve()
    repo = ari.add(path)
    indexed = ari.index(repo.id)
    assert indexed.processed_files == indexed.files == 6
    assert indexed.skipped["binary"] == 2
    assert indexed.skipped["oversized"] == 1
    if expected_device := os.environ.get("ARI_TEST_DEVICE"):
        assert ari._embeddings.dense.device.type == expected_device
    hits = ari.search(repo.id, "pebble_digest")
    assert hits[0].relative_path == "digest.py"
    assert all(hit.repository_id == repo.id for hit in hits)
    assert {hit.relative_path for hit in hits} == {
        ".gitignore", "digest.py", "remove.py", "README.md", "config.toml", "test_sample.py",
    }
    for hit in hits:
        raw = (path / hit.relative_path).read_bytes()
        assert hit.text == raw.decode()[hit.start_offset:hit.end_offset]
        assert hit.file_hash == hashlib.sha256(raw).hexdigest()
    with closing(QdrantClient(path=str(data / "qdrant"))) as client:
        params = client.get_collection(repo.collection).config.params
        assert params.sparse_vectors["sparse"].modifier == models.Modifier.IDF
        points, _ = client.scroll(repo.collection, with_vectors=True)
        assert all(len(point.vector["dense"]) == 768 for point in points)
        point = next(point for point in points if point.payload["relative_path"] == "digest.py")
        assert point.vector["sparse"].indices
        stale_ids = {point.id for point in points if point.payload["relative_path"] in {"digest.py", "remove.py", "test_sample.py"}}

    assert ari.refresh(repo.id).processed_files == 0
    modified = path / "digest.py"
    info = modified.stat()
    updated = first.replace("river", "creek")
    modified.write_bytes(updated.encode())
    os.utime(modified, ns=(info.st_atime_ns, info.st_mtime_ns))
    (path / "remove.py").unlink()
    (path / "test_sample.py").rename(path / "test_renamed.py")
    go_module = b"module example.org/turquoise\n\ngo 1.22\n"
    (path / "go.mod").write_bytes(go_module)
    assert ari.refresh(repo.id).processed_files == 3
    refreshed = ari.search(repo.id, "pebble_digest")
    assert "creek" in refreshed[0].text
    assert not stale_ids.intersection(row.point_id for row in refreshed)
    assert {row.relative_path for row in refreshed}.isdisjoint({"remove.py", "test_sample.py"})
    manifest, = [row for row in refreshed if row.relative_path == "go.mod"]
    assert manifest.text == go_module.decode()[manifest.start_offset:manifest.end_offset]
    assert "go 1.22" in manifest.text
    assert manifest.file_hash == hashlib.sha256(go_module).hexdigest()
    assert ari.search(repo.id, "the", limit=1)  # Empty BM25 still permits native dense retrieval.

    isolated_path = tmp_path / "second"
    isolated_path.mkdir()
    (isolated_path / "isolated.py").write_text(first, encoding="utf-8")
    isolated = ari.add(isolated_path)
    assert ari.index(isolated.id).repository.chunks == 1
    assert [row.relative_path for row in ari.search(isolated.id, "pebble_digest")] == ["isolated.py"]

    env = {
        **os.environ, "ARI_DATA_DIR": str(data), "HF_HUB_OFFLINE": "1",
    }
    # Reopening the existing index should require no refresh. The child shares the pinned assets.
    script = (
        "import json, os, sys; from pathlib import Path; from ari import Ari; "
        "ari = Ari(); ari._embeddings.cache = Path(os.environ['ARI_TEST_MODEL_CACHE']); "
        "print(json.dumps([row.point_id for row in ari.search(sys.argv[1], 'pebble_digest', limit=1)]))"
    )
    command = [sys.executable, "-c", script, repo.id]
    result = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8", env=env)
    assert json.loads(result.stdout) == [refreshed[0].point_id]

    ari.remove(repo.id)
    assert modified.exists() and link.exists()
    assert [row.id for row in ari.list()] == [isolated.id]
    assert not (data / "index-state" / repo.id).exists()
    with closing(QdrantClient(path=str(data / "qdrant"))) as client:
        assert not client.collection_exists(repo.collection)
        assert client.collection_exists(isolated.collection)
