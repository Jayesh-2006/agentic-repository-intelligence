"""Evaluate the current local ARI engine against pre-annotated pinned checkouts."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict
from functools import cache
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import tiktoken
import torch

from ari import Ari, Candidate, pack_context
from ari.indexing import INDEX_KEY
from ari.optimizer import DEFAULT_TOKENIZER

DATASET = Path(__file__).with_name("dataset.json")
BUDGETS = (2000, 4000)
MODES = ("standard", "optimized")
BREAK = re.compile(r"\r\n|\r|\n")
REPEATS = 3


def git(*args, cwd=None):
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    return subprocess.run(
        ["git", "-c", f"core.hooksPath={os.devnull}", *map(str, args)],
        cwd=cwd, env=env, check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout.strip()


def checkout(parent, source, spec):
    revision = spec["revision"]
    assert git("rev-parse", "--verify", f"{revision}^{{commit}}", cwd=source) == revision
    root = parent / spec["id"]
    git("clone", "--local", "--no-hardlinks", "--no-checkout", "-c", "core.autocrlf=false",
        "-c", "core.symlinks=false", source, root)
    git("checkout", "--detach", revision, cwd=root)
    assert not git("status", "--porcelain", cwd=root)
    return root


def distribution(samples):
    ordered = sorted(samples)
    return {"median": median(ordered), "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
            "samples": samples}


def read_source(path):
    raw = path.read_bytes()
    source = raw.decode("utf-8")
    starts = [0, *(match.end() for match in BREAK.finditer(source))]
    return source, hashlib.sha256(raw).hexdigest(), starts


def check_source(root, repo_id, row, read):
    assert row.repository_id == repo_id, row
    source, digest, starts = read(root / row.relative_path)
    lo, hi = row.start_offset, row.end_offset
    assert 0 <= lo < hi <= len(source)
    assert row.file_hash == digest and row.text == source[lo:hi]
    assert row.start_line == bisect_right(starts, lo)
    assert row.end_line == bisect_right(starts, hi - 1)


def union(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def ranges(rows):
    by_path = defaultdict(list)
    for row in rows:
        by_path[row.relative_path].append((row.start_offset, row.end_offset))
    return {path: union(parts) for path, parts in by_path.items()}


def span(root, descriptor, read):
    path, first, last = descriptor
    source, _, starts = read(root / path)
    assert 1 <= first <= last <= len(starts), descriptor
    parts = []
    for i in range(first - 1, last):
        start = starts[i]
        line = source[start:starts[i + 1] if i + 1 < len(starts) else len(source)]
        if line.strip():
            parts.append((start + len(line) - len(line.lstrip()), start + len(line.rstrip())))
    assert parts, descriptor
    return path, parts


def compile_judgments(root, queries):
    read = cache(read_source)
    return {
        q["id"]: [
            [[span(root, descriptor, read) for descriptor in choice] for choice in need["alternatives"]]
            for need in q["requirements"]
        ]
        for q in queries
    }


def span_counts(coverage, evidence):
    path, parts = evidence
    overlap = sum(max(0, min(end, hi) - max(start, lo))
                  for start, end in parts for lo, hi in coverage.get(path, ()))
    total = sum(end - start for start, end in parts)
    return overlap, total


def judge(coverage, requirements):
    if not requirements:
        return None
    fractions = []
    for alternatives in requirements:
        counts = [[span_counts(coverage, evidence) for evidence in option] for option in alternatives]
        fractions.append(max(sum(a for a, _ in option) / sum(b for _, b in option) for option in counts))
    complete = [i + 1 for i, fraction in enumerate(fractions) if fraction == 1]
    return {"recall": len(complete) / len(fractions), "mean_fraction": sum(fractions) / len(fractions),
            "all": len(complete) == len(fractions), "complete": complete, "fractions": fractions}


def first_relevant(candidates, requirements):
    # A hit must cover one complete annotated source span by itself to count for MRR.
    evidence = [part for need in requirements for alternative in need for part in alternative]
    for rank, candidate in enumerate(candidates, 1):
        for part in evidence:
            if part[0] == candidate.relative_path:
                got, total = span_counts(ranges([candidate]), part)
                if got == total:
                    return rank
    return None


def candidate_record(row):
    record = asdict(row)
    del record["text"]
    return record


def points(ari, repo):
    """Inspect persisted payloads, including source that was never retrieved."""
    with ari._client() as client:
        offset = None
        while True:
            page, offset = client.scroll(repo.collection, limit=128, offset=offset, with_payload=True)
            yield from page
            if offset is None:
                break


def index_summary(ari, root, repo, report):
    tree = git("ls-tree", "-rl", "HEAD", cwd=root).splitlines()
    sizes = [int(line.split()[3]) for line in tree if line.split()[1] == "blob"]
    partitions = {
        "qdrant_collection": ari.data_dir / "qdrant" / "collection" / repo.collection,
        "cocoindex": ari.data_dir / "index-state" / repo.id,
    }
    return {
        "commit": report.repository.commit, "tracked_blobs": len(sizes), "tracked_bytes": sum(sizes),
        "eligible_files": report.files, "processed_files": report.processed_files,
        "chunks": report.repository.chunks, "index_seconds": report.elapsed_seconds, "skipped": report.skipped,
        "persistent_file_bytes": {
            label: sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
            for label, path in partitions.items()
        },
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def check_packed(ranked, packed, root, repo, budget, read, encoding):
    for segment in packed.segments:
        check_source(root, repo.id, segment, read)
        assert segment.text in packed.context
    assert len(encoding.encode_ordinary(packed.context)) == packed.stats.context_tokens <= budget
    selected = [ranked[d.rank - 1] for d in packed.decisions if d.status == "accepted"]
    actual = ranges(packed.segments)
    assert ranges(selected) == actual
    duplicate_chars = sum(len(row.text) for row in selected) - sum(len(row.text) for row in packed.segments)
    assert duplicate_chars == packed.stats.duplicate_source_chars_eliminated
    if packed.stats.mode == "optimized" and not packed.stats.assembly_fallback:
        assert sum(len(parts) for parts in actual.values()) == len(packed.segments)
    return actual


def benchmark_query(ari, root, repo, query, needs, index_ranges, read, encoding):
    ranked = None
    elapsed = []
    repeated_order = []
    for _ in range(REPEATS):
        started = perf_counter()
        trial = ari.search(repo.id, query["query"])
        elapsed.append((perf_counter() - started) * 1000)
        if ranked is None:
            ranked = trial
        repeated_order.append([row.point_id for row in ranked] == [row.point_id for row in trial])
    for row in ranked:
        check_source(root, repo.id, row, read)
    coverage = {str(cut): judge(ranges(ranked[:cut]), needs) for cut in (5, 10)}
    coverage["pool"] = judge(ranges(ranked), needs)
    coverage["index"] = judge(index_ranges, needs)
    rank = first_relevant(ranked, needs)
    output = {
        "id": query["id"], "category": query["category"], "candidates": [candidate_record(row) for row in ranked],
        "retrieval_ms": distribution(elapsed), "warm_runs_same_order": repeated_order,
        "coverage": coverage, "first_relevant_rank": rank,
        "reciprocal_rank": (1 / rank if rank else 0) if needs else None, "packing": {},
    }
    for budget in BUDGETS:
        pair = output["packing"][str(budget)] = {}
        delivered_by_mode = {}
        samples = {mode: [] for mode in MODES}
        for repeat in range(REPEATS):
            # Alternate first mode to reduce systematic timing bias.
            for mode in MODES if repeat % 2 == 0 else reversed(MODES):
                packed = pack_context(ranked, mode=mode, token_budget=budget)
                samples[mode].append(packed.stats.packing_seconds * 1000)
                if repeat == 0:
                    delivered = check_packed(ranked, packed, root, repo, budget, read, encoding)
                    delivered_by_mode[mode] = delivered
                    pair[mode] = {
                        "evidence": judge(delivered, needs),
                        "stats": {key: value for key, value in asdict(packed.stats).items()
                                  if key not in {"packing_seconds", "retrieval_seconds"}},
                        "accepted_ranks": [d.rank for d in packed.decisions if d.status == "accepted"],
                    }
        assert delivered_by_mode["standard"] == delivered_by_mode["optimized"], (query["id"], budget)
        assert pair["standard"]["accepted_ranks"] == pair["optimized"]["accepted_ranks"], (query["id"], budget)
        assert pair["standard"]["stats"]["context_tokens"] == pair["optimized"]["stats"]["same_selection_standard_tokens"]
        for mode in MODES:
            pair[mode]["packing_ms"] = distribution(samples[mode])
    return output


def refresh_record(report):
    return {"seconds": report.elapsed_seconds, "eligible_files": report.files,
            "processed_files": report.processed_files, "chunks": report.repository.chunks}


def snapshot_by_path(ari, repo):
    current = defaultdict(set)
    for row in points(ari, repo):
        current[row.payload["relative_path"]].add((row.id, row.payload["file_hash"]))
    return dict(current)


def refresh_check(ari, repo, root, spec):
    unchanged = ari.refresh(repo.id)
    assert unchanged.processed_files == 0 and unchanged.repository.chunks == repo.chunks
    before = snapshot_by_path(ari, repo)
    edit, rename, delete = (spec["refresh"][operation] for operation in ("edit", "rename", "delete"))
    renamed = str(Path(rename).with_stem(Path(rename).stem + "_ari_eval")).replace("\\", "/")
    added = str(Path(edit).with_stem("ari_eval_added")).replace("\\", "/")
    original = {name: (root / name).read_bytes() for name in (edit, rename, delete)}
    assert not (root / renamed).exists() and not (root / added).exists()
    assert all(name in before for name in original)
    marker = b"\n// ARI evaluation incremental source marker\n"
    if edit.endswith(".py"):
        marker = marker.replace(b"//", b"#")
    try:
        (root / edit).write_bytes(original[edit] + marker)
        (root / rename).rename(root / renamed)
        (root / delete).unlink()
        (root / added).write_bytes(marker)
        changed = ari.refresh(repo.id)
        assert changed.processed_files == 3 and changed.files == unchanged.files
        after = snapshot_by_path(ari, repo)
        assert set(after) == (set(before) - {rename, delete}) | {renamed, added}
        assert all(after[path] == before[path] for path in before.keys() - original.keys())
        assert not after[edit].intersection(before[edit])
        assert {digest for _, digest in after[edit]} == {hashlib.sha256(original[edit] + marker).hexdigest()}
        assert {digest for _, digest in after[renamed]} == {hashlib.sha256(original[rename]).hexdigest()}
        assert {digest for _, digest in after[added]} == {hashlib.sha256(marker).hexdigest()}
    finally:
        for name, raw in original.items():
            (root / name).write_bytes(raw)
        for name in (renamed, added):
            (root / name).unlink(missing_ok=True)
    restored = ari.refresh(repo.id)
    assert snapshot_by_path(ari, repo) == before and not git("status", "--porcelain", cwd=root)
    return {"unchanged": refresh_record(unchanged), "changed": refresh_record(changed),
            "restored": refresh_record(restored), "point_reconciliation_verified": True}


def interface_check(ari, spec, repo, query, ranked, run, encoding):
    """Open the persistent state from fresh production CLI processes."""
    def cli(*args):
        return subprocess.run(
            [sys.executable, "-c", "from ari.cli import app; app()", "--data-dir", str(ari.data_dir),
             "search", repo.id, query, *map(str, args)],
            check=True, capture_output=True,
        ).stdout

    # Search again from the parent only for the interface smoke check.
    python_rows = [asdict(row) for row in ari.search(repo.id, query)]
    raw = json.loads(cli("--format", "json"))
    assert raw == python_rows
    assert [row["point_id"] for row in raw] == [row["point_id"] for row in ranked]
    destination = run / f"{spec['id']}-export.md"
    cli("--mode", "optimized", "--budget", 2000, "--format", "markdown", "--output", destination)
    exported = json.loads(cli("--mode", "optimized", "--budget", 2000, "--format", "json"))
    python_result = json.loads(json.dumps(asdict(ari.retrieve(repo.id, query, token_budget=2000))))
    assert exported["context"] == python_result["context"]
    for key in ("index", "segments", "decisions"):
        assert exported[key] == python_result[key], key
    for key in exported["stats"].keys() - {"retrieval_seconds", "packing_seconds"}:
        assert exported["stats"][key] == python_result["stats"][key], key
    raw_markdown = destination.read_bytes()
    assert raw_markdown == exported["context"].encode("utf-8")
    assert len(encoding.encode_ordinary(raw_markdown.decode("utf-8"))) == exported["stats"]["context_tokens"]
    return {"stable_candidate_count": len(raw), "exported_markdown_bytes": len(raw_markdown),
            "exported_markdown_tokens": exported["stats"]["context_tokens"], "repository_id": repo.id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="Directory containing the pinned Git clones")
    parser.add_argument("--model-cache", type=Path, required=True, help="ARI data/models with pinned assets")
    parser.add_argument("--run", type=Path, required=True, help="New directory for scratch clones and index files")
    parser.add_argument("--output", type=Path, required=True, help="New JSON result path")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "The baseline requires the existing CUDA-enabled environment."
    args.run = args.run.resolve()
    args.run.mkdir()
    assert not args.output.exists(), "Choose a new result path."
    raw_dataset = DATASET.read_bytes()
    specs = json.loads(raw_dataset)["repositories"]
    roots = {spec["id"]: checkout(args.run, args.sources.resolve() / spec["id"], spec) for spec in specs}
    # Resolve every annotation before making any retrieval call.
    judgments = {spec["id"]: compile_judgments(roots[spec["id"]], spec["queries"]) for spec in specs}
    encoding = tiktoken.get_encoding(DEFAULT_TOKENIZER)
    ari = Ari(args.run / "state")
    # Point the parent at the reviewed assets and copy the same files for normal CLI startup.
    ari._embeddings.cache = args.model_cache.resolve()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_MODULES_CACHE", str(ari._embeddings.cache / "modules"))
    started = perf_counter()
    assert ari._embeddings.dense.device.type == "cuda"
    dense_init = perf_counter() - started
    started = perf_counter()
    _ = ari._embeddings.sparse
    sparse_init = perf_counter() - started
    started = perf_counter()
    ari._embeddings.query("repository context warmup")
    warmup = perf_counter() - started
    results = {
        "dataset_sha256": hashlib.sha256(raw_dataset).hexdigest(), "index_key": INDEX_KEY,
        "configuration": {"tokenizer": DEFAULT_TOKENIZER, "budgets": BUDGETS, "prefetch": 50, "limit": 50,
                          "repeats": REPEATS, "batch_size_initial": ari._embeddings.batch_size},
        "environment": {"platform": platform.platform(), "python": sys.version.split()[0],
                        "processor": platform.processor(), "logical_processors": os.cpu_count(),
                        "git": git("--version"),
                        "versions": {name: version(name) for name in (
                            "cocoindex", "qdrant-client", "torch", "sentence-transformers",
                            "transformers", "fastembed", "tiktoken", "typer", "pytest",
                        )}, "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory},
        "model_load_seconds": {"dense": dense_init, "sparse": sparse_init, "first_forward": warmup},
        "repositories": {},
    }
    print(f"CUDA ready, dense initialization {dense_init:.2f}s, first forward {warmup:.2f}s", flush=True)
    # Keep initial indexing and timings away from child processes and from dirty refreshes.
    for spec in specs:
        name = spec["id"]
        root = roots[name]
        repo = ari.add(root)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        report = ari.index(repo.id)
        torch.cuda.synchronize()
        repo = report.repository
        metrics = index_summary(ari, root, repo, report)
        assert repo.commit == spec["revision"]
        metrics["embedding_batch_size_final"] = ari._embeddings.batch_size
        read = cache(read_source)
        stored = [Candidate(point_id=str(row.id), score=0.0, **row.payload) for row in points(ari, repo)]
        for row in stored:
            check_source(root, repo.id, row, read)
        assert len(stored) == repo.chunks
        metrics["indexed_nonempty_files"] = len({row.relative_path for row in stored})
        corpus = ranges(stored)
        print(f"{name}: {repo.chunks} indexed chunks in {report.elapsed_seconds:.2f}s", flush=True)
        query_rows = [benchmark_query(ari, root, repo, query, judgments[name][query["id"]], corpus, read, encoding)
                      for query in spec["queries"]]
        results["repositories"][name] = {"index": metrics, "queries": query_rows}
        print(f"{name}: {len(query_rows)} paired queries scored and checked", flush=True)
    for location in ("nomic-ai--CodeRankEmbed", "Qdrant--bm25"):
        shutil.copytree(ari._embeddings.cache / location, ari.data_dir / "models" / location)
    for spec in specs:
        name = spec["id"]
        repo = next(repo for repo in ari.list() if repo.name == name)
        metrics = results["repositories"][name]
        query = spec["queries"][0]["query"]
        metrics["interfaces"] = interface_check(
            ari, spec, repo, query, metrics["queries"][0]["candidates"], args.run, encoding,
        )
        metrics["refresh"] = refresh_check(ari, repo, roots[name], spec)
        print(f"{name}: persistence, exports and incremental reconciliation verified", flush=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
        file.write("\n")


if __name__ == "__main__":
    main()
