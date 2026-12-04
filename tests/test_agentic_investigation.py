import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import replace
from uuid import uuid4

import pytest
from qdrant_client import models
from typer.testing import CliRunner

from ari import Ari
from ari.cli import app
from ari.context.optimizer import DEFAULT_TOKENIZER
from ari.indexing import INDEX_KEY, source_chunks
from ari.indexing.repository import write_registry
from ari.retrieval.embeddings import DENSE_SIZE

pytest.importorskip("pydantic_ai", reason="install the optional generation extra")

import tiktoken
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from ari.investigation import generation
from ari.investigation import tools
from ari.investigation.tools import RepositoryTools, ToolResult
from ari.navigation.source_access import RepositorySources


SOURCE = '\ufeff# café 🧪\r\ndef example():\r\n    return "answer [abc]"\r\n'
LONG_SOURCE = "# Large fixture\n" + "x = 'bounded reply text'\n" * 160


@pytest.fixture(autouse=True)
def no_live_requests(monkeypatch):
    monkeypatch.setattr("pydantic_ai.models.ALLOW_MODEL_REQUESTS", False)


@pytest.fixture
def indexed_repo(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    ari = Ari(tmp_path / "state")
    repo = ari.add(root)
    sources = {
        "src/example.py": SOURCE,
        "src/big.py": LONG_SOURCE,
        "src/old.py": "# stale marker [abc]\n",
        ".env": "# excluded marker [abc]\n",
        "ignored/work.py": "# ignored marker [abc]\n",
    }
    vector = [1.0, *([0.0] * (DENSE_SIZE - 1))]
    points = []
    for name, text in sources.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = text.encode("utf-8")
        path.write_bytes(raw)
        for chunk in source_chunks(text, name):
            points.append(models.PointStruct(
                id=str(uuid4()),
                vector={"dense": vector, "sparse": models.SparseVector(indices=[1], values=[1.0])},
                payload={**chunk, "repository_id": repo.id, "relative_path": name,
                         "file_hash": hashlib.sha256(raw).hexdigest()},
            ))
    # Intentionally leave stale and previously indexed but now ignored/excluded payloads.
    modified = root / "src/old.py"
    original = modified.stat()
    modified.write_bytes(b"# fresh marker [abc]\n")
    os.utime(modified, ns=(original.st_atime_ns, original.st_mtime_ns))
    (root / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (root / "unindexed.py").write_text("# unindexed marker [abc]\n", encoding="utf-8")
    (tmp_path / "outside.py").write_text("# outside marker [abc]\n", encoding="utf-8")
    with ari._locked(), ari._client() as client:
        client.create_collection(
            repo.collection, vectors_config={"dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        client.upsert(repo.collection, points)
        ready = replace(repo, status="ready", index_key=INDEX_KEY, chunks=len(points), indexed_at="2026-12-04T06:00:00+00:00")
        write_registry(ari.data_dir, {repo.id: ready})
    monkeypatch.setattr(type(ari._embeddings), "query", lambda self, text: (
        vector, models.SparseVector(indices=[1], values=[1.0]),
    ))
    return ari, ready, root


def install_model(monkeypatch, *turns):
    calls = []

    async def respond(messages, info):
        turn = turns[len(calls)]
        calls.append(messages)
        response = turn(messages, info)
        if asyncio.iscoroutine(response):
            response = await response
        return ModelResponse(parts=response, usage=RequestUsage(
            input_tokens=185, output_tokens=40, output_reasoning_tokens=3, cache_read_tokens=12,
        ))

    monkeypatch.setattr(generation, "_gemini_model", lambda name: FunctionModel(respond, model_name="offline-investigator"))
    return calls


def tool_returns(messages, name):
    return [part.content
            for message in messages for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == name and part.outcome == "success"]


def prompt_evidence(messages):
    prompt = next(part for message in messages for part in message.parts if isinstance(part, UserPromptPart))
    return json.loads(prompt.content)["evidence"]


def answer(*ids, status="answered", limitations=()):
    return [ToolCallPart("submit_answer", {
        "status": status,
        "claims": [{"text": "The implementation returns a string.", "evidence_ids": ids, "inference": False}]
        if ids else [],
        "limitations": list(limitations),
    })]


def test_source_provenance_hybrid_followup_and_partial_answer(monkeypatch, indexed_repo):
    ari, repo, _ = indexed_repo
    requested = {"query": "Where is example implemented?"}

    def hybrid(messages, info):
        names = {signature.name for signature in info.function_tools}
        assert names == {"search_repository", "exact_search", "read_source"}
        return [ToolCallPart("search_repository", requested)]

    def read(messages, info):
        [reply] = tool_returns(messages, "search_repository")
        assert {item["path"] for item in reply["evidence"]} <= {"src/example.py", "src/big.py"}
        return [ToolCallPart("read_source", {"path": "src/example.py", "start_line": 2, "end_line": 3})]

    def final(messages, info):
        [reply] = tool_returns(messages, "read_source")
        [item] = reply["evidence"]
        assert item["text"] == SOURCE[SOURCE.index("def "):]
        return answer(item["id"], status="partial", limitations=["The caller was not located."])

    install_model(monkeypatch, hybrid, read, final)
    result = ari.ask(repo.id, "Where is example implemented and what calls it?", model="offline")
    assert result.index.repository_id == repo.id
    assert result.answer.status == "partial"
    assert result.usage.requests == 3 and result.usage.input_tokens == 555
    assert result.usage.cache_read_tokens == 36 and result.usage.output_reasoning_tokens == 9
    assert [entry.name for entry in result.tools] == ["search_repository", "read_source"]
    assert result.tools[0].response_tokens <= 1_000
    source_id, = result.answer.claims[0].evidence_ids
    item, = [row for row in result.evidence if row.id == source_id]
    assert source_id in result.tools[-1].evidence_ids
    assert item.source.file_identity == (repo.id, "src/example.py", hashlib.sha256(SOURCE.encode()).hexdigest())
    assert (item.source.start_offset, item.source.end_offset) == (SOURCE.index("def "), len(SOURCE))
    assert (item.source.start_line, item.source.end_line) == (2, 3)
    assert "src/example.py" in result.to_markdown()


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
@pytest.mark.parametrize("group", [0, 1, 2])
def test_exact_search_literal_and_live_access_boundaries(monkeypatch, indexed_repo, group):
    ari, repo, root = indexed_repo
    denied = ["../outside.py", str(root / "src/example.py"), ".env", "ignored/work.py", "src/old.py", "unindexed.py"]
    denied = denied[group * 2:group * 2 + 2]

    def outside_or_stale(messages, info):
        return [ToolCallPart("read_source", {"path": path, "start_line": 1, "end_line": 1}) for path in denied]

    def exact(messages, info):
        replies = tool_returns(messages, "read_source")
        assert len(replies) == len(denied) and all(not reply.get("evidence") for reply in replies)
        return [ToolCallPart("exact_search", {"identifier": "[abc]"})]

    def final(messages, info):
        [reply] = tool_returns(messages, "exact_search")
        [item] = reply["evidence"]
        assert item["path"] == "src/example.py" and "[abc]" in item["text"]
        return answer(item["id"])

    install_model(monkeypatch, outside_or_stale, exact, final)
    result = ari.ask(repo.id, "Find the literal marker.")
    [evidence_id] = result.tools[-1].evidence_ids
    assert result.tools[-1].name == "exact_search"
    assert result.answer.claims[0].evidence_ids == [evidence_id]


def test_replaced_directory_link_cannot_supply_source_even_with_same_hash(monkeypatch, indexed_repo, tmp_path):
    ari, repo, root = indexed_repo
    outside = tmp_path / "moved-source-directory"
    (root / "src").rename(outside)
    if os.name == "nt":
        link = subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(root / "src"), str(outside)],
                              capture_output=True)
        if link.returncode:
            pytest.skip("could not create a fixture junction on this filesystem")
    else:
        (root / "src").symlink_to(outside, target_is_directory=True)

    def follow_link(messages, info):
        return [ToolCallPart("read_source", {"path": "src/example.py", "start_line": 1, "end_line": 3})]

    def final(messages, info):
        [reply] = tool_returns(messages, "read_source")
        assert reply["status"] == "unavailable" and not reply["evidence"]
        return answer(status="insufficient_evidence", limitations=["The path could not be read."])

    install_model(monkeypatch, follow_link, final)
    result = ari.ask(repo.id, "Read example.py through the replaced directory.")
    assert result.answer.status == "insufficient_evidence" and not result.tools[0].evidence_ids


def test_tool_budget_caps_visible_text_and_citations_can_be_corrected(monkeypatch, indexed_repo):
    ari, repo, _ = indexed_repo
    budget = 120
    monkeypatch.setattr(tools, "SOURCE_TOOL_TOKENS", budget)
    tokenizer = tiktoken.get_encoding(DEFAULT_TOKENIZER)

    def large_read(messages, info):
        return [ToolCallPart("read_source", {"path": "src/big.py", "start_line": 1, "end_line": 160})]

    def invalid_citation(messages, info):
        [part] = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        assert len(tokenizer.encode_ordinary(part.model_response_str())) <= budget
        return answer("not-a-delivered-evidence-id")

    def correction(messages, info):
        assert any(isinstance(part, ToolReturnPart) and part.outcome == "retried"
                   and "Every citation" in part.model_response_str() for part in messages[-1].parts)
        return answer(status="insufficient_evidence", limitations=["No source range supported the claim."])

    calls = install_model(monkeypatch, large_read, invalid_citation, correction)
    result = ari.ask(repo.id, "Explain all of big.py.")
    assert len(calls) == 3 and result.answer.status == "insufficient_evidence"
    assert not result.answer.claims
    assert not result.tools[0].evidence_ids


def test_truncation_status_still_fits_the_serialized_tool_budget(indexed_repo, tmp_path, monkeypatch):
    ari, repo, _ = indexed_repo
    sources = RepositorySources(ari, repo.id)
    first = sources.read("src/big.py").segment(1, 10)
    second = sources.read("src/example.py").segment(1, 3)
    initial = {
        "evidence": [{
            "id": "E1", "path": first.relative_path, "start_line": first.start_line,
            "end_line": first.end_line, "text": first.text,
        }],
    }
    tokenizer = tiktoken.get_encoding(DEFAULT_TOKENIZER)
    budget = len(tokenizer.encode_ordinary(json.dumps(initial, ensure_ascii=False, separators=(",", ":"))))
    monkeypatch.setattr(tools, "SOURCE_TOOL_TOKENS", budget)
    repository_tools = RepositoryTools(ari, sources.index, (), tmp_path, deadline=0)
    payload = repository_tools._deliver("read_source", 1, 0, ToolResult((first, second)))
    assert payload["status"] == "truncated"
    assert len(tokenizer.encode_ordinary(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))) <= budget
    assert [item.id for item in repository_tools.evidence] == [item["id"] for item in payload["evidence"]]


def test_literal_miss_allows_full_source_read(monkeypatch, indexed_repo):
    ari, repo, _ = indexed_repo

    def search(messages, info):
        return [ToolCallPart("exact_search", {"identifier": "no-such-literal-marker"})]

    def fallback(messages, info):
        [reply] = tool_returns(messages, "exact_search")
        assert not reply.get("evidence")
        return [ToolCallPart("read_source", {"path": "src/big.py", "start_line": 1, "end_line": 161})]

    def final(messages, info):
        [reply] = tool_returns(messages, "read_source")
        [item] = reply["evidence"]
        assert set(reply) == {"evidence"}
        assert item["text"] == LONG_SOURCE
        return answer(item["id"])

    install_model(monkeypatch, search, fallback, final)
    result = ari.ask(repo.id, "Locate and explain example.")
    assert result.answer.status == "answered" and result.usage.requests == 3
    assert [tool.name for tool in result.tools] == ["exact_search", "read_source"]


def test_tool_limit_rejects_oversized_batch(monkeypatch, indexed_repo):
    ari, repo, _ = indexed_repo

    def read_batch(messages, info):
        return [
            ToolCallPart("read_source", {"path": "src/example.py", "start_line": line, "end_line": line})
            for line in range(1, 10)
        ]

    def synthesize(messages, info):
        assert not info.function_tools
        return answer(prompt_evidence(messages)[0]["id"], status="partial", limitations=["More source needed."])

    calls = install_model(monkeypatch, read_batch, synthesize)
    result = ari.ask(repo.id, "Keep reading.")
    assert len(calls) == 2 and not result.tools
    assert result.answer.status == "partial" and result.termination_reason == "tool_limit"


def test_eight_follow_ups_leave_room_for_answer_and_correction(monkeypatch, indexed_repo):
    ari, repo, _ = indexed_repo

    def read(messages, info):
        assert info.function_tools
        line = 2 + len(tool_returns(messages, "read_source"))
        return [ToolCallPart("read_source", {"path": "src/big.py", "start_line": line, "end_line": line})]

    def invalid_citation(messages, info):
        assert not info.function_tools
        return answer("unknown-id")

    def correct(messages, info):
        assert not info.function_tools
        last = prompt_evidence(messages)[-1]
        return answer(last["id"])

    install_model(monkeypatch, *([read] * 8), invalid_citation, correct)
    result = ari.ask(repo.id, "Read eight ranges then answer.")
    assert result.usage.requests == 10 and len(result.tools) == 8
    assert result.termination_reason == "tool_limit"
    assert result.answer.claims[0].evidence_ids == list(result.tools[-1].evidence_ids)


@pytest.mark.parametrize("limit", [None, "12000"])
def test_input_budget_default_and_reserved_synthesis(monkeypatch, indexed_repo, limit):
    ari, repo, _ = indexed_repo
    if limit is None:
        monkeypatch.delenv("ARI_INPUT_TOKEN_LIMIT", raising=False)
    else:
        monkeypatch.setenv("ARI_INPUT_TOKEN_LIMIT", limit)
    turns = 0

    def respond(messages, info):
        nonlocal turns
        turns += 1
        if limit is None and turns == 5:
            assert info.function_tools
            [item] = tool_returns(messages, "read_source")[-1]["evidence"]
            parts, input_tokens = answer(item["id"]), 7330
        elif turns == 1 or limit is None:
            assert info.function_tools
            parts = [ToolCallPart("read_source", {"path": "src/big.py", "start_line": turns, "end_line": turns})]
            input_tokens = 7200
        else:
            assert not info.function_tools and not tool_returns(messages, "read_source")
            parts = answer(prompt_evidence(messages)[0]["id"], status="partial", limitations=["More source needed."])
            input_tokens = 500
        return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=input_tokens, output_tokens=40))

    monkeypatch.setattr(generation, "_gemini_model", lambda name: FunctionModel(respond))
    result = ari.ask(repo.id, "How does the worker finish?")
    assert result.answer.claims[0].evidence_ids == list(result.tools[-1].evidence_ids)
    if limit is None:
        assert result.termination_reason == "completed" and result.answer.status == "answered"
        assert result.usage.input_tokens == 36130 and len(result.tools) == 4 and turns == 5
    else:
        assert result.termination_reason == "token_limit" and result.answer.status == "partial"
        assert result.usage.input_tokens == 7700 and len(result.tools) == 1 and turns == 2


def test_reserved_output_budget_and_citation_validation(monkeypatch, indexed_repo):
    ari, repo, _ = indexed_repo
    turns = 0

    def respond(messages, info):
        nonlocal turns
        turns += 1
        if turns == 1:
            parts = [ToolCallPart("read_source", {"path": "src/example.py", "start_line": 2, "end_line": 3})]
            return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=200, output_tokens=1900))
        assert turns == 2 and not info.function_tools
        assert info.model_settings["max_tokens"] <= 4096 - 1900
        assert any(item["start_line"] == 2 and item["end_line"] == 3 for item in prompt_evidence(messages))
        return ModelResponse(parts=answer("unknown-id"), usage=RequestUsage(input_tokens=200, output_tokens=40))

    monkeypatch.setattr(generation, "_gemini_model", lambda name: FunctionModel(respond))
    result = ari.ask(repo.id, "Explain the function.")
    assert turns == 2 and len(result.tools) == 1
    assert result.termination_reason == "token_limit" and result.answer.status == "insufficient_evidence"
    assert not result.answer.claims and "validation" in result.answer.limitations[0]


def test_reserved_synthesis_after_transient_provider_error(monkeypatch, indexed_repo):
    ari, repo, _ = indexed_repo

    def read(messages, info):
        return [ToolCallPart("read_source", {"path": "src/example.py", "start_line": 2, "end_line": 3})]

    def fail(messages, info):
        raise ModelHTTPError(503, "offline", "private provider payload")

    def synthesize(messages, info):
        assert not info.function_tools
        item = prompt_evidence(messages)[-1]
        return answer(item["id"], status="partial", limitations=["More source needed."])

    calls = install_model(monkeypatch, read, fail, synthesize)
    result = ari.ask(repo.id, "Explain the function.")
    assert len(calls) == 3 and result.termination_reason == "provider_error" and result.answer.status == "partial"
    assert result.answer.claims[0].evidence_ids == list(result.tools[0].evidence_ids)


def test_timeout_is_bounded_and_provider_failure_is_sanitized(monkeypatch, indexed_repo):
    ari, repo, _ = indexed_repo

    async def slow(messages, info):
        await asyncio.sleep(20)
        pytest.fail("model deadline did not cancel the request")

    monkeypatch.setattr(generation, "ANSWER_TIMEOUT", 1)
    def synthesize(messages, info):
        assert not info.function_tools
        return answer(prompt_evidence(messages)[0]["id"], status="partial", limitations=["More source needed."])

    calls = install_model(monkeypatch, slow, synthesize)
    result = ari.ask(repo.id, "Wait forever.")
    assert len(calls) == 2 and result.answer.status == "partial"
    assert result.termination_reason == "timeout" and result.generation_seconds < 3

    def fail(messages, info):
        raise ModelHTTPError(429, "offline", "private provider payload")

    calls = install_model(monkeypatch, fail)
    cli = CliRunner().invoke(app, ["--data-dir", str(ari.data_dir), "ask", repo.id, "Question?", "--format", "json"])
    assert cli.exit_code == 1 and len(calls) == 1 and not cli.stdout
    assert "provider_error" in cli.stderr and "429" in cli.stderr and "private provider payload" not in cli.stderr
