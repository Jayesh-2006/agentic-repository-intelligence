import json
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from ari import Ari, AriError, Candidate, pack_context
from ari.cli import app
from ari.context.optimizer import ContextIndex

pytest.importorskip("pydantic_ai", reason="install the optional generation extra")

from pydantic_ai.exceptions import ModelConnectionError, ModelHTTPError, ModelTimeoutError
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from ari.investigation import generation


@pytest.fixture(autouse=True)
def no_live_requests(monkeypatch):
    monkeypatch.setattr("pydantic_ai.models.ALLOW_MODEL_REQUESTS", False)


@pytest.fixture
def indexed_context(monkeypatch):
    text = 'def résumé():\r\n    return "``` café"\r\n'
    candidates = [
        Candidate("first", 0.02, "repo", "hash-a", "source.py", "python", 0, len(text), 1, 2, text),
        Candidate("second", 0.01, "repo", "hash-b", "other.py", "python", 0, 5, 1, 1, "x = 1"),
    ]

    def retrieve(self, repository, query, *, mode, token_budget):
        assert repository == "repo" and query == "Question?" and mode == "optimized"
        result = pack_context(candidates, mode=mode, token_budget=token_budget)
        return replace(result, index=ContextIndex("repo", "index key", "indexed time", "commit"))

    monkeypatch.setattr(Ari, "retrieve", retrieve)
    return text


def reply(*ids, status="answered", limitations=()):
    return {
        "status": status,
        "claims": [{"text": "The function returns a string.", "evidence_ids": ids, "inference": True}] if ids else [],
        "limitations": list(limitations),
    }


def set_model(monkeypatch, *outputs):
    calls = []

    def respond(messages, info):
        assert {tool.name for tool in info.function_tools} == {"search_repository", "exact_search", "read_source"}
        assert [tool.name for tool in info.output_tools] == ["submit_answer"]
        output = outputs[len(calls)]
        calls.append(messages[-1])
        return ModelResponse(parts=[ToolCallPart("submit_answer", output)], usage=RequestUsage(
            input_tokens=185, output_tokens=40, output_reasoning_tokens=3, cache_read_tokens=12,
        ))

    monkeypatch.setattr(generation, "_gemini_model", lambda name: FunctionModel(respond, model_name="offline-version"))
    return calls


def test_api_preserves_exact_provenance_and_corrects_one_invalid_citation(monkeypatch, indexed_context):
    calls = set_model(monkeypatch, reply("E3"), reply("E1"))
    result = Ari().ask("repo", "  Question?  ", model="gemini-override", token_budget=300)
    prompt = next(part for part in calls[0].parts if isinstance(part, UserPromptPart))
    delivered = json.loads(prompt.content)
    assert delivered["question"] == "Question?"
    assert [segment["id"] for segment in delivered["evidence"]] == ["E1", "E2"]
    assert delivered["evidence"][0]["text"] == indexed_context
    assert any(
        isinstance(part, ToolReturnPart) and part.outcome == "retried"
        and "Every citation must use an evidence ID" in part.model_response_str()
        for part in calls[1].parts
    )
    assert result.answer.claims[0].evidence_ids == ["E1"]
    assert result.evidence[0].source.text == indexed_context
    assert result.evidence[0].source.file_identity == ("repo", "source.py", "hash-a")
    assert result.evidence[0].source.end_offset == len(indexed_context)
    assert result.index.commit == "commit"
    assert result.context_stats.token_budget == 300
    assert result.model == "gemini-override" and result.response_model == "offline-version"
    assert not result.tools
    assert result.usage.requests == 2 and result.usage.input_tokens == 370 and result.usage.output_tokens == 80
    assert result.usage.output_reasoning_tokens == 6 and result.usage.cache_read_tokens == 24
    assert result.generation_seconds > 0


@pytest.mark.parametrize("invalid", [reply("E9"), {"claims": "invalid"}, reply(status="answered"),
                                      reply("E1", status="partial"), reply("E1", status="insufficient_evidence")])
def test_invalid_output_never_returns_an_answer_after_two_attempts(monkeypatch, indexed_context, invalid):
    calls = set_model(monkeypatch, invalid, invalid)
    with pytest.raises(AriError, match="valid grounded answer"):
        Ari().ask("repo", "Question?")
    assert len(calls) == 2


def test_empty_context_skips_provider(monkeypatch, indexed_context):
    calls = set_model(monkeypatch)
    result = Ari().ask("repo", "Question?", token_budget=0)
    assert result.answer.status == "insufficient_evidence"
    assert result.evidence == () and result.usage.requests == 0
    assert result.generation_seconds == 0 and result.response_model is None and not calls


def test_missing_key_and_model_environment(monkeypatch, indexed_context):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(AriError, match="GEMINI_API_KEY"):
        Ari().ask("repo", "Question?")
    monkeypatch.setenv("ARI_GEMINI_MODEL", "gemini-configured")
    set_model(monkeypatch, reply("E1", status="partial", limitations=["Missing the caller."]))
    result = Ari().ask("repo", "Question?")
    assert result.model == "gemini-configured" and result.answer.status == "partial"


def test_cli_markdown_and_json(monkeypatch, indexed_context):
    set_model(monkeypatch, reply("E1"), reply(status="insufficient_evidence", limitations=["No matching source."]))
    runner = CliRunner()
    markdown = runner.invoke(app, ["ask", "repo", "Question?", "--budget", "300"])
    assert markdown.exit_code == 0, markdown.exception
    assert "**Inference**" in markdown.stdout and "E1 — ` source.py:1–2 `" in markdown.stdout
    raw = runner.invoke(app, ["ask", "repo", "Question?", "--format", "json"])
    assert raw.exit_code == 0, raw.exception
    data = json.loads(raw.stdout)
    assert data["answer"]["status"] == "insufficient_evidence" and data["answer"]["claims"] == []
    assert data["evidence"][0]["source"]["text"] == indexed_context
    assert data["usage"]["requests"] == 1


@pytest.mark.parametrize(("error", "message"), [
    (ModelHTTPError(403, "test", "private provider payload"), "HTTP 403"),
    (ModelHTTPError(429, "test", "private provider payload"), "HTTP 429"),
    (ModelHTTPError(503, "test", "private provider payload"), "HTTP 503"),
    (ModelConnectionError("test", "private provider payload"), "Could not connect"),
    (ModelTimeoutError("test", "private provider payload"), "timed out"),
])
def test_cli_provider_errors_are_sanitized_and_not_retried(monkeypatch, indexed_context, error, message):
    calls = []

    def fail(messages, info):
        calls.append(messages)
        raise error

    monkeypatch.setattr(generation, "_gemini_model", lambda name: FunctionModel(fail))
    result = CliRunner().invoke(app, ["ask", "repo", "Question?", "--format", "json"])
    assert result.exit_code == 1 and len(calls) == 1 and not result.stdout
    assert message in result.stderr and "private provider payload" not in result.stderr
