import hashlib
import re
from dataclasses import replace

import pytest
import tiktoken

from ari import AriError, Candidate, pack_context
from ari import optimizer


def candidate(rank, source, start=0, end=None, *, path="src/example.py", repo="repo"):
    end = len(source) if end is None else end
    breaks = [match.end() for match in re.finditer(r"\r\n|\r|\n", source)]
    return Candidate(
        point_id=str(rank), score=1 / rank, repository_id=repo, relative_path=path,
        file_hash=hashlib.sha256(source.encode()).hexdigest(), language="python",
        start_offset=start, end_offset=end, text=source[start:end],
        start_line=1 + sum(position <= start for position in breaks),
        end_line=1 + sum(position < end for position in breaks),
    )


def tokens(text):
    return len(tiktoken.get_encoding("cl100k_base").encode_ordinary(text))


def test_optimized_bridges_multiple_ranges_and_reports_same_selection_savings():
    source = "0123456789abcdefghijklmnopqrstuv"
    rows = [
        candidate(1, source, 10, 15), candidate(2, source, 0, 4), candidate(3, source, 20, 23),
        candidate(4, source, 3, 21), candidate(5, source, 8, 9), candidate(6, source, 23, 25),
        candidate(7, source, 27, 31),
    ]
    optimized = pack_context(rows)
    standard = pack_context(rows, mode="standard")
    assert [(s.start_offset, s.end_offset, s.text, s.retrieval_ranks) for s in optimized.segments] == [
        (0, 25, source[:25], (1, 2, 3, 4, 5, 6)), (27, 31, source[27:31], (7,)),
    ]
    assert optimized.context.count("*Source gap*") == 1
    assert source[25:27] not in [part.text for part in optimized.segments]
    assert [part.start_offset for part in standard.segments] == [0, 3, 8, 10, 20, 23, 27]
    assert optimized.decisions == standard.decisions
    stats = optimized.stats
    assert (stats.candidate_count, stats.accepted_count, stats.skipped_count) == (7, 7, 0)
    assert (stats.segment_count, stats.file_count) == (2, 1)
    assert stats.duplicate_source_chars_eliminated == 8
    assert stats.contained_source_chars_skipped == 6
    assert stats.same_selection_standard_tokens == tokens(standard.context)
    assert stats.same_selection_assembly_savings_tokens == tokens(standard.context) - tokens(optimized.context) > 0
    assert stats.context_tokens == tokens(optimized.context)
    assert stats.budget_utilization == stats.context_tokens / 4000
    assert stats.packing_seconds > 0
    assert standard.stats.same_selection_assembly_savings_tokens == standard.stats.duplicate_source_chars_eliminated == 0


def test_separates_versions_and_repositories_and_orders_by_best_accepted_rank():
    rows = [
        candidate(1, "old text", 4), candidate(2, "another file", path="a.py"),
        candidate(3, "new text"), candidate(4, "old text", repo="other"), candidate(5, "old text", 0, 4),
    ]
    result = pack_context(rows)
    assert [part.text for part in result.segments] == ["old text", "another file", "new text", "old text"]
    assert [part.retrieval_ranks for part in result.segments] == [(1, 5), (2,), (3,), (4,)]
    assert result.stats.file_count == 4
    assert result.context.count("### ") == 4


@pytest.mark.parametrize("mode", ["standard", "optimized"])
def test_overlap_conflict_and_repeated_point_validation(mode):
    source = "abcdefghi"
    first = candidate(1, source, 0, 6)
    contained = candidate(2, source, 1, 3)
    partial = candidate(3, source, 4, 9)
    for conflict in (replace(contained, text="XX"), replace(partial, text="XXghi")):
        with pytest.raises(AriError, match="Conflicting source provenance"):
            pack_context([first, conflict], mode=mode, token_budget=0)
    with pytest.raises(AriError, match="repeated point"):
        pack_context([first, replace(first, text="abcXYZ")], mode=mode)
    with pytest.raises(AriError, match="Invalid source provenance"):
        pack_context([replace(first, end_offset=first.end_offset + 1)], mode=mode)
    with pytest.raises(AriError, match="Invalid source provenance"):
        pack_context([replace(first, relative_path="../outside.py")], mode=mode)
    result = pack_context([first, replace(first, score=0.1)], mode=mode)
    assert [row.status for row in result.decisions] == ["accepted", "duplicate_point"]


def test_preserves_unicode_crlf_and_literal_fences_at_split_boundary():
    source = "\ufeffcafé 🧪\r\n````\r<|endoftext|>\n雪"
    boundary = source.index("\n")
    result = pack_context([candidate(1, source, boundary), candidate(2, source, 0, boundary)])
    segment, = result.segments
    assert segment.text == source
    assert (segment.start_offset, segment.end_offset, segment.start_line, segment.end_line) == (0, len(source), 1, 4)
    assert f"`````python\n{source}\n`````\n" in result.context
    assert result.stats.context_tokens == tokens(result.context)


@pytest.mark.parametrize("mode", ["standard", "optimized"])
def test_exact_budget_skip_and_empty_context(mode):
    small = candidate(2, "return 'café'\r\n", path="small.py")
    large = candidate(1, "value = f'{identifier}'\n" * 120)
    exact = pack_context([small], mode=mode).stats.context_tokens
    result = pack_context([large, small], mode=mode, token_budget=exact)
    assert [row.status for row in result.decisions] == ["over_budget", "accepted"]
    assert result.stats.context_tokens == tokens(result.context) == exact
    assert result.stats.budget_utilization == 1.0
    assert [part.text for part in result.segments] == [small.text]
    for budget in (0, 1, exact - 1):
        empty = pack_context([small], mode=mode, token_budget=budget)
        assert empty.context == "" and empty.segments == ()
        assert empty.stats.context_tokens == empty.stats.budget_utilization == 0


def test_rejected_merge_does_not_change_accepted_text_or_provenance():
    source = "x = 1\ny = 2\n" + "sentinel = 'example'\n" * 100
    initial = candidate(1, source, 0, 6)
    too_large = candidate(2, source, 3)
    adjacent = candidate(3, source, 6, 12)
    budget = pack_context([initial, adjacent], mode="standard").stats.context_tokens
    small_result = pack_context([initial, adjacent], token_budget=budget)
    result = pack_context([initial, too_large, adjacent], token_budget=budget)
    assert [row.status for row in result.decisions] == ["accepted", "over_budget", "accepted"]
    assert result.segments[0].text == source[:12]
    assert result.segments[0].retrieval_ranks == (1, 3)
    assert result.context == small_result.context


def test_optimized_does_not_refill_budget_freed_by_merging():
    source = "value = 1\n" * 40
    first = candidate(1, source, 0, 300)
    overlap = candidate(2, source, 100)
    extra = candidate(3, "return 0\n", path="extra.py")
    budget = pack_context([first, overlap], mode="standard").stats.context_tokens
    standard = pack_context([first, overlap, extra], mode="standard", token_budget=budget)
    optimized = pack_context([first, overlap, extra], token_budget=budget)
    hypothetical = pack_context([candidate(1, source), extra], mode="standard", token_budget=budget)

    assert optimized.decisions == standard.decisions
    assert optimized.decisions[-1].status == "over_budget"
    assert hypothetical.decisions[-1].status == "accepted"
    assert optimized.stats.context_tokens < standard.stats.context_tokens
    segment, = optimized.segments
    assert segment.text == source
    assert segment.retrieval_ranks == (1, 2)


def test_optimized_falls_back_if_merged_render_exceeds_budget(monkeypatch):
    source = "foo\nbar\n"
    rows = [candidate(1, source, 0, 4), candidate(2, source, 4)]
    standard = pack_context(rows, mode="standard")
    render = optimizer._render

    def more_expensive_merge(segments):
        context, ordered = render(segments)
        if any(len(segment.retrieval_ranks) > 1 for segment in segments):
            context += " more" * 100
        return context, ordered

    monkeypatch.setattr(optimizer, "_render", more_expensive_merge)
    optimized = pack_context(rows, token_budget=standard.stats.context_tokens)
    assert optimized.context == standard.context
    assert optimized.segments == standard.segments
    assert optimized.decisions == standard.decisions
    assert optimized.stats.assembly_fallback
    assert optimized.stats.context_tokens == standard.stats.context_tokens
    assert optimized.stats.same_selection_assembly_savings_tokens == 0


def test_empty_pool_and_invalid_options():
    assert pack_context([]).stats.candidate_count == 0
    for budget in (-1, 0.5, True):
        with pytest.raises(AriError, match="Token budget"):
            pack_context([], token_budget=budget)
    with pytest.raises(AriError, match="Unknown tiktoken encoding"):
        pack_context([], tokenizer="unknown")
