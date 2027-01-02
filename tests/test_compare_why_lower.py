"""#36: "Why B scored lower": saved scorer reasons for the examples B lost."""

from __future__ import annotations

from dataclasses import asdict, replace

from prompteval import CostBreakdown, ExampleResult, RunResult
from prompteval.compare import compute_comparison
from prompteval.compare.core import WHY_LOWER_CAP, render_markdown, render_text
from prompteval.eval.runner import ScoreOutcome


def _cost() -> CostBreakdown:
    return CostBreakdown(
        model="gpt-4o-mini",
        uncached_input_tokens=10,
        cached_input_tokens=0,
        output_tokens=5,
        reasoning_tokens=0,
        uncached_input_cost=0.005,
        cached_input_cost=0.0,
        output_cost=0.005,
        total_cost=0.01,
    )


def _ex(id_: str, score: float, reasoning: str | None) -> ExampleResult:
    return ExampleResult(
        id=id_,
        input=f"in-{id_}",
        expected={},
        output=f"out-{id_}",
        scores=[ScoreOutcome(name="acc", score=score, reasoning=reasoning)],
        cost=_cost(),
        latency_s=1.0,
        error=None,
    )


def _run(tag: str, rows: list[tuple[str, float, str | None]]) -> RunResult:
    return RunResult(
        tag=tag,
        eval_name="t",
        model="gpt-4o-mini",
        prompt_path="prompts/p.txt",
        prompt_text="be helpful",
        started_at="2026-06-26T00:00:00+00:00",
        finished_at="2026-06-26T00:00:01+00:00",
        examples=[_ex(*r) for r in rows],
    )


def _pair(n: int = 30, lost: int = 10) -> tuple[RunResult, RunResult]:
    """A scores 1.0 everywhere; B drops to 0.0 on the first `lost` examples."""
    a = _run("A", [(f"e{i:02d}", 1.0, f"a-why-{i}") for i in range(n)])
    b = _run(
        "B",
        [(f"e{i:02d}", 0.0 if i < lost else 1.0, f"b  why\n{i} é" if i < lost else None) for i in range(n)],
    )
    return a, b


def test_reasons_come_byte_for_byte_from_the_saved_results_by_id() -> None:
    a, b = _pair(n=30, lost=3)
    # Shuffle B so positions differ from A: matching must be by id.
    b = replace(b, examples=list(reversed(b.examples)))
    report = compute_comparison(a, b)
    [w] = report.why_lower
    assert w.metric == "acc" and w.status == "regressed"
    assert [e.id for e in w.examples] == ["e00", "e01", "e02"]
    for e in w.examples:
        i = int(e.id[1:])
        assert e.reasoning_b == f"b  why\n{i} é"
        assert e.reasoning_a == f"a-why-{i}"
        assert (e.score_a, e.score_b) == (1.0, 0.0)


def test_worst_first_and_capped_with_a_count_of_the_rest() -> None:
    a = _run("A", [(f"e{i:02d}", 1.0, None) for i in range(30)])
    # Drops of 0.2 .. 1.0, plus e20.. with a drop of exactly 1.0 ties by id.
    scores_b = {f"e{i:02d}": 1.0 for i in range(30)}
    for i in range(8):
        scores_b[f"e{i:02d}"] = 0.9 - 0.1 * i if i else 0.0
    b = _run("B", [(k, v, None) for k, v in scores_b.items()])
    [w] = compute_comparison(a, b).why_lower
    drops = [e.score_a - e.score_b for e in w.examples]
    assert len(w.examples) == WHY_LOWER_CAP == 5
    assert drops == sorted(drops, reverse=True)
    assert w.examples[0].id == "e00"
    assert w.more == 3


def test_missing_reasoning_says_no_reason_recorded() -> None:
    a = _run("A", [(f"e{i:02d}", 1.0, None) for i in range(30)])
    b = _run("B", [(f"e{i:02d}", 0.0 if i < 2 else 1.0, None) for i in range(30)])
    report = compute_comparison(a, b)
    assert all(e.reasoning_b is None for e in report.why_lower[0].examples)
    assert "no reason recorded" in render_text(report)
    assert "no reason recorded" in render_markdown(report)


def test_section_is_omitted_when_quality_holds() -> None:
    a = _run("A", [(f"e{i:02d}", 1.0, "fine") for i in range(30)])
    b = _run("B", [(f"e{i:02d}", 1.0, "fine") for i in range(30)])
    report = compute_comparison(a, b)
    assert report.why_lower == ()
    assert "scored lower" not in render_text(report)
    assert "scored lower" not in render_markdown(report)


def test_text_and_markdown_show_scores_and_both_reasons() -> None:
    a, b = _pair(n=30, lost=12)
    report = compute_comparison(a, b)
    text = render_text(report)
    assert "Why B scored lower" in text
    assert "e00: 1.00 -> 0.00: B: b  why\n0 é | A: a-why-0" in text
    assert "+7 more" in text
    md = render_markdown(report)
    assert "**Why B scored lower**" in md and "+7 more" in md


def test_verdicts_do_not_depend_on_the_reasons() -> None:
    a, b = _pair()
    with_reasons = compute_comparison(a, b)
    bare_a = replace(a, examples=[replace(e, scores=[replace(e.scores[0], reasoning=None)]) for e in a.examples])
    bare_b = replace(b, examples=[replace(e, scores=[replace(e.scores[0], reasoning=None)]) for e in b.examples])
    bare = compute_comparison(bare_a, bare_b)
    assert with_reasons.quality_verdict == bare.quality_verdict
    assert with_reasons.recommendation == bare.recommendation
    assert [d.status for d in with_reasons.scorer_deltas] == [d.status for d in bare.scorer_deltas]


def test_report_is_json_serialisable() -> None:
    import json

    a, b = _pair()
    data = json.loads(json.dumps(asdict(compute_comparison(a, b))))
    assert data["why_lower"][0]["examples"][0]["id"] == "e00"
