"""The default models: alive, priced, and called with settings they accept."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prompteval import Eval, llm_judge, run_eval, scorer
from prompteval.bootstrap import DEFAULT_EVAL_MODEL, DEFAULT_GENERATOR
from prompteval.compare.pairwise import DEFAULT_JUDGES, judge_pairwise
from prompteval.cost import resolve_pricing
from prompteval.defaults import (
    DEFAULT_MODEL,
    DEFAULT_STRONG_MODEL,
    rejected_settings,
    sampling_settings,
)
from tests.test_pairwise import _judge, _run
from tests.test_runner import _mock_openai_client

#: OpenAI shuts these down by 2027-01-14 (deprecations page, read 2026-12-26).
SHUT_DOWN = {"gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano"}


@scorer
def ok(output: str) -> float:
    return 1.0


def _eval(tmp_path: Path, **kw: Any) -> tuple[Eval, Path]:
    ds = tmp_path / "d.jsonl"
    ds.write_text(json.dumps({"id": "e1", "input": "q"}) + "\n")
    prompt = tmp_path / "p.txt"
    prompt.write_text("sys")
    return Eval(name="e", dataset=ds, scorers=[ok], **kw), prompt


def test_no_default_is_a_model_openai_shuts_down() -> None:
    defaults = {DEFAULT_MODEL, DEFAULT_GENERATOR, DEFAULT_EVAL_MODEL, *DEFAULT_JUDGES}
    assert not defaults & SHUT_DOWN
    for model in defaults:
        assert resolve_pricing(model).output_per_1m > 0  # priced by the bundled catalog


def test_the_generator_and_the_first_judge_differ_from_the_eval_model() -> None:
    assert DEFAULT_GENERATOR != DEFAULT_EVAL_MODEL
    assert DEFAULT_JUDGES[0] != DEFAULT_MODEL and len(set(DEFAULT_JUDGES)) == 2


@pytest.mark.parametrize("model", [DEFAULT_MODEL, DEFAULT_STRONG_MODEL])
def test_our_own_calls_turn_reasoning_off_to_set_a_temperature(model: str) -> None:
    assert sampling_settings(model, 0) == {"temperature": 0, "reasoning_effort": "none"}
    assert sampling_settings(model, None) == {}


def test_other_models_get_the_temperature_alone() -> None:
    assert sampling_settings("llama-3.3-70b-versatile", 0) == {"temperature": 0}


def test_both_judges_send_settings_their_default_model_accepts() -> None:
    client = _mock_openai_client()
    client.chat.completions.create.return_value.choices[0].message.content = "0.8"
    assert llm_judge("rubric", "text", client=client) == 0.8
    sent = client.chat.completions.create.call_args.kwargs
    assert (sent["model"], sent["reasoning_effort"]) == (DEFAULT_MODEL, "none")

    judge = _judge("quality")
    judge_pairwise(_run("v1", ["bad"]), _run("v2", ["GOOD"]), client=judge)
    calls = [c.kwargs for c in judge.chat.completions.create.call_args_list]
    assert {(k["model"], k["temperature"], k["reasoning_effort"]) for k in calls} == {
        (DEFAULT_STRONG_MODEL, 0, "none")
    }


def test_a_temperature_openai_would_refuse_stops_the_run_before_any_call(tmp_path: Path) -> None:
    eval_def, prompt = _eval(tmp_path)
    client = _mock_openai_client()
    with pytest.raises(ValueError, match="--param reasoning_effort=none"):
        run_eval(eval_def, prompt, "t", client=client, params={"temperature": 0})
    client.chat.completions.create.assert_not_called()

    both = {"temperature": 0, "reasoning_effort": "none"}
    assert run_eval(eval_def, prompt, "t", client=client, params=both).params == both


def test_settings_are_left_alone_for_other_models_and_endpoints(tmp_path: Path) -> None:
    assert rejected_settings("gpt-4o", {"temperature": 0}) is None
    assert rejected_settings(DEFAULT_MODEL, {"max_completion_tokens": 9}) is None
    # The older name of the same limit is refused, whatever the reasoning effort.
    for effort in ({}, {"reasoning_effort": "none"}):
        problem = rejected_settings(DEFAULT_MODEL, {"max_tokens": 9, **effort})
        assert problem is not None and "max_completion_tokens" in problem
    assert rejected_settings("gpt-4o", {"max_tokens": 9}) is None
    # Another endpoint may serve a model of the same name with other rules.
    eval_def, prompt = _eval(tmp_path, base_url="http://localhost:11434/v1")
    result = run_eval(
        eval_def,
        prompt,
        "t",
        client=_mock_openai_client(),
        params={"temperature": 0},
        unpriced=True,
    )
    assert result.params == {"temperature": 0}
