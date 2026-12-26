"""Eval class, default runner, and the per-example loop.

User journey through this module:

  1. User writes `eval = Eval(name=..., dataset=..., scorers=[...], model=...)`
     in `evals/eval.py`.
  2. CLI runs `prompteval run --prompt prompts/v1.txt --tag baseline`.
  3. CLI imports user's eval.py, finds the Eval instance, and calls
     `run_eval(eval, prompt_path=..., tag=...)`.
  4. `run_eval` loads the dataset, iterates examples, calls the runner
     (default = one OpenAI chat completion per example), runs each scorer
     with signature-aware dispatch, records cost + latency per example,
     and returns a RunResult.
  5. `prompteval.eval.persistence.save_run` writes the RunResult to
     `.prompteval/runs/<tag>.json`.

## v1.1 extensibility seam

`Eval` already accepts an internal `runner: Runner | None = None`. v1 doesn't
expose this to the README path — the default runner is always used. v1.1 will
flip the visibility so users can pass `runner=my_crewai_func` for multi-agent
evals. The wire shape is `Runner = Callable[[Example, str, str, ClientLike], RunResult]`
and `RunResult.usages: list[Usage]` is a list from day 1 so multi-call runners
don't force a shape change. See IMPLEMENTATION_PLAN.md.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from openai import OpenAI

from prompteval.cost import (
    CostBreakdown,
    ModelPricing,
    UnknownModelError,
    Usage,
    compute_cost,
    resolve_pricing,
)
from prompteval.defaults import DEFAULT_MODEL, rejected_settings
from prompteval.eval.judge import JUDGE_CALLS, JudgeCall
from prompteval.eval.scorer import ScorerResult, is_scorer, scorer_params
from prompteval.providers.claude_code import CLAUDE_CODE, ClaudeCodeClient

# ---------------------------------------------------------------------------
# Data shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Example:
    """One row from `dataset.jsonl`. The runner sees this; scorers see
    its fields via signature-aware dispatch."""

    id: str
    input: str
    expected: dict[str, Any] = field(default_factory=dict)
    # Values for `{name}` placeholders in the prompt, besides `{input}` (#10).
    vars: dict[str, Any] = field(default_factory=dict)
    # "real" (imported from logs, #21) or "synthetic" (drafted by AI, #20);
    # None when the dataset doesn't say. Reports count synthetic examples.
    source: str | None = None


@dataclass(frozen=True)
class RunnerResult:
    """What a runner returns per example.

    `usages` is a list from day 1 (even though v1's default runner always
    returns exactly one) so v1.1's multi-call runners don't force a shape
    change. v1.1 may also tag each usage with its own model — that's a
    breaking change to handle then, not now.
    """

    output: str
    usages: list[Usage]
    # A cost the provider reported itself (Claude Code does), used instead of
    # a token-based estimate when present.
    cost_usd: float | None = None


@dataclass(frozen=True)
class ScoreOutcome:
    """One scorer's result for one example."""

    name: str
    score: float
    reasoning: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ExampleResult:
    """Full outcome of running one example end-to-end."""

    id: str
    input: str
    expected: dict[str, Any]
    output: str
    scores: list[ScoreOutcome]
    cost: CostBreakdown
    latency_s: float
    error: str | None = None
    # What the LLM-judge calls cost while scoring this example (#15): kept
    # apart from `cost`, which is the prompt under test. None = a judge model
    # with no known price.
    judge_cost: float | None = 0.0
    # Copied from the dataset row ("real" / "synthetic" / None), see Example.
    source: str | None = None


@dataclass(frozen=True)
class RunResult:
    """Aggregate result of running an Eval against one prompt + dataset."""

    tag: str
    eval_name: str
    model: str
    prompt_path: str
    prompt_text: str  # snapshotted — compare report shows what was actually run
    started_at: str
    finished_at: str
    examples: list[ExampleResult]
    # sha256 of the dataset file, so `compare` can tell whether two runs saw
    # the same examples (#7). None for runs saved before it was recorded.
    dataset_sha256: str | None = None
    # Where the run went and how it was priced (#8); None for older runs.
    base_url: str | None = None
    price_source: str | None = None
    params: dict[str, Any] = field(default_factory=dict)  # request settings used (#10)
    repeats: int = 1  # answers per example (#14); scores are their mean
    criteria: str | None = None  # the eval's criteria file reference (#24)

    @property
    def total_cost(self) -> float:
        return sum(e.cost.total_cost for e in self.examples if e.error is None)

    @property
    def priced(self) -> bool:
        """False for a run made with --unpriced: its costs are not real (#17)."""
        return self.price_source != "unpriced"

    @property
    def total_judge_cost(self) -> float | None:
        """Cost of the LLM-judge calls; None if any judge model had no price."""
        costs = [e.judge_cost for e in self.examples]
        return None if any(c is None for c in costs) else sum(c or 0.0 for c in costs)

    @property
    def avg_latency_s(self) -> float:
        valid = [e.latency_s for e in self.examples if e.error is None]
        return sum(valid) / len(valid) if valid else 0.0

    @property
    def scorer_means(self) -> dict[str, float]:
        """Mean score per scorer, across examples that didn't error."""
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for ex in self.examples:
            if ex.error is not None:
                continue
            for s in ex.scores:
                sums[s.name] = sums.get(s.name, 0.0) + s.score
                counts[s.name] = counts.get(s.name, 0) + 1
        return {name: sums[name] / counts[name] for name in sums if counts[name] > 0}


class Runner(Protocol):
    """Per-example runner. Default is single-OpenAI-call; v1.1 will allow
    user-provided runners for multi-agent / multi-step pipelines."""

    def __call__(
        self,
        example: Example,
        prompt_text: str,
        model: str,
        client: Any,
    ) -> RunnerResult: ...


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Eval:
    """An eval definition. Users write one of these in `evals/eval.py`.

    `runner` exists today as the v1.1 extensibility seam — v1 always uses
    the default single-OpenAI-call runner. Don't pass it explicitly until
    v1.1 documents the contract.
    """

    name: str
    dataset: str | Path
    scorers: list[Callable[..., float | ScorerResult]]
    model: str = DEFAULT_MODEL
    runner: Runner | None = None
    # Any OpenAI-compatible endpoint (#8): Groq, Together, OpenRouter, Fireworks,
    # a local Ollama or vLLM. None = OpenAI.
    base_url: str | None = None
    # Name of the environment variable holding that endpoint's key, e.g.
    # "GROQ_API_KEY". None = OPENAI_API_KEY (the openai client's default).
    api_key_env: str | None = None
    # Extra request settings sent with every call (#10), e.g.
    # {"temperature": 0, "max_tokens": 300, "response_format": {"type": "json_object"}}.
    params: dict[str, Any] = field(default_factory=dict)
    # Optional user-message template (#10), e.g. "Ticket from {customer}: {input}".
    # With it, the prompt file is the system message (its own {placeholders}
    # filled too) and this, filled, is the user message.
    user_template: str | None = None
    # Your judging rules for this task (#24): a name in `criteria/` (e.g.
    # "prompt-create-kundli" for criteria/prompt-create-kundli.md) or a path.
    # `compare --pairwise` judges against it. None = criteria/<name>.md if it
    # exists, else the built-in checklist.
    criteria: str | None = None

    def __post_init__(self) -> None:
        # No scorers is allowed: `compare --pairwise` judges the answers directly
        # (#19). Without either, compare reports quality as not evaluated.
        for s in self.scorers:
            if not is_scorer(s):
                raise TypeError(
                    f"Eval {self.name!r}: {getattr(s, '__name__', repr(s))!r} is not "
                    f"a @scorer-decorated function. Wrap it with @scorer first."
                )


# ---------------------------------------------------------------------------
# Default runner (single OpenAI chat completion per example)
# ---------------------------------------------------------------------------


_VAR = re.compile(r"(?<!\{)\{([A-Za-z_][A-Za-z0-9_]*)\}(?!\})")
_ESCAPED_VAR = re.compile(r"\{\{([A-Za-z_][A-Za-z0-9_]*)\}\}")


def prompt_variables(prompt_text: str) -> list[str]:
    """Names of the `{name}` placeholders in a prompt, in order of first use.

    Only `{identifier}` counts, so JSON in a prompt (`{"key": 1}`) is left
    alone. `{{name}}` is an escaped, literal `{name}`.
    """
    seen: dict[str, None] = {}
    for m in _VAR.finditer(prompt_text):
        seen.setdefault(m.group(1), None)
    return list(seen)


def fill_prompt(prompt_text: str, values: dict[str, Any]) -> str:
    """Replace each `{name}` with `values[name]`; `{{name}}` becomes `{name}`.

    Raises KeyError naming the first missing variable.
    """
    missing = [v for v in prompt_variables(prompt_text) if v not in values]
    if missing:
        raise KeyError(
            f"prompt variable {missing[0]!r} has no value: add it to this example's "
            f"'vars' (available: {', '.join(sorted(values)) or 'none'})"
        )
    filled = _VAR.sub(lambda m: str(values[m.group(1)]), prompt_text)
    return _ESCAPED_VAR.sub(lambda m: "{" + m.group(1) + "}", filled)


def build_messages(
    prompt_text: str, example: Example, user_template: str | None = None
) -> list[dict[str, str]]:
    """The messages for one example.

    - With a `user_template`: the prompt (placeholders filled) is the system
      message and the filled template the user message.
    - A prompt with `{placeholders}` and no user template is filled from
      `input` and the example's `vars`, and sent as the user message.
    - A plain prompt is the system message and the example's input the user
      message.
    """
    values: dict[str, Any] = {"input": example.input, **example.vars}
    if user_template is not None:
        return [
            {"role": "system", "content": fill_prompt(prompt_text, values)},
            {"role": "user", "content": fill_prompt(user_template, values)},
        ]
    if prompt_variables(prompt_text):
        return [{"role": "user", "content": fill_prompt(prompt_text, values)}]
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": example.input},
    ]


def default_runner(
    example: Example,
    prompt_text: str,
    model: str,
    client: Any,
    params: dict[str, Any] | None = None,
    user_template: str | None = None,
) -> RunnerResult:
    """One chat completion per example (see `build_messages` for the shape).

    Returns the response text + a single Usage. Cached/reasoning token counts
    are pulled from `prompt_tokens_details` / `completion_tokens_details` when
    present — gracefully zero when not.
    """
    response = client.chat.completions.create(
        model=model,
        messages=build_messages(prompt_text, example, user_template),
        **(params or {}),
    )

    output = response.choices[0].message.content or ""
    usage_obj = response.usage

    cached = 0
    reasoning = 0
    if usage_obj is not None:
        prompt_details = getattr(usage_obj, "prompt_tokens_details", None)
        if prompt_details is not None:
            cached = getattr(prompt_details, "cached_tokens", 0) or 0
        completion_details = getattr(usage_obj, "completion_tokens_details", None)
        if completion_details is not None:
            reasoning = getattr(completion_details, "reasoning_tokens", 0) or 0

    usage = Usage(
        prompt_tokens=usage_obj.prompt_tokens if usage_obj else 0,
        completion_tokens=usage_obj.completion_tokens if usage_obj else 0,
        cached_tokens=cached,
        reasoning_tokens=reasoning,
    )

    reported = getattr(response, "reported_cost_usd", None)
    return RunnerResult(
        output=output,
        usages=[usage],
        cost_usd=float(reported) if isinstance(reported, (int, float)) else None,
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_eval(
    eval_def: Eval,
    prompt_path: str | Path,
    tag: str,
    *,
    model: str | None = None,
    client: Any = None,
    progress: Callable[[int, int, str, float, str | None], None] | None = None,
    prices: Mapping[str, ModelPricing] | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    params: dict[str, Any] | None = None,
    concurrency: int = 1,
    repeats: int = 1,
    unpriced: bool = False,
) -> RunResult:
    """Execute `eval_def` against the prompt at `prompt_path`.

    Per-example errors are recorded in `ExampleResult.error` (not raised) —
    one bad example shouldn't waste 19 good ones. The aggregate properties
    (`total_cost`, `avg_latency_s`, `scorer_means`) skip errored examples.

    `model` overrides `eval_def.model` if provided — useful for "same prompt,
    different model" comparisons. Future v0.2 multi-provider work will lean
    on this hook too.

    `prices` adds or overrides model prices (user `prices.yaml` / `--price`),
    and `base_url` / `api_key_env` override the Eval's endpoint (#8).

    `unpriced` runs a model that has no known price (#17): tokens are recorded,
    every cost is 0 and the run is marked `price_source="unpriced"`, so
    `compare` and the gates report cost as not evaluated instead of $0.

    `repeats` answers each example that many times (#14): each scorer's score
    is the mean over the answers, cost and latency are per call (the mean),
    the judge cost is what all of them cost, and the first answer is kept as
    the output. Any failed answer fails the example.

    `concurrency` runs that many examples at once (threads); results keep
    dataset order. Rate limits and 5xx responses are retried with backoff by
    the openai client (`max_retries`), honouring Retry-After.

    `progress` is called once per example with `(index, total, example_id,
    latency_s, error)`. Pass a Click `echo`-flavored callback to render
    progress, or None for silent runs (tests use None).
    """
    prompt_text = Path(prompt_path).read_text()
    effective_model = model or eval_def.model
    # Fail before the first (paid) call when the model can't be priced (#5).
    effective_base_url = base_url or eval_def.base_url
    try:
        pricing = resolve_pricing(effective_model, prices, effective_base_url)
    except UnknownModelError:
        if effective_base_url == CLAUDE_CODE:
            # Claude Code reports each call's cost itself, so no price table is needed.
            pricing = REPORTED(effective_model)
        elif not unpriced:
            raise
        else:
            pricing = UNPRICED(effective_model)
    if effective_base_url == CLAUDE_CODE:
        pricing = REPORTED(effective_model)
    examples = _load_dataset(Path(eval_def.dataset))
    effective_params = {**eval_def.params, **(params or {})}
    if effective_base_url is None and eval_def.runner is None:
        problem = rejected_settings(effective_model, effective_params)
        if problem:
            raise ValueError(problem)
    runner: Runner = eval_def.runner or functools.partial(
        default_runner, params=effective_params, user_template=eval_def.user_template
    )
    eff_client = (
        client
        if client is not None
        else _make_client(effective_base_url, api_key_env or eval_def.api_key_env)
    )

    started_at = _now_iso()

    def run_one(example: Example) -> ExampleResult:
        t0 = time.perf_counter()
        error: str | None = None
        output = ""
        judge_cost: float | None = 0.0
        scores: list[ScoreOutcome] = []
        cost: CostBreakdown
        latency_s: float | None = None
        try:
            attempts = max(1, repeats)
            call_time = 0.0
            usages: list[Usage] = []
            per_attempt: list[list[ScoreOutcome]] = []
            judge_calls: list[JudgeCall] = []
            reported: list[float | None] = []
            for attempt in range(attempts):
                t_call = time.perf_counter()
                runner_result = runner(example, prompt_text, effective_model, eff_client)
                # Latency is the model call(s) only, never scoring or judge time (#6).
                call_time += time.perf_counter() - t_call
                if attempt == 0:
                    output = runner_result.output
                usages.extend(runner_result.usages)
                reported.append(runner_result.cost_usd)
                token = JUDGE_CALLS.set(judge_calls)
                try:
                    per_attempt.append(
                        [
                            _call_scorer(s, example, runner_result.output, prompt_text)
                            for s in eval_def.scorers
                        ]
                    )
                finally:
                    JUDGE_CALLS.reset(token)
            latency_s = call_time / attempts

            # v1: one model per eval, so we can sum usages into one Usage and price once.
            # v1.1 (multi-model runners) will need per-call pricing — different shape.
            if pricing.provider == "reported" and all(c is not None for c in reported):
                cost = _per_call(
                    _reported_cost(
                        effective_model, _sum_usages(usages), sum(c or 0.0 for c in reported)
                    ),
                    attempts,
                )
            else:
                cost = _per_call(
                    compute_cost(effective_model, _sum_usages(usages), pricing), attempts
                )
            scores = _mean_scores(per_attempt)
            judge_cost = _judge_cost(judge_calls, prices)
        except Exception as err:
            error = f"{type(err).__name__}: {err}"
            # A zero-cost breakdown so aggregations needn't special-case None.
            # Built directly: the error path must never raise itself (#5).
            cost = _zero_cost(effective_model)

        if latency_s is None:  # the runner itself failed: time until the failure
            latency_s = time.perf_counter() - t0
        return ExampleResult(
            id=example.id,
            input=example.input,
            expected=example.expected,
            output=output,
            scores=scores,
            cost=cost,
            latency_s=latency_s,
            error=error,
            judge_cost=judge_cost,
            source=example.source,
        )

    # Several examples at once (#13); results stay in dataset order whatever
    # order they finish in, so saved runs are deterministic.
    slots: list[ExampleResult | None] = [None] * len(examples)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = {pool.submit(run_one, ex): idx for idx, ex in enumerate(examples)}
        for future in as_completed(futures):
            idx = futures[future]
            result = future.result()
            slots[idx] = result
            done += 1
            if progress is not None:
                progress(done, len(examples), result.id, result.latency_s, result.error)
    results = [r for r in slots if r is not None]

    finished_at = _now_iso()

    return RunResult(
        tag=tag,
        eval_name=eval_def.name,
        model=effective_model,
        prompt_path=str(prompt_path),
        prompt_text=prompt_text,
        started_at=started_at,
        finished_at=finished_at,
        examples=results,
        dataset_sha256=hashlib.sha256(Path(eval_def.dataset).read_bytes()).hexdigest(),
        base_url=effective_base_url,
        params=effective_params,
        repeats=max(1, repeats),
        criteria=eval_def.criteria,
        price_source=(
            "reported by Claude Code (API list prices)"
            if pricing.provider == "reported"
            else "unpriced"
            if pricing.provider == "unpriced"
            else f"user-supplied ({pricing.notes or 'custom'})"
            if prices and effective_model in prices
            else pricing.notes
            if (pricing.notes or "").startswith("catalog")
            else f"built-in (checked {pricing.pricing_checked_at})"
        ),
    )


def _make_client(base_url: str | None, api_key_env: str | None) -> Any:
    """An OpenAI client for OpenAI or any OpenAI-compatible endpoint, or the local
    Claude Code CLI for `--base-url claude-code`."""
    if base_url == CLAUDE_CODE:
        return ClaudeCodeClient()
    if api_key_env:
        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"Environment variable {api_key_env} is not set (the API key).")
        return OpenAI(base_url=base_url, api_key=key, max_retries=_MAX_RETRIES)
    if base_url and not os.environ.get("OPENAI_API_KEY"):
        # Local servers such as Ollama need no key, but the client insists on one.
        return OpenAI(base_url=base_url, api_key="not-needed", max_retries=_MAX_RETRIES)
    return OpenAI(base_url=base_url, max_retries=_MAX_RETRIES)


#: Retries on 429 / 5xx / connection errors, with the client's exponential
#: backoff (it honours Retry-After). More than the default 2, because running
#: several examples at once makes rate limits likely (#13).
_MAX_RETRIES = 5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _call_scorer(
    s: Callable[..., float | ScorerResult],
    example: Example,
    output: str,
    prompt: str = "",
) -> ScoreOutcome:
    """Invoke `s` with the subset of (input, output, expected, prompt) it declares."""
    available: dict[str, Any] = {
        "input": example.input,
        "output": output,
        "expected": example.expected,
    }
    if "prompt" in scorer_params(s):
        # The system prompt as the model saw it, placeholders filled when they can be.
        try:
            available["prompt"] = fill_prompt(prompt, {**example.vars, "input": example.input})
        except (KeyError, ValueError):
            available["prompt"] = prompt
    declared = scorer_params(s)
    kwargs = {k: v for k, v in available.items() if k in declared}

    raw = s(**kwargs)

    if isinstance(raw, ScorerResult):
        return ScoreOutcome(
            name=s.__name__,
            score=raw.score,
            reasoning=raw.reasoning,
            metadata=raw.metadata,
        )
    # Bare float / int path. Validate range to fail loud on miscalibrated scorers.
    score = float(raw)
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Scorer {s.__name__!r} returned {score}, expected a value in [0, 1].")
    return ScoreOutcome(name=s.__name__, score=score)


def _load_dataset(path: Path) -> list[Example]:
    """Load + validate a JSONL dataset.

    Each line must parse to `{id: str, input: str, expected?: dict}`. Missing
    `expected` defaults to {}. Malformed rows raise ValueError with the
    1-based line number — fail loud rather than silently skipping rows.
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    examples: list[Example] = []
    ids: set[str] = set()
    with path.open() as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({err})") from err
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected an object, got {type(obj).__name__}")
            if "vars" in obj and not isinstance(obj["vars"], dict):
                raise ValueError(f"{path}:{lineno}: 'vars' must be an object")
            for required in ("id", "input"):
                if required not in obj:
                    raise ValueError(f"{path}:{lineno}: missing required field {required!r}")
            example_id = str(obj["id"])
            if example_id in ids:
                raise ValueError(f"{path}:{lineno}: duplicate id {example_id!r}")
            ids.add(example_id)
            examples.append(
                Example(
                    id=example_id,
                    input=str(obj["input"]),
                    expected=obj.get("expected", {}) or {},
                    vars=obj.get("vars", {}) or {},
                    source=str(obj["source"]) if obj.get("source") else None,
                )
            )
    if not examples:
        raise ValueError(f"{path}: dataset is empty — at least one example required")
    return examples


def _sum_usages(usages: list[Usage]) -> Usage:
    """Aggregate multiple Usage records into one (v1 single-model assumption).

    v1.1 multi-model runners can't use this — they need per-call cost. For
    v1's single-model assumption, summing is equivalent and lets us call
    `compute_cost` once per example.
    """
    if len(usages) == 1:
        return usages[0]
    return Usage(
        prompt_tokens=sum(u.prompt_tokens for u in usages),
        completion_tokens=sum(u.completion_tokens for u in usages),
        cached_tokens=sum(u.cached_tokens for u in usages),
        reasoning_tokens=sum(u.reasoning_tokens for u in usages),
    )


def UNPRICED(model: str) -> ModelPricing:
    """A zero price for a model with no known price: tokens counted, cost unknown."""
    return ModelPricing(
        name=model,
        provider="unpriced",
        input_per_1m=0.0,
        cached_input_per_1m=0.0,
        output_per_1m=0.0,
        pricing_updated_at="n/a",
        notes="unpriced",
    )


def REPORTED(model: str) -> ModelPricing:  # reads as a constant
    """Marker pricing for providers that report each call's cost (Claude Code)."""
    return ModelPricing(
        name=model,
        provider="reported",
        input_per_1m=0.0,
        cached_input_per_1m=0.0,
        output_per_1m=0.0,
        pricing_updated_at="per call",
        notes="reported by the provider",
    )


def _reported_cost(model: str, usage: Usage, total: float) -> CostBreakdown:
    """Token counts with the provider's own total (no per-component split)."""
    return CostBreakdown(
        model=model,
        uncached_input_tokens=usage.prompt_tokens - usage.cached_tokens,
        cached_input_tokens=usage.cached_tokens,
        output_tokens=usage.completion_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        uncached_input_cost=total,
        cached_input_cost=0.0,
        output_cost=0.0,
        total_cost=total,
    )


def _per_call(total: CostBreakdown, calls: int) -> CostBreakdown:
    """A cost record for `calls` answers, expressed per answer."""
    if calls == 1:
        return total
    return CostBreakdown(
        model=total.model,
        uncached_input_tokens=round(total.uncached_input_tokens / calls),
        cached_input_tokens=round(total.cached_input_tokens / calls),
        output_tokens=round(total.output_tokens / calls),
        reasoning_tokens=round(total.reasoning_tokens / calls),
        uncached_input_cost=total.uncached_input_cost / calls,
        cached_input_cost=total.cached_input_cost / calls,
        output_cost=total.output_cost / calls,
        total_cost=total.total_cost / calls,
    )


def _mean_scores(per_attempt: list[list[ScoreOutcome]]) -> list[ScoreOutcome]:
    """Each scorer's mean over the answers; reasoning and metadata from the first."""
    if len(per_attempt) == 1:
        return per_attempt[0]
    first = per_attempt[0]
    return [
        ScoreOutcome(
            name=s.name,
            score=sum(a[i].score for a in per_attempt) / len(per_attempt),
            reasoning=s.reasoning,
            metadata=s.metadata,
        )
        for i, s in enumerate(first)
    ]


def _judge_cost(calls: list[JudgeCall], prices: Mapping[str, ModelPricing] | None) -> float | None:
    """Price the judge calls made for one example; None if a judge model is unpriced.
    A cost the provider reported (Claude Code) is used as is."""
    total = 0.0
    for model, prompt_tokens, completion_tokens, cached, reported_cost in calls:
        if reported_cost is not None:
            total += reported_cost
            continue
        try:
            pricing = resolve_pricing(model, prices)
        except UnknownModelError:
            return None
        usage = Usage(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cached_tokens=cached
        )
        total += compute_cost(model, usage, pricing).total_cost
    return total


def _zero_cost(model: str) -> CostBreakdown:
    """An all-zero cost record, for examples that errored."""
    return CostBreakdown(
        model=model,
        uncached_input_tokens=0,
        cached_input_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        uncached_input_cost=0.0,
        cached_input_cost=0.0,
        output_cost=0.0,
        total_cost=0.0,
    )


def _now_iso() -> str:
    """UTC ISO timestamp, second-precision. Stable for filename + persistence."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()
