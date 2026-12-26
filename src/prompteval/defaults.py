"""The models prompteval uses when you name none, in one place.

OpenAI shuts down the previous defaults, gpt-4o-mini and gpt-4.1-mini, on
2027-01-14 (https://developers.openai.com/api/docs/deprecations, read
2026-12-26). Prices per 1M input / output tokens, from OpenAI's pricing page on
the same day:

- `DEFAULT_MODEL`, gpt-6-luna, $0.10 / $0.50: OpenAI's named replacement for
  both. Runs evals, and scores replies in `llm_judge`.
- `DEFAULT_STRONG_MODEL`, gpt-6.1-terra, $1.00 / $5.00: drafts in `bootstrap`
  and judges in `compare --pairwise`. A second model, so that by default nothing
  grades its own answers there.

Both are reasoning models. They think before answering unless told not to
(`reasoning_effort`, default "medium"), and they accept `temperature` and
`top_p` only with `reasoning_effort="none"`. They take the reply limit as
`max_completion_tokens`, and refuse the older `max_tokens`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_STRONG_MODEL = "gpt-6.1-terra"

#: OpenAI models that take `temperature` / `top_p` only with reasoning off, and
#: no `max_tokens` at all.
SAMPLING_NEEDS_NO_REASONING = frozenset({DEFAULT_MODEL, DEFAULT_STRONG_MODEL})
_SAMPLING = ("temperature", "top_p")


def sampling_settings(model: str, temperature: float | None) -> dict[str, Any]:
    """Request settings for prompteval's own calls (judges, the generator).

    None means the provider's default temperature, and sends nothing.
    """
    if temperature is None:
        return {}
    settings: dict[str, Any] = {"temperature": temperature}
    if model in SAMPLING_NEEDS_NO_REASONING:
        settings["reasoning_effort"] = "none"
    return settings


def rejected_settings(model: str, params: Mapping[str, Any]) -> str | None:
    """Why OpenAI would refuse these request settings, or None.

    The user's settings are never changed for them: a run has to send what their
    app sends. This only turns one failed call per example into one clear message
    before the first call.
    """
    if model not in SAMPLING_NEEDS_NO_REASONING:
        return None
    if params.get("max_tokens") is not None:
        return f"{model} does not accept max_tokens. Name it max_completion_tokens instead."
    if params.get("reasoning_effort") == "none":
        return None
    used = [name for name in _SAMPLING if params.get(name) is not None]
    if not used:
        return None
    return (
        f"{model} accepts {' and '.join(used)} only with reasoning off. Add "
        f"--param reasoning_effort=none (or 'reasoning_effort': 'none' in the eval's params), "
        f"or remove {' and '.join(used)}."
    )
