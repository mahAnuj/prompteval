"""Check our prices against the providers' own pricing pages.

The catalog comes from LiteLLM and OpenRouter, which are maintained by hand and
can be wrong or late. OpenAI and Anthropic publish their price pages as Markdown,
so the models people use most can be compared with the source itself.

A check date is only ever written for a price that was found on the provider's
page and matched it (`stamp_catalog`, `stamp_table`). A model that is not on the
page keeps the date it had.

The weekly refresh runs this through `scripts/check_prices.py`. Nothing in the
CLI fetches these pages.
"""

from __future__ import annotations

import re
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import yaml

#: input, cached input (None when the page gives none), output; USD per 1M tokens.
Price = tuple[float, float | None, float]

#: A page that yields fewer models than this has changed shape: fail, don't guess.
MIN_MODELS = 10

_MODEL_NAME = re.compile(r"[a-z0-9][a-z0-9.\-]*")
_MONEY = re.compile(r"\$\s*([0-9]+(?:\.[0-9]+)?)")


@dataclass(frozen=True)
class ProviderPage:
    provider: str  # the catalog's provider name
    url: str  # the page a person opens
    markdown_url: str  # the same page, as fetched
    parse: Callable[[str], dict[str, Price]]


@dataclass(frozen=True)
class PageCheck:
    """What one page said about our prices."""

    url: str
    matched: list[str] = field(default_factory=list)
    wrong: list[tuple[str, Price, Price]] = field(default_factory=list)  # model, ours, theirs
    missing: list[str] = field(default_factory=list)  # on the page, not in the catalog


# ---------------------------------------------------------------------------
# Reading the pages
# ---------------------------------------------------------------------------


def _section(markdown: str, heading: str) -> str:
    """The text under `heading` (matched as a whole line), up to the next heading."""
    lines = markdown.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == heading)
    except StopIteration:
        raise ValueError(f"no {heading!r} section: the page has changed") from None
    out = []
    for line in lines[start + 1 :]:
        if line.startswith("#"):
            break
        out.append(line)
    return "\n".join(out)


def _rows(section: str) -> list[dict[str, str]]:
    """Every table row in `section`, as {column title: cell}."""
    rows: list[dict[str, str]] = []
    header: list[str] | None = None
    for line in section.splitlines():
        if not line.lstrip().startswith("|"):
            header = None  # a table ends at the first line that isn't one of its rows
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        elif not all(re.fullmatch(r":?-+:?", c) for c in cells):
            rows.append(dict(zip(header, cells, strict=False)))
    return rows


def _money(cell: str | None) -> float | None:
    found = _MONEY.search(cell or "")
    return float(found.group(1)) if found else None


def _collect(
    rows: list[dict[str, str]],
    name: Callable[[str], str],
    columns: list[tuple[str, str, str]],
) -> dict[str, Price]:
    """{model: price}. `columns` are the (input, cached, output) titles to look for.

    The first row wins when a model has several (a second one is the rate for
    longer prompts, which the catalog does not model).
    """
    prices: dict[str, Price] = {}
    for row in rows:
        titles = next((c for c in columns if c[0] in row and c[2] in row), None)
        model = name(row.get("Model", ""))
        if titles is None or model in prices or not _MODEL_NAME.fullmatch(model):
            continue
        inp, cached, out = (_money(row.get(t)) for t in titles)
        if inp is not None and out is not None:
            prices[model] = (inp, cached, out)
    if len(prices) < MIN_MODELS:
        raise ValueError(f"only {len(prices)} prices found: the page has changed")
    return prices


def parse_openai(markdown: str) -> dict[str, Price]:
    """OpenAI's Standard rates for prompts of normal length.

    Only that section: the page repeats the same models under Fast, Batch and
    Fine-tuning at other rates.
    """
    return _collect(
        _rows(_section(markdown, "### Standard pricing data")),
        lambda cell: cell.split("(")[0].strip(),
        [
            ("Short context input", "Short context cached input", "Short context output"),
            ("Input", "Cached input", "Output"),
        ],
    )


def parse_anthropic(markdown: str) -> dict[str, Price]:
    """Anthropic's table, with "Claude Opus 5.6" as the API's `claude-opus-5-6`."""
    return _collect(
        _rows(_section(markdown, "## Model pricing")),
        lambda cell: re.sub(r"[ .]+", "-", cell.split("(")[0].strip().lower()),
        [("Base input tokens", "Cache hits and refreshes", "Output tokens")],
    )


PAGES = (
    ProviderPage(
        "openai",
        "https://developers.openai.com/api/docs/pricing",
        "https://developers.openai.com/api/docs/pricing.md",
        parse_openai,
    ),
    ProviderPage(
        "anthropic",
        "https://platform.claude.com/docs/en/about-claude/pricing",
        "https://platform.claude.com/docs/en/about-claude/pricing.md",
        parse_anthropic,
    ),
)


def fetch_page(page: ProviderPage, timeout: float = 30.0) -> dict[str, Price]:
    req = urllib.request.Request(
        page.markdown_url, headers={"User-Agent": "prompteval-price-catalog"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return page.parse(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Comparing and stamping
# ---------------------------------------------------------------------------


def _same(ours: Price, theirs: Price) -> bool:
    return all(
        b is None or (a is not None and abs(a - b) < 1e-9)
        for a, b in zip(ours, theirs, strict=True)
    )


def check_catalog(
    raw: Mapping[str, Any], page: ProviderPage, prices: dict[str, Price]
) -> PageCheck:
    """Compare the catalog's own-name entries for this provider with its page."""
    result = PageCheck(url=page.url)
    for model, theirs in prices.items():
        entry = raw["models"].get(model)
        if entry is None or entry[3] != page.provider:
            result.missing.append(model)
            continue
        ours: Price = (float(entry[0]), float(entry[1]), float(entry[2]))
        if _same(ours, theirs):
            result.matched.append(model)
        else:
            result.wrong.append((model, ours, theirs))
    return result


def stamp_catalog(raw: dict[str, Any], checks: list[PageCheck], today: str) -> dict[str, Any]:
    """Record, in the catalog, which prices were found on a provider's page today."""
    return {
        **raw,
        "checked": [
            {"url": c.url, "date": today, "models": sorted(c.matched)} for c in checks if c.matched
        ],
    }


def stamp_table(
    yaml_text: str, pages: Mapping[str, Mapping[str, Price]], today: str
) -> tuple[str, list[tuple[str, Price, Price]]]:
    """`pricing.yaml` checked against {page url: its prices}: (new text, wrong prices).

    Edits the text, so comments and layout stay. An entry is dated only when the
    page it cites was read and gives the same three numbers.
    """
    wrong: list[tuple[str, Price, Price]] = []
    for entry in yaml.safe_load(yaml_text)["models"]:
        theirs = pages.get(entry["source_url"], {}).get(entry["name"])
        if theirs is None:
            continue
        ours: Price = (
            float(entry["input_per_1m"]),
            float(entry["cached_input_per_1m"]),
            float(entry["output_per_1m"]),
        )
        if not _same(ours, theirs):
            wrong.append((entry["name"], ours, theirs))
            continue
        # From this entry's name line to its date line, never past the next entry.
        lines = rf"(?m)(^  - name: {re.escape(entry['name'])}\n(?:    .*\n)*?"
        yaml_text, edits = re.subn(
            lines + r"    pricing_checked_at: ).*$", rf'\g<1>"{today}"', yaml_text
        )
        if edits != 1:
            raise ValueError(f"pricing.yaml: no pricing_checked_at line for {entry['name']}")
    return yaml_text, wrong
