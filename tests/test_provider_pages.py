"""Prices checked against the providers' own pages. The pages are saved copies: no network."""

from __future__ import annotations

import importlib.util
import json
import shutil
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from prompteval import cli
from prompteval.cost import PRICING, catalog, provider_pages
from prompteval.cost.provider_pages import (
    PAGES,
    check_catalog,
    parse_anthropic,
    parse_openai,
    stamp_catalog,
    stamp_table,
)
from prompteval.defaults import DEFAULT_MODEL

FIXTURES = Path(__file__).parent / "fixtures"
OPENAI, ANTHROPIC = PAGES
OPENAI_MD = (FIXTURES / "openai-pricing.md").read_text()
ANTHROPIC_MD = (FIXTURES / "anthropic-pricing.md").read_text()
COST = Path(provider_pages.__file__).parent


def _script() -> ModuleType:
    path = Path(__file__).parent.parent / "scripts" / "check_prices.py"
    spec = importlib.util.spec_from_file_location("check_prices", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- reading the pages ---


def test_openai_standard_rates_not_fine_tuned_or_fast() -> None:
    prices = parse_openai(OPENAI_MD)
    # The page also lists gpt-4.1 at 3.00/0.75/12.00, under Fine-tuning.
    assert prices["gpt-4.1"] == (2.00, 0.50, 8.00)
    assert prices["gpt-4.1-mini"] == (0.40, 0.10, 1.60)
    assert "3.00" in OPENAI_MD and "Fine-tuning" in OPENAI_MD


def test_anthropic_names_become_api_names() -> None:
    prices = parse_anthropic(ANTHROPIC_MD)
    assert all(name.startswith("claude-") and " " not in name for name in prices)
    assert "claude-haiku-4-5" in prices


@pytest.mark.parametrize(
    ("parse", "page"),
    [
        (parse_openai, OPENAI_MD.replace("### Standard pricing data", "### Prices")),
        (parse_openai, OPENAI_MD.replace("$", "USD ")),
        (parse_openai, "<html>moved</html>"),
        (parse_anthropic, ANTHROPIC_MD.replace("Base input tokens", "Input")),
    ],
)
def test_a_changed_page_is_an_error_not_a_guess(parse: Any, page: str) -> None:
    with pytest.raises(ValueError, match="the page has changed"):
        parse(page)


# --- the bundled data ---


def test_bundled_catalog_was_checked_against_both_pages() -> None:
    raw = json.loads((COST / "catalog.json").read_text())
    assert {page["url"] for page in raw["checked"]} == {OPENAI.url, ANTHROPIC.url}
    for page in raw["checked"]:
        date.fromisoformat(page["date"])
        assert set(page["models"]) <= set(raw["models"])


def test_bundled_catalog_has_one_model_per_line() -> None:
    text = (COST / "catalog.json").read_text()
    raw = json.loads(text)
    assert catalog.dump_catalog(raw) == text
    assert len(text.splitlines()) > len(raw["models"])


# --- dates move only for a price that was found and matched ---


def _raw() -> dict[str, Any]:
    models = {
        name: [inp, cached if cached is not None else inp, out, "openai"]
        for name, (inp, cached, out) in parse_openai(OPENAI_MD).items()
    }
    return {"schema": 1, "fetched_at": "2026-01-01", "models": models}


def test_only_matching_models_are_dated_in_the_catalog() -> None:
    raw = _raw()
    raw["models"]["gpt-4.1"][0] = 3.00
    del raw["models"]["gpt-4o"]
    raw["models"]["gpt-unlisted"] = [1.0, 0.1, 2.0, "openai"]
    check = check_catalog(raw, OPENAI, parse_openai(OPENAI_MD))
    assert [w[0] for w in check.wrong] == ["gpt-4.1"]
    assert check.missing == ["gpt-4o"]
    cat = catalog._parse(stamp_catalog(raw, [check], "2026-02-02"), "test")
    assert cat.checked["gpt-4o-mini"] == (OPENAI.url, "2026-02-02")
    assert not {"gpt-4.1", "gpt-4o", "gpt-unlisted"} & set(cat.checked)


def test_only_matching_entries_are_dated_in_the_table() -> None:
    text = (COST / "pricing.yaml").read_text()
    pages = {OPENAI.url: parse_openai(OPENAI_MD)}
    pages[OPENAI.url]["gpt-4o"] = (9.0, 9.0, 9.0)
    new, wrong = stamp_table(text, pages, "2099-01-01")
    before = {m["name"]: m for m in yaml.safe_load(text)["models"]}
    after = {m["name"]: m for m in yaml.safe_load(new)["models"]}
    assert [w[0] for w in wrong] == ["gpt-4o"]
    for name, entry in after.items():
        # gpt-4.1-nano cites its own page, which this check doesn't read.
        dated = name not in {"gpt-4o", "gpt-4.1-nano"}
        expected = "2099-01-01" if dated else before[name]["pricing_checked_at"]
        assert entry == {**before[name], "pricing_checked_at": expected}, name


# --- scripts/check_prices.py ---


@pytest.fixture
def cost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("catalog.json", "pricing.yaml"):
        shutil.copy(COST / name, tmp_path / name)
    texts = {OPENAI.url: OPENAI_MD, ANTHROPIC.url: ANTHROPIC_MD}
    monkeypatch.setattr(provider_pages, "fetch_page", lambda page: page.parse(texts[page.url]))
    return tmp_path


def test_check_script_writes_only_when_asked(cost: Path) -> None:
    script = _script()
    before = (cost / "catalog.json").read_text()
    assert script.main([], cost) == 0
    assert (cost / "catalog.json").read_text() == before
    assert script.main(["--write"], cost) == 0
    today = json.loads((cost / "catalog.json").read_text())["checked"][0]["date"]
    assert today in (cost / "pricing.yaml").read_text()


def test_check_script_fails_and_writes_nothing_on_a_wrong_price(
    cost: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = json.loads((cost / "catalog.json").read_text())
    raw["models"]["gpt-4.1"][0] = 3.00
    (cost / "catalog.json").write_text(json.dumps(raw))
    before = (cost / "pricing.yaml").read_text()
    assert _script().main(["--write"], cost) == 1
    assert "ERROR catalog.json gpt-4.1" in capsys.readouterr().out
    assert json.loads((cost / "catalog.json").read_text()) == raw
    assert (cost / "pricing.yaml").read_text() == before


def test_check_script_fails_when_a_page_cannot_be_read(
    cost: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(page: Any) -> Any:
        raise OSError("403")

    monkeypatch.setattr(provider_pages, "fetch_page", down)
    assert _script().main(["--write"], cost) == 1


# --- what the user sees ---


@pytest.fixture
def bundled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The catalog that ships, whatever this machine has cached."""
    monkeypatch.setenv("PROMPTEVAL_CACHE_DIR", str(tmp_path / "no-cache"))
    monkeypatch.setattr(catalog, "_LOADED", None)


@pytest.mark.usefixtures("bundled")
def test_models_list_shows_dates_and_sources() -> None:
    out = CliRunner().invoke(cli.main, ["models", "list"]).output
    for m in PRICING.values():
        assert f"checked {m.pricing_checked_at}" in out
        assert str(m.source_url) in out
    assert f"fetched {catalog.load_catalog().fetched_at}" in out


@pytest.mark.usefixtures("bundled")
def test_models_price_says_whether_it_was_checked() -> None:
    checked = CliRunner().invoke(cli.main, ["models", "price", DEFAULT_MODEL]).output
    cat = catalog.load_catalog()
    when = cat.checked[DEFAULT_MODEL][1]
    assert f"Checked:       {when} at {OPENAI.url}" in checked
    assert f"Price as of:   {cat.fetched_at}" in checked
    unchecked = next(k for k, v in cat.models.items() if v[3] == "openai" and k not in cat.checked)
    other = CliRunner().invoke(cli.main, ["models", "price", unchecked]).output
    assert "not against the provider's own page" in other


@pytest.mark.parametrize(
    ("source", "warns"),
    [
        ("built-in (checked 2026-01-01)", True),  # 91 days old
        ("built-in (checked 2026-01-02)", False),  # 90 days old
        ("built-in (2025-06-26)", True),  # a run saved before the check date existed
        ("user-supplied (--price)", False),
        ("catalog 'gpt-4o' (LiteLLM + OpenRouter, fetched 2020-01-01)", False),
        ("unpriced", False),
        (None, False),
    ],
)
def test_compare_notes_an_old_built_in_price(
    source: str | None,
    warns: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demo = Path(cli.__file__).parent / "demo"
    for tag in ("baseline", "short-prompt"):
        raw = json.loads((demo / f"{tag}.json").read_text())
        raw["price_source"] = source
        (tmp_path / f"{tag}.json").write_text(json.dumps(raw))
    monkeypatch.setattr(cli, "_today", lambda: date(2026, 4, 2))
    result = CliRunner().invoke(
        cli.main, ["compare", "baseline", "short-prompt", "--runs-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert result.output.count("built-in prices last checked over 90 days ago") == int(warns)
