"""#34: the compare verdict against known cases, each with the answer a person would give.

Each case states the situation and the right verdict; if the decision logic changes
and one of these flips, that is a regression in diagnosis, not a test to update.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from prompteval.compare import compute_comparison
from prompteval.eval.persistence import load_run
from tests.test_compare_decisions import _plausible_drop_case, _run
from tests.test_unpriced import _runs as _unpriced_runs

DEMO_DIR = Path(__file__).resolve().parent.parent / "src" / "prompteval" / "demo"


def test_case_1_bundled_demo_ships_the_short_prompt() -> None:
    report = compute_comparison(load_run("baseline", DEMO_DIR), load_run("short-prompt", DEMO_DIR))
    assert report.recommendation.startswith("ship short-prompt")


def test_case_2_certain_drop_on_one_scorer_is_dont_ship_and_names_it() -> None:
    rng = np.random.default_rng(7)
    steady = (rng.random(20) < 0.9).astype(float)
    a = np.ones(20)  # passes every example
    b = np.zeros(20)
    b[:2] = 1.0  # passes 2 of 20: a certain drop
    report = compute_comparison(
        _run("v1", {"exact": a, "tone": steady}, [1000] * 20),
        _run("v2", {"exact": b, "tone": steady}, [700] * 20),
    )
    assert report.recommendation.startswith("don't ship v2")
    assert "exact" in report.recommendation
    assert "tone" not in report.recommendation


def test_case_3_plausible_drop_is_inconclusive_with_an_example_count() -> None:
    # True pass rate 80% -> 65%, cost down 30%. On this sample of 20 both prompts pass
    # 17, so the drop is hidden: the right answer is "not yet", and how many more
    # examples would settle it.
    rng = np.random.default_rng(8)
    a = (rng.random(20) < 0.80).astype(float)
    b = (rng.random(20) < 0.65).astype(float)
    assert a.sum() == b.sum() == 17
    cost = rng.normal(1000, 50, 20)
    report = compute_comparison(_run("v1", {"q": a}, cost), _run("v2", {"q": b}, cost * 0.7))
    assert report.recommendation.startswith("inconclusive")
    count = re.search(
        r"about (\d+) examples would settle it \(you have 20\)", report.recommendation
    )
    assert count is not None
    assert int(count[1]) > 20


def test_case_3b_measured_drop_past_the_margin_asks_for_more_examples_to_confirm() -> None:
    # The same true rates, on a sample where the measured drop is already past the
    # margin but not certain. No count is given there, by design (compare/core.py).
    report = compute_comparison(*_plausible_drop_case())
    assert report.recommendation.startswith("inconclusive")
    assert "add examples to confirm" in report.recommendation


def test_case_4_errors_only_in_b_are_dont_ship_even_when_b_is_cheaper() -> None:
    ones = [1.0] * 20
    report = compute_comparison(
        _run("v1", {"q": ones}, [1000] * 20),
        _run("v2", {"q": ones}, [600] * 20, errors=set(range(6))),
    )
    assert report.recommendation.startswith("don't ship v2")
    assert "error rate" in report.recommendation


def test_case_5_unpriced_b_never_ships_on_cost(tmp_path: Path) -> None:
    report = compute_comparison(*_unpriced_runs(tmp_path))
    assert report.recommendation.startswith("quality holds; cost not evaluated")
