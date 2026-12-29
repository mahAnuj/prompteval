# AGENTS.md

Guidance for AI coding agents working in this repository. Also useful to humans.

## Commands

The project uses [uv](https://docs.astral.sh/uv/). Every command runs through it.

```bash
uv sync --all-extras --dev   # install deps (creates .venv)
uv run pytest                # 395 tests, no network or API key needed
uv run ruff check .          # lint
uv run ruff format --check . # formatting gate (drop --check to fix)
uv run mypy src tests        # strict mode, must stay clean
uv run prompteval --help     # exercise the CLI
```

Run a single test file or case:

```bash
uv run pytest tests/test_compare_gates.py
uv run pytest tests/test_scorer.py -k threshold
```

CI (`.github/workflows/ci.yml`) runs lint, format check, mypy and pytest on
Python 3.12 and 3.13. **All four must pass** — mypy is `strict = true` with
`warn_unreachable`, and ruff runs `E,F,I,B,UP,SIM,RUF`. Fix violations rather
than adding ignores.

## Architecture

A CLI that runs an eval suite against a prompt, scores the output, and reports
quality *and* token cost side by side — so a prompt change can be judged on
both at once. Entry point is `src/prompteval/cli.py` (Click), exposing twelve
commands: `init`, `bootstrap`, `criteria`, `dataset`, `demo`, `models`, `run`, `compare`,
`sweep`, `noise`, `scorer`, `ui`.

- **`cli.py`** — argument parsing and output formatting only. Business logic
  lives in the packages below; keep it that way.
- **`eval/runner.py`** — executes an Eval against a prompt, collecting outputs
  plus token usage per case.
- **`eval/scorer.py`** + **`eval/stock.py`** — scoring. `stock.py` holds the
  built-in scorers that `prompteval scorer` lists and copies out.
- **`eval/judge.py`** — LLM-as-judge scoring. **The only module that needs a
  live `OPENAI_API_KEY`.**
- **`defaults.py`** — the models used when the user names none, and the settings
  they need (OpenAI's GPT-6 models take `temperature` only with
  `reasoning_effort="none"`). Change a default model here; the `init` template
  repeats the name and a test keeps the two equal.
- **`eval/persistence.py`** — writes and reads run artifacts, so `compare` can
  work across two separate invocations.
- **`cost/pricing.yaml`** — per-model token prices (7 models: the two
  defaults, gpt-6-luna and gpt-6.1-terra, and five that OpenAI is retiring). **This is the file to edit
  when prices change or a model is added** — nothing else hardcodes pricing.
  Each entry names the provider page it comes from (`source_url`) and the day
  it was last seen there (`pricing_checked_at`); change neither without opening
  that page, and take OpenAI's Standard rate, not the Fine-tuning one.
  **`cost/provider_pages.py`** — reads OpenAI's and Anthropic's pricing pages;
  `scripts/check_prices.py --write` compares both price files with them and
  dates only what matched, or exits 1 and writes nothing.
  **`cost/catalog.py` + `cost/catalog.json`** — ~5,200 models from LiteLLM's
  price list (MIT) and OpenRouter, matched to the provider by `base_url`.
  `.github/workflows/refresh-prices.yml` refreshes the bundled snapshot weekly,
  checks it and pushes a `prices/<date>` branch, which the loop opens as a PR
  (Actions may not open PRs in this repo); by hand: `prompteval models update`, then copy
  `~/.cache/prompteval/catalog.json` over `src/prompteval/cost/catalog.json`
  and run `scripts/check_prices.py --write`
  (tests never fetch). Lookup order:
  user prices, catalog, then `pricing.yaml`.
  Users price any other model themselves (`--price`, or a `prices.yaml` next to
  their `eval.py`, read by `load_price_file`); `resolve_pricing` checks theirs
  first. Only add a built-in price with its source and date.
- **`cost/compute.py`** + **`cost/models.py`** — turn token usage into cost using
  that table.
- **`compare/core.py`** — the paired delta report between two persisted runs.
- **`bootstrap.py`** — `bootstrap`: one generator call returns DATA only;
  `eval.py` is written from a fixed template with stock scorers, so no
  generated code runs. DRAFT markers, synthetic tagging, never overwrites.
- **`dataset_import.py`** — `dataset import`: real inputs from CSV/JSONL,
  local, with redaction.
- **`providers/claude_code.py`** — `--base-url claude-code`: runs models via
  the local `claude -p` (own system prompt, no tools, empty temp cwd so no
  CLAUDE.md leaks in); cost is the CLI's reported per-call figure.
- **`criteria.py`** — the user's judging rules, one file per task in
  `criteria/`. `choose()` holds the precedence (compare `--criteria`, the
  run's saved criteria, prompt-file name, eval name, built-in checklist) and
  is the one place it lives; `criteria which` and compare both call it. A
  named file that is missing is an error, never a fallback.
- **`ui/server.py` + `ui/index.html`** — `prompteval ui`: stdlib HTTP server on
  127.0.0.1 and one self-contained page (no CDN, no build). Reads runs,
  `.prompteval/judgements/` (written by `compare --pairwise`) and `criteria/`;
  its only write is PUT of a criteria file. Every request must carry a
  127.0.0.1/localhost Host header (DNS rebinding), and the write also needs
  the per-launch token embedded in the served page. Never calls a model.
- **`compare/pairwise.py`** — `--pairwise`: a judge model compares two runs'
  answers (both orders; disagreement = tie) and becomes a scorer.
- **`compare/sweep.py`** — `sweep`: one prompt on several models, each compared
  to a baseline, with a one-line answer.
- **`action.yml` + `action/run.sh`** — the GitHub Action (base vs head, or a
  sweep; one PR comment found by a hidden marker). `tests/test_action.py` runs
  the script against stub `prompteval` and `gh`.
- **`compare/gates.py`** — pass/fail thresholds, which is what makes the tool
  usable in CI.
- **`init/bootstrap.py`** + **`init/templates/`** — `prompteval init` scaffolds an
  `evals/` folder into the *user's* project.

### Invariants

- **`src/prompteval/init/templates/` is data, not code.** It is excluded from
  both ruff and mypy on purpose: the templates reference public API that does
  not exist yet, so linting them produces false positives. Do not "fix" the
  templates to satisfy the linters, and do not remove the excludes.
- **Tests must not need network or an API key.** All 361 pass offline; keep new
  tests that way by stubbing the model client rather than calling out.
- **Cost and quality are reported together.** A change that reports one without
  the other defeats the point of the tool.
- The package ships `py.typed`, so it is type-checked by consumers. Public
  signatures are part of the contract.

## Conventions

- **Merging a version bump publishes to PyPI** (`.github/workflows/release.yml`), and that can't be undone. Never merge one without the maintainer's explicit yes to releasing that version. See "Releasing" in CONTRIBUTING.md.
- Line length 100, target Python 3.12.
- Formatting is ruff's, not black's — `uv run ruff format .`.
- `assert` is allowed in tests only (`per-file-ignores`).
