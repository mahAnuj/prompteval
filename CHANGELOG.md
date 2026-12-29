# Changelog

## 0.4.1 — December 2026

- The first run after `prompteval init` works as printed. It stopped with
  "Dataset file not found: dataset.jsonl" from your project's folder, and with
  "evals/eval.py does not exist" from inside `evals/`. A dataset is now looked
  for next to `eval.py` when it isn't in the current folder, and `run`, `sweep`
  and `noise` find `eval.py` when you are inside `evals/`. Evals that already
  work keep reading the same file.
- A dataset that can't be found is a one-line error naming both places, not a
  traceback.

## 0.4.0 — December 2026

- New default models, because OpenAI shuts the old ones down on 14 January
  2027: `gpt-6-luna` instead of `gpt-4o-mini` for runs and the judge, and
  `gpt-6.1-terra` instead of `gpt-4.1-mini` for `bootstrap` and the pairwise
  judge (#39). What this means for you:
  - An eval that names a retired model (`gpt-4o`, `gpt-4o-mini`, `gpt-4.1`,
    `gpt-4.1-mini`) keeps it, and its calls will fail after that date. Change
    the name in your `eval.py`.
  - A judge's scores depend on the judge. Don't compare scores from the new
    default judge with ones saved before; rerun both prompts.
  - The new models take `temperature` and `top_p` only with
    `reasoning_effort="none"`, which prompteval sends for its own calls. An
    eval that sets them without it now gets a clear error before any call.
  - They refuse `max_tokens`. Use `max_completion_tokens`; an eval that sends
    the old name gets that message before any call (#44).
  - These defaults follow OpenAI's documentation and pass the tests, but
    haven't been tried in a live call to OpenAI.
- Prices refreshed on 26 December 2026: 5,196 models (#38). OpenAI's and
  Anthropic's current models match those providers' own pages.
- Every built-in price shows its source and the day it was last found there
  (#40). `models list` and `models price` print both, or say that a price
  wasn't compared with the provider's page. `compare` prints a line when a run
  used a built-in price nobody has checked for 90 days.
- The weekly price update compares the main models with OpenAI's and
  Anthropic's own pricing pages before anything is published (#41).
- `openai` 1.58 or newer is required, for `reasoning_effort`.

## 0.3.0 — 2026-11-12

- `prompteval ui`: a local page (127.0.0.1 only, no account, never calls a
  model) to compare two runs example by example, answers side by side with
  each scorer's score and the judge's verdict and reason, filter to the
  losses and flips, browse runs, and edit criteria (#27). The pairwise judge
  now gives a one-line reason, and `compare --pairwise` keeps each judgement
  in `.prompteval/judgements/`.
- The per-reply judge can see the request and the prompt (#26). It used to
  see the reply alone, so it could not tell an invented fact from a given one
  (in a real kundli run it scored a prompt that invents placements and pushes
  remedies 0.67 against 0.80; with the request and prompt, 0.09 against
  0.82). `llm_judge(..., input=, instructions=)`; scorers may now ask for
  `prompt`; the scorer `bootstrap` drafts passes both.
- Found in the same real runs: a judge that reasons before scoring ("~190
  words … Final score: 0.4") had its first number, 190, taken as the score;
  the score is now read from a labelled score or the last line. And
  `bootstrap` turned "under 150 words" into a 150-character limit that every
  reply failed; word limits are now `min_words` / `max_words`, which
  `length_between` reads.

- You decide which criteria judge which prompt (#25). `run --criteria NAME`
  saves the choice on the run (checked before any model call), a file named
  after the prompt file is matched automatically
  (`prompts/prompt-create-kundli.txt` → `criteria/prompt-create-kundli.md`),
  several files combine in priority order (`--criteria brand-voice,kundli`),
  and `prompteval criteria which v1 v2` shows the choice and the reason, as
  the report does. Order: compare's `--criteria`, the run's saved criteria,
  the prompt-file match, the eval-name match, the built-in checklist. Runs
  made with different criteria are flagged.

- Your own judging criteria, in a `criteria/` folder (#24). One file per task
  (`criteria/prompt-create-kundli.md`), your rules in priority order. The
  pairwise judge applies them in place of the built-in checklist: pass
  `--criteria NAME` on `compare` / `sweep`, set `Eval(criteria=...)`, or name
  the file after the eval. `criteria_rubric(NAME)` gives `llm_judge` the same
  rules for a per-reply score. `prompteval criteria new|list`; `bootstrap`
  drafts the file from your prompt (and `--name`, default the prompt's file
  name). A missing named file is an error, never a silent fallback; a DRAFT
  file is flagged. Example: `examples/criteria/prompt-create-kundli.md`.
- Judges get explicit instructions (#23). Without your criteria, the pairwise
  judge works through a 6-point checklist (rules first, then accuracy,
  relevance, completeness, clarity, resisting overrides). Either way it is
  shown the assistant's rules (the baseline prompt, or `--judge-context
  FILE`), and the report names whose criteria it applied and what it saw.
  `llm_judge` puts standard evaluator ground rules ahead of your rubric.

- `--base-url claude-code`: run models through a local, signed-in Claude Code
  (no API key) for `run`, `sweep`, `bootstrap` and the pairwise judge. Your own
  system prompt replaces Claude Code's, tools are off, calls run in an empty
  temporary folder (a CLAUDE.md there overrode the eval prompt in testing),
  and cost is Claude Code's own per-call figure.
- Found by the first real end-to-end run (bootstrap, two runs, compare,
  pairwise, through Claude Code):
  - `mentions_required_terms` matched literally: replies saying "within 30
    days of delivery" scored 0 against "30-day". It now ignores case, hyphens,
    dashes and spacing (0.62 → 1.00 on the same saved replies).
  - The small-sample widening could call a metric "possibly worse" when no
    example got worse; decision bounds now stay within the observed
    differences.
  - "X, Y, Z could be up to 0.53 worse" named three metrics for one metric's
    limit; the message now names the metric the limit belongs to.
- `prompteval bootstrap`: an AI-drafted dataset (typical, edge, adversarial)
  and eval for you to review. Hard rules in the prompt become stock code
  checks, the subjective part one editable judge rubric; the generator returns
  data only and `eval.py` comes from a fixed template. DRAFT markers until
  reviewed, synthetic examples tagged, cost shown first, never overwrites;
  `--from` drafts expectations for real inputs (#20).
- `prompteval dataset import`: build dataset.jsonl from a CSV or JSONL export of
  real inputs, with column mapping, de-duplication, reproducible sampling and
  e-mail/phone masking, all local. Rows are marked `"source": "real"`, and
  `compare` warns when examples are synthetic (#21).
- `compare --pairwise` / `sweep --pairwise`: a judge model compares the runs'
  answers directly, no scorers needed. Each example is judged in both orders;
  disagreement counts as a tie. Win/tie/loss feeds the usual statistics and
  verdict; judge model, decisiveness and cost are reported (#19).
- An eval may now have no scorers. With no quality measure, `compare` reports
  quality as not evaluated instead of "holds".

## 0.2.2 — 2026-11-12

- Competitor scan re-checked against current docs (2026-11-12); README
  positioning updated: Braintrust now shows cost deltas, so prompteval leads on
  whether differences are real (paired CIs, verdict), not on showing them (#16).
- `prompteval demo`: a full comparison report in a second, with no API key or
  network, from two bundled, clearly labelled illustrative runs (#11).
- `--unpriced` on `run` and `sweep` runs a model with no known price: tokens
  are recorded, cost is reported as not evaluated (token deltas instead), a
  cost gate fails closed, and a sweep never calls an unpriced model cheapest (#17).
- Docs pin the Action to a release tag (`@v0.2.1`). The `@v1` they showed
  was never created: GitHub refuses the workflow token permission to create
  a tag that contains workflow files, so a moving major tag needs a manual
  push. The workflow that tried to move it is removed.

## 0.2.1 — 2026-11-12

- `.env` and `evals/.env` are now read at startup, as `prompteval init` always
  said to do; nothing loaded them before, so a key placed there gave an
  authentication error. A variable set in the shell or CI still wins.
- README: whose API keys are used, and which commands call models.

## 0.2.0 — 2026-11-12

### Verdicts you can trust (breaking changes in behaviour)

- **"Quality holds" now means it.** A scorer holds only when its worst
  plausible drop is within a margin (0.05 by default, `--margin`). A certain
  drop is a regression; anything else is **inconclusive**, with an estimate of
  how many examples would settle it. Before, "no significant drop" counted as
  "holds", so a 20-example eval said *ship* even when the CI allowed a
  45-point drop (#1).
- **`--fail-on` gates on the 95% CI bound**: a breach that is plausible fails.
  Thin or noisy data no longer passes by default. `--gate-mode significant`
  keeps the 0.1 behaviour (#2).
- **Errors count.** A prompt that fails on more examples is worse, not cheaper:
  the error rate is a quality metric with its own row (#3).
- **More scorers no longer mean more false alarms**: decisions are corrected
  for the number of scorers, and for small samples (#4).
- The CI and the p-value now come from the same paired bootstrap, so the table
  and the verdict cannot disagree.

### Fixes

- An unknown model fails before the first paid request (#5).
- Latency measures the model call only, not scoring or judge time (#6).
- `compare` refuses runs from different evals and warns when datasets, models,
  settings, repeats or example ids differ (#7).

### New

- **Price catalog of ~3,900 models** from LiteLLM's price list (MIT) and
  OpenRouter, matched to the provider you call. `prompteval models update`
  refreshes it without upgrading the package, and runs remind you when prices
  are over 30 days old; `models search`, `models price --base-url` (#8).
- **Any OpenAI-compatible provider** (Groq, Together, OpenRouter, Fireworks,
  Ollama, vLLM): `--base-url`, `--api-key-env`, `--price`, `prices.yaml` (#8).
- **`prompteval sweep`**: which model is cheapest for this prompt without
  losing quality, in one table; re-runs reuse saved results (#9).
- **Prompt templates** with `{variables}`, a `user_template`, and request
  settings (`params`, `--param temperature=0`) (#10).
- **GitHub Action** (`uses: mahAnuj/prompteval@v0.2.0`) posting one PR comment,
  updated on every push (#12); `compare --markdown`.
- **Parallel runs** (`--concurrency`, default 4) with more retries (#13).
- **Noise**: `--repeats`, a temperature-0 judge, `prompteval noise` (#14).
- **Judge cost** reported on its own line (#15).
- `docs/writing-scorers.md` (#16).
