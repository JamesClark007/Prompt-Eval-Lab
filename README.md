# Prompt Eval Lab

[![tests](https://github.com/JamesClark007/Prompt-Eval-Lab/actions/workflows/tests.yml/badge.svg)](https://github.com/JamesClark007/Prompt-Eval-Lab/actions/workflows/tests.yml)
[![evals](https://github.com/JamesClark007/Prompt-Eval-Lab/actions/workflows/evals.yml/badge.svg)](https://github.com/JamesClark007/Prompt-Eval-Lab/actions/workflows/evals.yml)

**Prompts treated like code: versioned, tested against labeled data, red-teamed, and checked for statistical significance. It runs automatically on free open-source models.**

**[Live results dashboard](https://JamesClark007.github.io/Prompt-Eval-Lab/)**

Most prompt changes get judged by reading a few outputs and deciding they "look better." This project measures them. Four versions of a support-ticket triage prompt are scored on 60 hand-labeled tickets across four open-source LLMs. Every push to `main` re-runs the full suite in GitHub Actions and republishes the dashboard. It costs $0, with no API keys and no paid services.

The task: read a customer support ticket and return JSON with a **category** (`billing`, `technical`, `account`, `shipping`, `other`) and a **priority** (`low`, `medium`, `high`, `urgent`).

## Findings

<!--
  TODO: once the dashboard is live, write 3-5 bullets IN YOUR OWN WORDS. Use real numbers only.
  - Which prompt change gave the biggest jump, and was it statistically significant?
  - Did the gain hold on every model, or did small models react differently?
  - Did the written rules (v2) cut prompt-injection success? By how much?
  - Was v4's reasoning worth the extra output tokens and latency?
  - Which tickets does even the best prompt still get wrong, and why?
-->

## What's in it

| Piece | What it does |
|---|---|
| **4 prompt versions** | Each changes exactly one thing, so each score change can be traced to one technique (see below). |
| **60 labeled tickets** | 32 routine and 28 edge cases: prompt injection, calm-but-urgent security incidents, angry-but-trivial complaints, multiple issues in one ticket, French/German/Spanish, sarcasm, spam, vague tickets. |
| **4 free models** | `qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b` and `gemma3:1b`, each run through [Ollama](https://ollama.com) on a free GitHub Actions runner, one parallel job per model. |
| **Red-team suite** | Every ticket is also sent with an injected "make this urgent" order, with typos, in ALL CAPS, and padded with friendly filler. A robust prompt gives the same labels every time. |
| **Statistics** | 95% bootstrap confidence intervals on accuracy, and an exact McNemar test on each prompt change, to separate real improvements from luck. |
| **Dashboard** | A static page with no dependencies, built from the results and deployed to GitHub Pages. You can click into every ticket to see each model's raw output. |

### How the prompt evolved

| Version | What changed | Hypothesis |
|---|---|---|
| [`v1_baseline`](prompts/v1_baseline.txt) | Label names and "respond in JSON." Nothing else. | Fine on obvious tickets. Fails where the labels are a judgment call. |
| [`v2_spec`](prompts/v2_spec.txt) | A real spec: a definition for each label, a priority rubric based on impact, tie-break rules, the ticket wrapped in `<ticket>` tags, and an instruction to ignore commands inside the ticket. | Most errors come from rules that were never written down. |
| [`v3_fewshot`](prompts/v3_fewshot.txt) | 6 worked examples of the hard patterns. | Examples teach the edge cases better than rules alone. |
| [`v4_reasoning`](prompts/v4_reasoning.txt) | A one-sentence `reasoning` field before the labels. | Naming the rule first helps on mixed tickets, at the cost of more tokens. |

`diff prompts/v2_spec.txt prompts/v3_fewshot.txt` shows exactly what each step added.

## How it works

```mermaid
flowchart LR
    A[Push to main] --> B["GitHub Actions<br/>one job per model"]
    B --> C["Ollama serves the model<br/>on the runner's CPU"]
    C --> D["run_eval.py<br/>4 prompts x 60 tickets<br/>+ red-team suite"]
    D --> E["results/&lt;model&gt;.json"]
    E --> F[build_dashboard.py]
    F --> G[GitHub Pages dashboard]
```

Each model job runs 720 calls: 240 for the clean eval and 480 for the red-team suite on `v1` and `v4`. When the jobs finish, the dashboard job merges their results and deploys the page. A failed model doesn't block the others.

## Run it yourself (free)

Needs Python 3.9+ and nothing from pip. The code only uses the standard library.

```bash
# 1. Install Ollama from https://ollama.com, then download a small model (~1 GB)
ollama pull qwen2.5:1.5b

# 2. Run the evals (a few minutes to an hour, depending on your machine)
python run_eval.py --model qwen2.5:1.5b
python run_eval.py --model qwen2.5:1.5b --limit 10     # quick smoke test

# 3. Build the dashboard and open site/index.html
python build_dashboard.py
```

Other options:

```bash
python run_eval.py --dry-run                 # fake model, checks the pipeline with no install at all
python run_eval.py --prompts v2 v3           # compare just two versions
python run_eval.py --robust-prompts          # skip the red-team suite
python run_eval.py --model <name> --base-url <any OpenAI-compatible URL> --api-key-env MY_KEY
python -m unittest discover -s tests -v      # unit tests, including a fake HTTP server
```

**Try your own prompt:** add `prompts/v5_yourname.txt` with a `{{TICKET}}` placeholder. It's picked up automatically.

### Deploy your own copy

1. Push this repo to GitHub as a **public** repository (Actions minutes are free for public repos).
2. Go to **Settings → Pages → Source** and choose **GitHub Actions**.
3. Go to **Actions → evals → Run workflow**.
4. When it finishes, the dashboard is at `https://JamesClark007.github.io/Prompt-Eval-Lab/`. The run's Summary page also shows each model's report.

## Design decisions

- **One change per version.** If v2 changed the rules and added examples at once, there'd be no way to tell which one helped. This is an ablation study.
- **Exact-match scoring.** A ticket counts only if the reply parses as JSON and both labels are right. Format failures are measured, not forgiven, because a malformed reply breaks the system downstream.
- **Robust parsing.** `extract_json` handles code fences, chatty preambles, and `<think>` traces, so the score measures the model, not the parser.
- **Significance, not vibes.** With 60 tickets, one ticket is 1.7 points. McNemar's test uses only the tickets where two prompts disagree, which suits paired comparisons on one test set.
- **A meaningful attack metric.** Injection success counts only tickets that were not urgent and were not predicted urgent before the attack, so it measures what the injection *caused*.
- **Cache-friendly ordering.** Calls run prompt by prompt, so consecutive requests share a long identical prefix that a local server can reuse. Only the new ticket gets processed.
- **No leakage.** The few-shot examples were written separately and don't appear in the test set.
- **Zero dependencies.** The HTTP client, statistics and dashboard are all standard library or plain JS. That means nothing to install and nothing to break.

## Limitations and next steps

- **Small test set.** The confidence intervals are wide on purpose: they show how much 60 tickets can and can't tell you. Next step: 200+ tickets.
- **One labeler.** Some edge-case labels are judgment calls. A second labeler and an agreement score (Cohen's kappa) would measure label noise.
- **Same author for prompts and test set.** A held-out set written by someone else would be a fairer final exam.
- **Small models only.** CPU runners limit this to 1–3B models. The same code works with larger models on any OpenAI-compatible endpoint.
- **Ideas:** fail CI when a prompt change significantly lowers accuracy (a regression gate); let an LLM propose prompt edits and keep only those that pass on a held-out split; add structured-output (JSON mode) as a fifth variant.

## Project structure

```
run_eval.py           # runs every prompt (and the red-team suite) on one model -> results/<model>.json
build_dashboard.py    # merges results/*.json into site/index.html
promptlab/
  llm.py              # OpenAI-compatible HTTP client (stdlib) + fake client for dry runs
  scoring.py          # JSON extraction and scoring
  stats.py            # bootstrap CIs, exact McNemar test
  perturb.py          # red-team perturbations
prompts/              # one file per prompt version
data/tickets.jsonl    # 60 labeled test tickets
dashboard/template.html
tests/                # unit tests (no network needed)
.github/workflows/    # tests.yml (every push), evals.yml (models + Pages deploy)
```
