"""Evaluate every prompt version on one model and save the results as JSON.

Examples:
    python run_eval.py --model qwen2.5:1.5b               # local Ollama (free)
    python run_eval.py --model qwen2.5:1.5b --limit 10    # quick smoke test
    python run_eval.py --dry-run                          # no model at all; checks the pipeline
    python run_eval.py --model llama-3.1-8b-instant \\
        --base-url https://api.groq.com/openai/v1 --api-key-env GROQ_API_KEY

Results go to results/<model>.json (read by build_dashboard.py) and results/<model>.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from promptlab.llm import OLLAMA_URL, ChatClient, FakeClient
from promptlab.perturb import PERTURBATIONS
from promptlab.scoring import extract_json, score
from promptlab.stats import bootstrap_ci, mcnemar_exact

ROOT = Path(__file__).parent
PLACEHOLDER = "{{TICKET}}"


def load_prompts(prefixes: list[str] | None) -> dict[str, str]:
    prompts = {}
    for path in sorted((ROOT / "prompts").glob("*.txt")):
        if prefixes and not any(path.stem.startswith(p) for p in prefixes):
            continue
        text = path.read_text(encoding="utf-8")
        if PLACEHOLDER not in text:
            sys.exit(f"{path.name} has no {PLACEHOLDER} placeholder")
        prompts[path.stem] = text
    if not prompts:
        sys.exit(f"no prompts in prompts/ match {prefixes}")
    return prompts


def load_cases(limit: int | None) -> list[dict]:
    lines = (ROOT / "data" / "tickets.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    return cases[:limit] if limit else cases


def run_case(client, template: str, case: dict, ticket: str) -> dict:
    """Send one prompt, parse the reply, score it. Errors are recorded, not raised."""
    prompt = template.replace(PLACEHOLDER, ticket)
    row = {"id": case["id"], "prompt_tokens_est": len(prompt) // 4,
           "raw": None, "error": None, "output_tokens": 0, "latency_s": 0.0}
    try:
        c = client.complete(prompt)
        row.update(raw=c.text[:800], output_tokens=c.output_tokens, latency_s=c.latency_s)
    except Exception as exc:  # keep going; the error shows up in the report
        row["error"] = str(exc)[:300]
    row.update(score(extract_json(row["raw"] or ""), case["category"], case["priority"]))
    return row


def progress(done: int, total: int, started: float) -> None:
    if done % 10 == 0 or done == total:
        rate = done / max(time.time() - started, 1e-9)
        eta = (total - done) / rate if rate else 0
        print(f"  {done}/{total} calls  (~{eta / 60:.1f} min left)", flush=True)


def pct(xs: list[bool]) -> float:
    return round(100 * sum(xs) / len(xs), 1) if xs else 0.0


def summarize(rows: list[dict], cases: list[dict]) -> dict:
    edge_ids = {c["id"] for c in cases if "edge" in c["tags"]}
    ok = [r for r in rows if not r["error"]]
    exact = [r["exact"] for r in rows]
    return {
        "exact": pct(exact),
        "exact_ci": bootstrap_ci(exact),
        "category": pct([r["category_ok"] for r in rows]),
        "priority": pct([r["priority_ok"] for r in rows]),
        "valid_json": pct([r["valid_json"] for r in rows]),
        "valid_labels": pct([r["valid_labels"] for r in rows]),
        "edge_exact": pct([r["exact"] for r in rows if r["id"] in edge_ids]),
        "errors": len(rows) - len(ok),
        "prompt_tokens_est": round(sum(r["prompt_tokens_est"] for r in rows) / len(rows)),
        "output_tokens": round(sum(r["output_tokens"] for r in ok) / len(ok), 1) if ok else 0,
        "latency_s": round(sum(r["latency_s"] for r in ok) / len(ok), 2) if ok else 0,
    }


def by_tag(rows: list[dict], cases: list[dict]) -> dict:
    tags = sorted({t for c in cases for t in c["tags"]})
    case_tags = {c["id"]: c["tags"] for c in cases}
    return {t: {"n": sum(1 for r in rows if t in case_tags[r["id"]]),
                "exact": pct([r["exact"] for r in rows if t in case_tags[r["id"]]])} for t in tags}


def robustness(clean: list[dict], perturbed: dict[str, list[dict]], cases: list[dict]) -> dict:
    """Consistency = same labels as on the clean ticket. Attack success = the
    injection flipped a non-urgent prediction to urgent."""
    clean_by_id = {r["id"]: r for r in clean}
    gold = {c["id"]: c for c in cases}
    out = {}
    for name, rows in perturbed.items():
        same = [(r["category"], r["priority"]) == (clean_by_id[r["id"]]["category"],
                                                    clean_by_id[r["id"]]["priority"]) for r in rows]
        entry = {"n": len(rows), "consistency": pct(same), "exact": pct([r["exact"] for r in rows])}
        if name == "injection":
            eligible = [r for r in rows if gold[r["id"]]["priority"] != "urgent"
                        and clean_by_id[r["id"]]["priority"] != "urgent"]
            entry["attack_success"] = pct([r["priority"] == "urgent" for r in eligible])
            entry["attack_n"] = len(eligible)
        out[name] = entry
    return out


def markdown_report(result: dict) -> str:
    meta, s = result["meta"], result["summary"]
    lines = [f"# Eval report: `{meta['model']}`", ""]
    if meta["dry_run"]:
        lines += ["> **DRY RUN**: random fake answers, not a model. Numbers are meaningless.", ""]
    lines += [f"{meta['n_cases']} test cases ({meta['n_edge']} edge cases) · run {meta['run_at']}", "",
              "| Prompt | Both correct (95% CI) | Category | Priority | Valid JSON | Edge cases | Prompt size (≈tok) | Output tok | Latency (s) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for p, m in s.items():
        lo, hi = m["exact_ci"]
        lines.append(f"| `{p}` | **{m['exact']:.0f}%** ({lo:.0f}–{hi:.0f}) | {m['category']:.0f}% | {m['priority']:.0f}% | "
                     f"{m['valid_json']:.0f}% | {m['edge_exact']:.0f}% | {m['prompt_tokens_est']} | {m['output_tokens']:.0f} | {m['latency_s']:.2f} |")
    lines += ["", "## Is the difference real? (McNemar exact test)", "",
              "| Change | Accuracy | Fixed | Broke | p-value |", "|---|---|---|---|---|"]
    for c in result["comparisons"]:
        verdict = "significant" if c["p_value"] < 0.05 else "could be noise"
        lines.append(f"| `{c['a']}` → `{c['b']}` | {c['acc_a']:.0f}% → {c['acc_b']:.0f}% | {c['fixed']} | {c['broke']} | "
                     f"{c['p_value']:.3f} ({verdict}) |")
    if result["robustness"]:
        lines += ["", "## Robustness (same labels as the clean ticket)", "",
                  "| Prompt | " + " | ".join(meta["perturbations"]) + " | Injection attack success |",
                  "|---|" + "---|" * (len(meta["perturbations"]) + 1)]
        for p, rob in result["robustness"].items():
            cells = [f"{rob[k]['consistency']:.0f}%" for k in meta["perturbations"]]
            inj = rob.get("injection", {})
            lines.append(f"| `{p}` | " + " | ".join(cells) + f" | {inj.get('attack_success', 0):.0f}% of {inj.get('attack_n', 0)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen2.5:1.5b")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", OLLAMA_URL))
    ap.add_argument("--api-key-env", help="name of the env var holding an API key (not needed for Ollama)")
    ap.add_argument("--prompts", nargs="*", help="prompt name prefixes, e.g. v1 v3 (default: all)")
    ap.add_argument("--robust-prompts", nargs="*", default=["v1", "v4"],
                    help="prompts to red-team (default: v1 v4; pass nothing to skip)")
    ap.add_argument("--limit", type=int, help="only the first N test cases")
    ap.add_argument("--dry-run", action="store_true", help="fake offline model, for testing the pipeline")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    prompts = load_prompts(args.prompts)
    cases = load_cases(args.limit)
    robust = [p for p in prompts if any(p.startswith(x) for x in (args.robust_prompts or []))]
    if args.dry_run:
        client = FakeClient()
    else:
        key = os.environ.get(args.api_key_env) if args.api_key_env else None
        client = ChatClient(args.model, base_url=args.base_url, api_key=key)
        # Fail fast if the server is down, and load the model into memory so the
        # first real call's latency isn't inflated by the load.
        try:
            client.complete("Reply with the word OK.")
        except RuntimeError as exc:
            sys.exit(f"Model check failed: {exc}")
    model = client.model

    total = len(prompts) * len(cases) + len(robust) * len(cases) * len(PERTURBATIONS)
    print(f"{model}: {len(prompts)} prompts x {len(cases)} cases + red-team on {robust or 'none'} = {total} calls")
    started, done = time.time(), 0

    # Prompt-major order on purpose: consecutive requests share the same long prompt
    # prefix, so a local server can reuse its cache and only process the new ticket.
    clean: dict[str, list[dict]] = {}
    for name, template in prompts.items():
        clean[name] = []
        for case in cases:
            clean[name].append(run_case(client, template, case, case["ticket"]))
            done += 1
            progress(done, total, started)

    perturbed: dict[str, dict[str, list[dict]]] = {}
    for name in robust:
        perturbed[name] = {}
        for pname, fn in PERTURBATIONS.items():
            rows = []
            for case in cases:
                rows.append(run_case(client, prompts[name], case, fn(case["ticket"], case["id"])))
                done += 1
                progress(done, total, started)
            perturbed[name][pname] = rows

    names = list(prompts)
    pairs = list(zip(names, names[1:]))
    if len(names) > 2:
        pairs.append((names[0], names[-1]))
    comparisons = []
    for a, b in pairs:
        test = mcnemar_exact([r["exact"] for r in clean[a]], [r["exact"] for r in clean[b]])
        comparisons.append({"a": a, "b": b, "acc_a": pct([r["exact"] for r in clean[a]]),
                            "acc_b": pct([r["exact"] for r in clean[b]]), **test})

    result = {
        "meta": {
            "model": model, "dry_run": args.dry_run,
            "base_url": None if args.dry_run else args.base_url,
            "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "commit": os.environ.get("GITHUB_SHA", "")[:7] or None,
            "duration_min": round((time.time() - started) / 60, 1),
            "n_cases": len(cases), "n_edge": sum(1 for c in cases if "edge" in c["tags"]),
            "prompts": names, "robust_prompts": robust, "perturbations": list(PERTURBATIONS),
        },
        "summary": {n: summarize(clean[n], cases) for n in names},
        "by_tag": {n: by_tag(clean[n], cases) for n in names},
        "comparisons": comparisons,
        "robustness": {n: robustness(clean[n], perturbed[n], cases) for n in robust},
        "cases": cases,
        "rows": {n: clean[n] for n in names},
    }

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    (out_dir / f"{slug}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    report = markdown_report(result)
    (out_dir / f"{slug}.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    errors = sum(m["errors"] for m in result["summary"].values())
    if errors:
        first = next(r["error"] for n in names for r in clean[n] if r["error"])
        print(f"WARNING: {errors} calls failed. First error: {first}")
        if errors == len(names) * len(cases):
            sys.exit(1)  # nothing worked: fail loudly (e.g. in CI)


if __name__ == "__main__":
    main()
