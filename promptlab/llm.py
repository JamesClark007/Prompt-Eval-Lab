"""Talk to any OpenAI-compatible chat endpoint using only the standard library.

Default: a local Ollama server (free, no account, no API key).
The same client also works with LM Studio, llama.cpp's server, vLLM, and hosted
free tiers that expose an OpenAI-compatible API.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from promptlab.scoring import CATEGORIES, PRIORITIES

OLLAMA_URL = "http://localhost:11434/v1"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


@dataclass
class Completion:
    text: str
    output_tokens: int
    latency_s: float


class ChatClient:
    """Minimal client for POST {base_url}/chat/completions."""

    def __init__(self, model: str, base_url: str = OLLAMA_URL, api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 300, seed: int = 42,
                 timeout_s: float = 180, retries: int = 3):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.timeout_s = timeout_s
        self.retries = retries

    def complete(self, prompt: str) -> Completion:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,  # 0 = always pick the most likely token -> repeatable runs
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "stream": False,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        for attempt in range(self.retries + 1):
            start = time.perf_counter()
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                latency = time.perf_counter() - start
                text = data["choices"][0]["message"].get("content") or ""
                usage = data.get("usage") or {}
                out_tokens = usage.get("completion_tokens") or max(1, len(text) // 4)
                return Completion(text, int(out_tokens), round(latency, 3))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                if exc.code not in RETRYABLE_STATUS or attempt == self.retries:
                    raise RuntimeError(f"HTTP {exc.code} from {self.url}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.retries:
                    raise RuntimeError(f"Could not reach {self.url}: {exc}. Is the model server running?") from exc
            time.sleep(2 ** attempt)  # back off 1s, 2s, 4s ...
        raise RuntimeError("unreachable")


class FakeClient:
    """Offline stand-in for testing the pipeline: random but repeatable labels,
    and sometimes junk text, so every code path runs. Its scores mean nothing."""

    model = "dry-run"

    def complete(self, prompt: str) -> Completion:
        rng = random.Random(prompt)  # same prompt in, same answer out
        if rng.random() < 0.08:
            text = "Sure! This looks like a billing problem to me."
        else:
            text = json.dumps({"category": rng.choice(sorted(CATEGORIES)),
                               "priority": rng.choice(sorted(PRIORITIES))})
        return Completion(text, max(1, len(text) // 4), 0.0)
