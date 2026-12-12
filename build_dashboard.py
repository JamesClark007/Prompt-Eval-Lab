"""Combine results/*.json into one self-contained HTML dashboard (site/index.html).

The page has no dependencies and no server: the data is embedded in the HTML,
so it works opened from disk or hosted on GitHub Pages.

    python build_dashboard.py                 # results/ -> site/index.html
    python build_dashboard.py --results results --out site
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="site")
    args = ap.parse_args()

    files = sorted((ROOT / args.results).glob("*.json"))
    models = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    models.sort(key=lambda m: m["meta"]["model"])
    payload = {
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "commit": os.environ.get("GITHUB_SHA", "")[:7] or None,
        "repo": os.environ.get("GITHUB_REPOSITORY"),
        "models": models,
    }
    # "</" inside a <script> tag would end it early, so escape it.
    blob = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/null", blob)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"Dashboard with {len(models)} model(s) -> {out / 'index.html'}")


if __name__ == "__main__":
    main()
