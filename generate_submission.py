"""
Generate the canonical 30-line `submission.jsonl` from `dataset/expanded/test_pairs.json`.

Usage:
    python generate_submission.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from composer import get_genai_client, load_env_file  # noqa: E402

load_env_file()

from bot import compose  # noqa: E402


def ensure_expanded_dataset(base_dir: Path) -> Path:
    expanded_dir = base_dir / "dataset" / "expanded"
    if not (expanded_dir / "test_pairs.json").exists():
        subprocess.run(
            [
                sys.executable,
                str(base_dir / "dataset" / "generate_dataset.py"),
                "--seed-dir",
                str(base_dir / "dataset"),
                "--out",
                str(expanded_dir),
            ],
            check=True,
        )
    return expanded_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow generating submission.jsonl using deterministic grounded fallback without GEMINI_API_KEY.",
    )
    args = parser.parse_args()

    if get_genai_client() is None and not args.allow_fallback:
        print(
            "ERROR: GEMINI_API_KEY is not set. Set GEMINI_API_KEY in .env or environment "
            "(or pass --allow-fallback to test with grounded deterministic fallback).",
            file=sys.stderr,
        )
        return 1

    repo_dir = Path(__file__).resolve().parent
    expanded_dir = ensure_expanded_dataset(repo_dir)
    pairs = json.loads((expanded_dir / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]

    out_file = repo_dir / "submission.jsonl"
    print(f"Generating submission for {len(pairs)} canonical test pairs...")

    with open(out_file, "w", encoding="utf-8") as f:
        for pair in pairs:
            test_id = pair["test_id"]
            trg_id = pair["trigger_id"]
            mid = pair["merchant_id"]
            cid = pair.get("customer_id")

            trigger = json.loads(
                (expanded_dir / "triggers" / f"{trg_id}.json").read_text(encoding="utf-8")
            )
            merchant = json.loads(
                (expanded_dir / "merchants" / f"{mid}.json").read_text(encoding="utf-8")
            )
            cat_slug = merchant["category_slug"]
            category = json.loads(
                (expanded_dir / "categories" / f"{cat_slug}.json").read_text(encoding="utf-8")
            )
            customer = (
                json.loads((expanded_dir / "customers" / f"{cid}.json").read_text(encoding="utf-8"))
                if cid
                else None
            )

            res = compose(category, merchant, trigger, customer)
            row = {
                "test_id": test_id,
                "body": res["body"],
                "cta": res["cta"],
                "send_as": res["send_as"],
                "suppression_key": res["suppression_key"],
                "rationale": res["rationale"],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  {test_id} [{cat_slug}/{trigger['kind']}] -> {res['send_as']} ({len(res['body'])} chars)")

    print(f"Wrote {len(pairs)} lines to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
