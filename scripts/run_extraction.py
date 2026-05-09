"""Run LLM feature extraction over parsed listings.

Examples:
    python -m scripts.run_extraction
    python -m scripts.run_extraction --source spitogatos --limit 50
    python -m scripts.run_extraction --model gpt-4o-mini
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extractor.llm_extractor import DEFAULT_MODEL, extract_all


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source", choices=["spitogatos", "xe"], default=None,
        help="Restrict to one source. Default: extract from all sources.",
    )
    p.add_argument(
        "--limit", type=int, default=None,
        help="Cap how many listings to extract this run (useful for cost control).",
    )
    p.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"OpenAI model to use. Default: {DEFAULT_MODEL}.",
    )
    args = p.parse_args()

    n = extract_all(source=args.source, limit=args.limit, model=args.model)
    print(f"Extracted features for {n} listings.")


if __name__ == "__main__":
    main()
