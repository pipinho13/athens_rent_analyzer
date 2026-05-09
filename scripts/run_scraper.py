"""Run a scraper end-to-end.

Examples:
    python -m scripts.run_scraper --source spitogatos --pages 5
    python -m scripts.run_scraper --source spitogatos --pages 2 --no-resume
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Make `python -m scripts.run_scraper` work when launched from project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scraper import SpitogatosScraper, XeScraper


SCRAPERS = {
    "spitogatos": SpitogatosScraper,
    "xe": XeScraper,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=SCRAPERS.keys(), default="spitogatos")
    p.add_argument(
        "--pages", type=int, default=5,
        help="How many search-result pages to walk.",
    )
    p.add_argument(
        "--no-resume", action="store_true",
        help="Re-fetch listings already in the DB.",
    )
    args = p.parse_args()

    scraper_cls = SCRAPERS[args.source]
    if args.source == "spitogatos":
        scraper = scraper_cls(
            max_search_pages=args.pages,
            resume=not args.no_resume,
        )
    else:
        scraper = scraper_cls(
            max_pages=args.pages,
            resume=not args.no_resume,
        )

    asyncio.run(scraper.run())


if __name__ == "__main__":
    main()
