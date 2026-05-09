"""Geocode listings whose address has not been resolved yet.

Examples:
    python -m scripts.run_geocoding
    python -m scripts.run_geocoding --source spitogatos --limit 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.geocoding.geocoder import geocode_all


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["spitogatos", "xe"], default=None)
    p.add_argument(
        "--limit", type=int, default=None,
        help="Cap how many listings to geocode this run (rate-limited at ~1/sec).",
    )
    args = p.parse_args()

    n = geocode_all(source=args.source, limit=args.limit)
    print(f"Geocoded {n} listings.")


if __name__ == "__main__":
    main()
