"""Project-wide configuration. Read once, share everywhere."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = DATA_DIR / "athens_rentals.db"
MODELS_DIR = ROOT / "models"

for d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ScrapeConfig:
    min_delay_sec: float = float(os.getenv("SCRAPE_MIN_DELAY_SEC", "3"))
    max_delay_sec: float = float(os.getenv("SCRAPE_MAX_DELAY_SEC", "7"))
    user_agent: str = os.getenv(
        "SCRAPE_USER_AGENT",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    )
    headless: bool = os.getenv("SCRAPE_HEADLESS", "true").lower() == "true"
    nav_timeout_ms: int = 45_000


SCRAPE = ScrapeConfig()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NOMINATIM_USER_AGENT = os.getenv(
    "NOMINATIM_USER_AGENT", "athens-rent-analyzer/0.1"
)
