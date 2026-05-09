"""LLM extraction of structured features from Greek listing text.

Reads rows from `listings_parsed` that don't yet have an entry in
`listings_extracted`, feeds title + description + attribute table to
gpt-4o-mini with strict structured outputs (the response is forced to
match `ListingFeatures`), validates with Pydantic, and writes one row
per listing into `listings_extracted`.

Why structured outputs (not a JSON-mode prompt + regex):
  - The OpenAI SDK turns the Pydantic class into a JSON schema with
    `strict: true`, so the model literally cannot return malformed or
    extra fields. That's a huge reliability win over freeform JSON.
  - The same Pydantic class then validates types on the way in.

Cost note: gpt-4o-mini at the time of writing is roughly $0.15/1M input,
$0.60/1M output. Each listing is ~500 input tokens + ~150 output tokens,
so ~$0.0001/listing. A run over 1000 listings should cost well under $1.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Iterable

from openai import OpenAI
from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import OPENAI_API_KEY
from src.extractor.schema import ListingFeatures
from src.storage import db
from src.utils.logging import get_logger


DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You extract structured features from Greek-language Athens rental "
    "listings. The user gives you a listing's title, description, and "
    "attribute table. You return a JSON object matching the schema.\n\n"
    "Rules:\n"
    "1. If a field is not stated in the listing, return null. Do not guess.\n"
    "2. Map Greek terms to the schema's enum values (e.g. Ισόγειο → "
    "floor 0, Κεντρική θέρμανση → heating_type 'central').\n"
    "3. Years must be 4-digit. If a listing says 'ανακαινισμένο 2020', "
    "set renovation_year=2020. If it says only 'ανακαινισμένο' (no year), "
    "leave renovation_year null.\n"
    "4. Booleans must be true/false/null only — null when not mentioned, "
    "not false.\n"
)


class FeatureExtractor:
    def __init__(self, *, model: str = DEFAULT_MODEL, api_key: str | None = None):
        if not (api_key or OPENAI_API_KEY):
            raise RuntimeError(
                "OPENAI_API_KEY is not set — put it in .env or pass api_key=…"
            )
        self.client = OpenAI(api_key=api_key or OPENAI_API_KEY)
        self.model = model
        self.log = get_logger("extractor")

    # ---- public API -----------------------------------------------------

    def run(
        self,
        *,
        source: str | None = None,
        limit: int | None = None,
    ) -> int:
        """Extract features for every parsed-but-not-extracted listing.

        Returns the number of listings successfully extracted.
        """
        with db.connect() as conn:
            rows = db.unextracted_listings(conn, source=source, limit=limit)
        self.log.info("Extracting features for %d listings", len(rows))

        ok = 0
        for row in rows:
            features = self._extract_one(row)
            if features is None:
                continue
            with db.connect() as conn:
                db.upsert_extracted(
                    conn,
                    source=row["source"],
                    listing_id=row["listing_id"],
                    fields=features.to_db_row(),
                    model=self.model,
                )
            ok += 1
            self.log.info(
                "  [%d/%d] %s/%s — floor=%s heating=%s parking=%s",
                ok, len(rows), row["source"], row["listing_id"],
                features.floor, features.heating_type, features.has_parking,
            )
        return ok

    # ---- internals ------------------------------------------------------

    def _extract_one(self, row: sqlite3.Row) -> ListingFeatures | None:
        user_msg = self._build_user_message(row)
        try:
            return self._call_openai(user_msg)
        except ValidationError as e:
            # Structured outputs make this rare, but defend anyway.
            self.log.warning(
                "validation failed for %s/%s: %s",
                row["source"], row["listing_id"], e,
            )
            return None
        except Exception as e:  # network / rate limit after retries
            self.log.error(
                "OpenAI call failed for %s/%s: %s",
                row["source"], row["listing_id"], e,
            )
            return None

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _call_openai(self, user_msg: str) -> ListingFeatures:
        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            response_format=ListingFeatures,
            temperature=0,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:  # refusal — surface it so retry can do its thing
            refusal = completion.choices[0].message.refusal
            raise RuntimeError(f"model refusal: {refusal}")
        return parsed

    @staticmethod
    def _build_user_message(row: sqlite3.Row) -> str:
        title = row["title"] or ""
        description = row["description"] or ""
        try:
            attrs = json.loads(row["attributes_json"] or "{}")
        except json.JSONDecodeError:
            attrs = {}

        attr_lines = "\n".join(f"- {k}: {v}" for k, v in attrs.items()) or "(none)"
        return (
            f"TITLE:\n{title}\n\n"
            f"DESCRIPTION:\n{description}\n\n"
            f"ATTRIBUTES:\n{attr_lines}"
        )


def extract_all(
    *,
    source: str | None = None,
    limit: int | None = None,
    model: str = DEFAULT_MODEL,
) -> int:
    """Convenience wrapper used by scripts/run_extraction.py."""
    return FeatureExtractor(model=model).run(source=source, limit=limit)
