"""Geocode listing addresses with Nominatim (OpenStreetMap).

Nominatim's usage policy: <=1 req/sec, identifying user agent. We respect
both: geopy's RateLimiter enforces the rate, and we read the UA string
from .env (defaults to a generic project UA).

Two layers of caching, both important when re-running:
  1. Persistent: bootstrap an in-memory dict from listings_geo joined to
     listings_parsed, so addresses we've geocoded before never hit the
     network again — even across runs.
  2. In-run: same dict accumulates new addresses, so two listings on the
     same street only query Nominatim once.

We always anchor queries with ", Athens, Greece" unless the address
already mentions Athens. Spitogatos addresses are usually detailed enough
to resolve, but the suffix prevents Nominatim from picking up an
identically-named street in some other Greek city.
"""
from __future__ import annotations

import sqlite3
from typing import Optional

from geopy.exc import GeocoderServiceError, GeocoderTimedOut
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim

from config import NOMINATIM_USER_AGENT
from src.storage import db
from src.utils.logging import get_logger


# Optional[(lat, lon)] — None means we tried and couldn't resolve. We
# cache failures too, so we don't keep retrying the same dead address.
GeoResult = Optional[tuple[float, float]]


class Geocoder:
    def __init__(self, *, user_agent: str = NOMINATIM_USER_AGENT, min_delay: float = 1.1):
        # Nominatim's policy is "max 1 request per second". 1.1s gives a
        # tiny safety margin against clock drift.
        self.geolocator = Nominatim(user_agent=user_agent, timeout=10)
        self.geocode = RateLimiter(
            self.geolocator.geocode,
            min_delay_seconds=min_delay,
            max_retries=2,
            error_wait_seconds=5.0,
            swallow_exceptions=False,
        )
        self.cache: dict[str, GeoResult] = {}
        self.log = get_logger("geocoder")

    def run(self, *, source: str | None = None, limit: int | None = None) -> int:
        """Geocode every parsed listing without a geo row. Returns count."""
        with db.connect() as conn:
            self.cache.update(db.geocode_cache(conn))
            rows = db.ungeocoded_listings(conn, source=source, limit=limit)

        self.log.info(
            "Geocoding %d listings (cache seeded with %d addresses)",
            len(rows), len(self.cache),
        )

        ok = 0
        for row in rows:
            addr = row["address_text"]
            coords = self._resolve(addr)
            with db.connect() as conn:
                db.upsert_geo(
                    conn,
                    source=row["source"],
                    listing_id=row["listing_id"],
                    lat=coords[0] if coords else None,
                    lon=coords[1] if coords else None,
                )
            if coords:
                ok += 1
                self.log.info(
                    "  [%d] %s/%s — %s → %.5f, %.5f",
                    ok, row["source"], row["listing_id"], addr[:60], *coords,
                )
            else:
                self.log.info(
                    "  ✗ %s/%s — %s (no match)",
                    row["source"], row["listing_id"], addr[:60],
                )
        return ok

    # ---- internals ------------------------------------------------------

    def _resolve(self, address: str) -> GeoResult:
        if address in self.cache:
            return self.cache[address]

        query = address if "athens" in address.lower() else f"{address}, Athens, Greece"
        try:
            location = self.geocode(query, country_codes="gr")
        except (GeocoderTimedOut, GeocoderServiceError) as e:
            self.log.warning("nominatim error for %s: %s", address, e)
            return None  # don't cache transient failures

        coords: GeoResult = (
            (location.latitude, location.longitude) if location else None
        )
        self.cache[address] = coords
        return coords


def geocode_all(*, source: str | None = None, limit: int | None = None) -> int:
    """Convenience wrapper used by scripts/run_geocoding.py."""
    return Geocoder().run(source=source, limit=limit)
