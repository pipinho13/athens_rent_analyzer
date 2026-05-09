"""XE.gr scraper for Greek rental listings.

Two stable signals do most of the work:

  1. URL slug. Every listing URL ends `…/<area-slug>-<price>-<area_m2>`,
     e.g. `…/athhna-mpaknana-450-33` → €450, 33m². So price+area come
     from the URL itself, no parsing needed.
  2. JSON-LD `RealEstateListing` block on the listing page. Gives us
     name, description, floorSize.value, floorLevel, amenityFeature[].

XE is a national portal (Athens isn't selectable from the bare URL we
use), so we scrape rentals nationwide and let neighborhood become a
model feature. If you want Athens-only, filter on `neighborhood` /
`address_text` after extraction.

Use `wait_until="domcontentloaded"`: JSON-LD is server-rendered (SEO
needs it to work without JS), and the search page lists all listing
UUIDs in its initial HTML payload. `load` would also work, but the base
class aborts image/font requests, which prevents the load event from
firing — so `load` would always time out. `networkidle` hangs because
XE's analytics holds long-lived connections open.
"""
from __future__ import annotations

import json
import re
from typing import Iterable
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from src.scraper.base import BaseScraper, ListingRef, ParsedListing


SEARCH_BASE = (
    "https://www.xe.gr/property/results"
    "?transaction_name=rent&item_type=re_residence"
)

# UUIDv4 + slug. The slug is constrained to lowercase ASCII / digits /
# hyphens by XE itself, so this catches the canonical URL only.
LISTING_RE = re.compile(
    r"/property/d/enoikiaseis-katoikion/"
    r"(?P<uuid>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/"
    r"(?P<slug>[a-z0-9\-]+)"
)

# Trailing "<...>-<price>-<area>" portion of the slug. Price/area are
# integer euros and integer m² in XE's slug scheme — no decimals.
SLUG_PRICE_AREA_RE = re.compile(r"-(?P<price>\d+)-(?P<area>\d+)$")


class XeScraper(BaseScraper):
    SOURCE = "xe"
    # Not "load" — we abort image/font requests in BaseScraper, so the
    # load event never fires. The JSON-LD blob and listing UUIDs are both
    # in the server-rendered HTML, which is ready at domcontentloaded.
    WAIT_UNTIL = "domcontentloaded"

    def __init__(self, *, max_search_pages: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.max_search_pages = max_search_pages

    # ---- search-results pagination -------------------------------------

    def search_urls(self) -> Iterable[str]:
        for page_num in range(1, self.max_search_pages + 1):
            yield f"{SEARCH_BASE}&page={page_num}"

    def parse_search(self, html: str, base_url: str) -> list[ListingRef]:
        # Listing URLs only appear in embedded JSON blobs (no real <a>
        # tags), so we regex-scan the raw HTML rather than parse a DOM.
        seen: dict[str, ListingRef] = {}
        for m in LISTING_RE.finditer(html):
            uuid = m.group("uuid")
            slug = m.group("slug")
            url = urljoin(
                base_url,
                f"/property/d/enoikiaseis-katoikion/{uuid}/{slug}",
            )
            seen.setdefault(uuid, ListingRef(listing_id=uuid, url=url))
        return list(seen.values())

    # ---- listing detail page -------------------------------------------

    def parse_listing(self, html: str, url: str, listing_id: str) -> ParsedListing:
        soup = BeautifulSoup(html, "lxml")
        ld = self._extract_realestate_jsonld(soup) or {}
        main = ld.get("mainEntity") or {} if isinstance(ld, dict) else {}

        # Slug-derived price + area (integer-only by XE's conventions)
        slug_data = self._parse_slug(url)

        # Area: prefer JSON-LD (decimal-capable) but fall back to slug
        area_m2 = self._coerce_float(
            (main.get("floorSize") or {}).get("value")
            if isinstance(main, dict) else None
        ) or slug_data.get("area_m2")

        # Rooms is often null in XE's JSON-LD; we'll let the LLM extractor
        # try harder from the description if we care later.
        rooms = self._coerce_float(
            (main.get("numberOfRooms") or {}).get("value")
            if isinstance(main, dict) else None
        )

        attributes = self._amenities_to_dict(main)
        if isinstance(main, dict) and main.get("floorLevel"):
            attributes.setdefault("floorLevel", main["floorLevel"])

        title = ld.get("name") if isinstance(ld, dict) else None
        description = ld.get("description") if isinstance(ld, dict) else None

        address_text = self._extract_address_from_title(title)
        neighborhood = self._neighborhood_from_slug(slug_data.get("location_slug"))

        return ParsedListing(
            listing_id=listing_id,
            url=url,
            title=title,
            price_eur=slug_data.get("price_eur"),
            area_m2=area_m2,
            rooms=rooms,
            address_text=address_text,
            neighborhood=neighborhood,
            description=description,
            attributes=attributes,
        )

    # ---- helpers --------------------------------------------------------

    @staticmethod
    def _extract_realestate_jsonld(soup: BeautifulSoup) -> dict | None:
        """Find the RealEstateListing JSON-LD block, ignoring breadcrumbs."""
        for tag in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(tag.string or "")
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(data, dict) and "RealEstate" in str(data.get("@type", "")):
                return data
        return None

    @staticmethod
    def _parse_slug(url: str) -> dict:
        """Pull (location_slug, price, area) out of the URL slug.

        Returns {price_eur, area_m2, location_slug}. Any field that can't
        be parsed comes back missing.
        """
        m = LISTING_RE.search(url)
        if not m:
            return {}
        slug = m.group("slug")
        out: dict = {}
        pa = SLUG_PRICE_AREA_RE.search(slug)
        if pa:
            out["price_eur"] = float(pa.group("price"))
            out["area_m2"] = float(pa.group("area"))
            out["location_slug"] = slug[: pa.start()]
        else:
            out["location_slug"] = slug
        return out

    @staticmethod
    def _amenities_to_dict(main: dict) -> dict[str, str]:
        """Flatten amenityFeature[] into a key/value attribute dict.

        Each amenity is a string name. Some carry a value after a colon
        ("Όροφος: Ισόγειο"); the rest are presence flags.
        """
        amenities = main.get("amenityFeature", []) if isinstance(main, dict) else []
        out: dict[str, str] = {}
        for item in amenities:
            if not isinstance(item, dict):
                continue
            name = (item.get("name") or "").strip()
            if not name:
                continue
            if ":" in name:
                k, v = name.split(":", 1)
                out[k.strip()] = v.strip()
            else:
                out[name] = "true"
        return out

    @staticmethod
    def _extract_address_from_title(title: str | None) -> str | None:
        """XE titles look like 'Ενοικίαση κατοικίας, Διαμέρισμα 33 τ.μ., Αθήνα'.
        The last comma-separated chunk is usually the city/neighborhood."""
        if not title:
            return None
        parts = [p.strip() for p in title.split(",") if p.strip()]
        if len(parts) >= 2:
            return parts[-1]
        return None

    @staticmethod
    def _neighborhood_from_slug(location_slug: str | None) -> str | None:
        if not location_slug:
            return None
        # Slug uses hyphens; first segment is usually the area name.
        # We keep it raw (transliterated Greek) — the LLM extractor or
        # later normalization can map "athhna" → "Αθήνα" if needed.
        return location_slug.split("-")[0]

    @staticmethod
    def _coerce_float(x) -> float | None:
        if x is None:
            return None
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
