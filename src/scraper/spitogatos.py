"""Spitogatos.gr scraper for Athens rental listings.

Selectors here are best-effort and WILL drift as Spitogatos updates its
markup. When you re-run scraping, eyeball one saved HTML row and confirm
the selectors below still match. The base class persists raw HTML, so
you can re-parse from SQLite without re-fetching.

The scraper takes a deliberately defensive approach to extraction:
multiple fallback strategies (JSON-LD → meta tags → CSS selectors → regex
on text). Listing portals tend to have at least one stable signal even
when the rest changes.
"""
from __future__ import annotations

import json
import re
from typing import Iterable
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from src.scraper.base import BaseScraper, ListingRef, ParsedListing


# Athens-only rental search. The "geo_place_ids" filter on Spitogatos's
# real URL maps to specific municipality IDs; we use the human-friendly
# slug URL since it's stable across redesigns.
SEARCH_BASE = "https://www.spitogatos.gr/en/for_rent-homes/athens-center"

LISTING_ID_RE = re.compile(r"/property/(\d+)")
PRICE_RE = re.compile(r"([\d.,]+)\s*€")
AREA_RE = re.compile(r"([\d.,]+)\s*(?:m²|τ\.μ\.|sq\.?m)", re.IGNORECASE)


class SpitogatosScraper(BaseScraper):
    SOURCE = "spitogatos"

    def __init__(self, *, max_search_pages: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.max_search_pages = max_search_pages

    def search_urls(self) -> Iterable[str]:
        for page_num in range(1, self.max_search_pages + 1):
            yield f"{SEARCH_BASE}?page={page_num}"

    # ---- search-results page -------------------------------------------

    def parse_search(self, html: str, base_url: str) -> list[ListingRef]:
        soup = BeautifulSoup(html, "lxml")
        refs: dict[str, ListingRef] = {}
        # Any anchor whose href contains /property/<digits> is a listing card.
        for a in soup.find_all("a", href=True):
            href = a["href"]
            m = LISTING_ID_RE.search(href)
            if not m:
                continue
            listing_id = m.group(1)
            url = urljoin(base_url, href.split("?")[0])
            refs.setdefault(listing_id, ListingRef(listing_id=listing_id, url=url))
        return list(refs.values())

    # ---- listing detail page -------------------------------------------

    def parse_listing(self, html: str, url: str, listing_id: str) -> ParsedListing:
        soup = BeautifulSoup(html, "lxml")

        # 1) JSON-LD is the most stable signal when present.
        ld = self._extract_jsonld(soup)

        title = ld.get("name") or self._first_text(soup, ["h1"])
        description = ld.get("description") or self._meta(soup, "description")

        price_eur = self._coerce_price(ld.get("price")) or self._find_price(soup)
        area_m2 = self._coerce_float(ld.get("floorSize", {}).get("value")) \
            if isinstance(ld.get("floorSize"), dict) else None
        if area_m2 is None:
            area_m2 = self._find_area(soup)

        rooms = self._coerce_float(ld.get("numberOfRooms"))
        address_text = None
        if isinstance(ld.get("address"), dict):
            addr = ld["address"]
            address_text = ", ".join(
                v for v in (addr.get("streetAddress"), addr.get("addressLocality"))
                if v
            ) or None
        if not address_text:
            address_text = self._first_text(
                soup, [".property-address", "[data-testid='address']"]
            )

        neighborhood = self._neighborhood_from_address(address_text)
        attributes = self._attributes_table(soup)

        return ParsedListing(
            listing_id=listing_id,
            url=url,
            title=title,
            price_eur=price_eur,
            area_m2=area_m2,
            rooms=rooms,
            address_text=address_text,
            neighborhood=neighborhood,
            description=description,
            attributes=attributes,
        )

    # ---- helpers --------------------------------------------------------

    @staticmethod
    def _extract_jsonld(soup: BeautifulSoup) -> dict:
        """Return the first JSON-LD block that looks like a listing/place."""
        for tag in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(tag.string or "")
            except (json.JSONDecodeError, TypeError):
                continue
            blocks = data if isinstance(data, list) else [data]
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                t = block.get("@type", "")
                if isinstance(t, list):
                    t = " ".join(t)
                if any(k in t for k in ("Residence", "Apartment", "Place", "Product", "Offer")):
                    return block
        return {}

    @staticmethod
    def _meta(soup: BeautifulSoup, name: str) -> str | None:
        tag = soup.find("meta", attrs={"name": name}) or soup.find(
            "meta", attrs={"property": f"og:{name}"}
        )
        return tag["content"].strip() if tag and tag.get("content") else None

    @staticmethod
    def _first_text(soup: BeautifulSoup, selectors: list[str]) -> str | None:
        for sel in selectors:
            el = soup.select_one(sel)
            if el and el.get_text(strip=True):
                return el.get_text(strip=True)
        return None

    @staticmethod
    def _find_price(soup: BeautifulSoup) -> float | None:
        # Look in any element whose text contains a € amount; pick the largest
        # plausible monthly rent (filters out per-m² display prices).
        candidates: list[float] = []
        for el in soup.find_all(string=PRICE_RE):
            for raw in PRICE_RE.findall(el):
                val = SpitogatosScraper._coerce_float(raw)
                if val and 100 <= val <= 20_000:
                    candidates.append(val)
        return max(candidates) if candidates else None

    @staticmethod
    def _find_area(soup: BeautifulSoup) -> float | None:
        text = soup.get_text(" ", strip=True)
        m = AREA_RE.search(text)
        return SpitogatosScraper._coerce_float(m.group(1)) if m else None

    @staticmethod
    def _attributes_table(soup: BeautifulSoup) -> dict[str, str]:
        """Spitogatos shows a key/value details table on each listing.
        We grab whatever <dt>/<dd> or label/value pairs we can find."""
        attrs: dict[str, str] = {}
        for dl in soup.find_all("dl"):
            keys = [k.get_text(strip=True) for k in dl.find_all("dt")]
            vals = [v.get_text(strip=True) for v in dl.find_all("dd")]
            for k, v in zip(keys, vals):
                if k and v:
                    attrs[k] = v
        # Generic label/value class pattern as fallback
        for li in soup.select("li"):
            label = li.select_one(".label, .key, .property-label")
            value = li.select_one(".value, .property-value")
            if label and value:
                k = label.get_text(strip=True)
                v = value.get_text(strip=True)
                if k and v:
                    attrs.setdefault(k, v)
        return attrs

    @staticmethod
    def _coerce_float(x) -> float | None:
        if x is None:
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip().replace("€", "").replace(" ", "")
        # Greek/EU formats: "1.250,50" or "1,250.50" or "1250"
        if "," in s and "." in s:
            # last separator is decimal
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", "")
        elif "," in s:
            s = s.replace(".", "").replace(",", ".") if s.count(",") == 1 and len(s.split(",")[-1]) <= 2 else s.replace(",", "")
        try:
            return float(s)
        except ValueError:
            return None

    @staticmethod
    def _coerce_price(x) -> float | None:
        return SpitogatosScraper._coerce_float(x)

    @staticmethod
    def _neighborhood_from_address(address: str | None) -> str | None:
        if not address:
            return None
        # Spitogatos addresses tend to look like "Street, Neighborhood, Athens"
        parts = [p.strip() for p in address.split(",") if p.strip()]
        if len(parts) >= 2:
            return parts[-2] if parts[-1].lower().startswith("athens") else parts[-1]
        return parts[0] if parts else None
