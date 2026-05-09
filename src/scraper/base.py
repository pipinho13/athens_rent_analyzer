"""Async scraper base class.

Subclasses fill in three things:
  - SOURCE name (used as a stable key in the DB)
  - search_urls()   : yield search-result page URLs to walk
  - parse_search()  : extract listing URLs from a search-result page HTML
  - parse_listing() : extract structured fields from a listing page HTML

The base class handles the boring parts: launching playwright, polite
randomized delays, retry-on-transient-failure, and saving to SQLite.
"""
from __future__ import annotations

import abc
import asyncio
import random
from dataclasses import dataclass
from typing import AsyncIterator, Iterable

from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    TimeoutError as PWTimeout,
    async_playwright,
)
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import SCRAPE
from src.storage import db
from src.utils.logging import get_logger


@dataclass
class ListingRef:
    """A pointer to a listing we found on a search page."""
    listing_id: str
    url: str


@dataclass
class ParsedListing:
    """What parse_listing() returns. Goes into listings_parsed."""
    listing_id: str
    url: str
    title: str | None = None
    price_eur: float | None = None
    area_m2: float | None = None
    rooms: float | None = None
    address_text: str | None = None
    neighborhood: str | None = None
    description: str | None = None
    attributes: dict | None = None


class BaseScraper(abc.ABC):
    SOURCE: str = "base"  # override
    WAIT_UNTIL: str = "domcontentloaded"  # override; XE needs "networkidle"

    def __init__(self, *, max_pages: int | None = None, resume: bool = True):
        self.max_pages = max_pages
        self.resume = resume
        self.log = get_logger(f"scraper.{self.SOURCE}")

    # ---- subclass contract ----------------------------------------------

    @abc.abstractmethod
    def search_urls(self) -> Iterable[str]:
        """Yield search-result page URLs (paginated)."""

    @abc.abstractmethod
    def parse_search(self, html: str, base_url: str) -> list[ListingRef]:
        """Pull listing references out of one search-result page."""

    @abc.abstractmethod
    def parse_listing(self, html: str, url: str, listing_id: str) -> ParsedListing:
        """Pull structured fields out of one listing page."""

    # ---- driver ---------------------------------------------------------

    async def run(self) -> None:
        db.init_db()
        async with async_playwright() as pw:
            browser, context = await self._launch(pw)
            try:
                await self._scrape(context)
            finally:
                await context.close()
                await browser.close()

    async def _launch(self, pw: Playwright) -> tuple[Browser, BrowserContext]:
        browser = await pw.chromium.launch(headless=SCRAPE.headless)
        context = await browser.new_context(
            user_agent=SCRAPE.user_agent,
            locale="el-GR",
            viewport={"width": 1366, "height": 900},
        )
        context.set_default_navigation_timeout(SCRAPE.nav_timeout_ms)
        # Block heavy assets we don't need — faster, lighter, less noise.
        await context.route(
            "**/*",
            lambda route: (
                route.abort()
                if route.request.resource_type in {"image", "media", "font"}
                else route.continue_()
            ),
        )
        return browser, context

    async def _scrape(self, context: BrowserContext) -> None:
        with db.connect() as conn:
            seen = db.already_scraped_ids(conn, self.SOURCE) if self.resume else set()
        self.log.info("Resume set: %d listings already in DB", len(seen))

        new_count = 0

        for page_idx, search_url in enumerate(self.search_urls()):
            if self.max_pages and page_idx >= self.max_pages:
                break

            self.log.info("Search page %d → %s", page_idx + 1, search_url)
            html = await self._goto_fresh(context, search_url)
            if html is None:
                continue

            refs = self.parse_search(html, search_url)
            self.log.info("  found %d listing refs", len(refs))

            for ref in refs:
                if ref.listing_id in seen:
                    continue
                await self._sleep_polite()
                listing_html = await self._goto_fresh(context, ref.url)
                if listing_html is None:
                    continue
                try:
                    parsed = self.parse_listing(listing_html, ref.url, ref.listing_id)
                except Exception as e:  # parse errors shouldn't kill the run
                    self.log.warning("parse failed for %s: %s", ref.url, e)
                    parsed = ParsedListing(listing_id=ref.listing_id, url=ref.url)

                with db.connect() as conn:
                    db.upsert_raw(
                        conn,
                        source=self.SOURCE,
                        listing_id=ref.listing_id,
                        url=ref.url,
                        html=listing_html,
                    )
                    db.upsert_parsed(
                        conn,
                        source=self.SOURCE,
                        listing_id=ref.listing_id,
                        url=ref.url,
                        fields={
                            "title": parsed.title,
                            "price_eur": parsed.price_eur,
                            "area_m2": parsed.area_m2,
                            "rooms": parsed.rooms,
                            "address_text": parsed.address_text,
                            "neighborhood": parsed.neighborhood,
                            "description": parsed.description,
                            "attributes": parsed.attributes,
                        },
                    )
                seen.add(ref.listing_id)
                new_count += 1
                self.log.info(
                    "  saved %s — %s | %s€ | %sm²",
                    ref.listing_id,
                    (parsed.title or "")[:60],
                    parsed.price_eur,
                    parsed.area_m2,
                )

            await self._sleep_polite()

        self.log.info("Done. %d new listings saved.", new_count)

    # ---- helpers --------------------------------------------------------

    async def _goto_fresh(self, context: BrowserContext, url: str) -> str | None:
        """Open a new page, navigate, return HTML, close the page.

        We allocate a fresh page per navigation so a long run doesn't
        accumulate JS/DOM state and crash the renderer (Chromium has a
        finite tab-lifetime when hammering large React SPAs).
        """
        page = await context.new_page()
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(3),
                wait=wait_exponential(multiplier=2, min=2, max=20),
                retry=retry_if_exception_type((PWTimeout,)),
                reraise=True,
            ):
                with attempt:
                    await page.goto(url, wait_until=self.WAIT_UNTIL)
                    return await page.content()
        except Exception as e:
            self.log.warning("navigation failed for %s: %s", url, e)
            return None
        finally:
            try:
                await page.close()
            except Exception:
                pass

    async def _sleep_polite(self) -> None:
        delay = random.uniform(SCRAPE.min_delay_sec, SCRAPE.max_delay_sec)
        await asyncio.sleep(delay)
