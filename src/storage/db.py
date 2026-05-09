"""SQLite layer.

Three tables, one row per listing, joined on (source, listing_id):

  listings_raw       -- the HTML we fetched, kept verbatim for re-parsing
  listings_parsed    -- the fields a regex/BS4 parse pulled from the HTML
  listings_extracted -- the fields the LLM extracted from the parsed text

Keeping raw HTML separate means we can re-run extraction (parser tweaks,
new LLM prompts) without re-scraping — which is the slow, blockable step.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import DB_PATH


SCHEMA = """
CREATE TABLE IF NOT EXISTS listings_raw (
    source        TEXT NOT NULL,
    listing_id    TEXT NOT NULL,
    url           TEXT NOT NULL,
    fetched_at    TEXT NOT NULL,
    http_status   INTEGER,
    html          TEXT NOT NULL,
    PRIMARY KEY (source, listing_id)
);

CREATE INDEX IF NOT EXISTS idx_raw_fetched_at ON listings_raw(fetched_at);

CREATE TABLE IF NOT EXISTS listings_parsed (
    source         TEXT NOT NULL,
    listing_id     TEXT NOT NULL,
    url            TEXT NOT NULL,
    title          TEXT,
    price_eur      REAL,
    area_m2        REAL,
    rooms          REAL,
    address_text   TEXT,
    neighborhood   TEXT,
    description    TEXT,
    attributes_json TEXT,   -- raw key/value attribute table from listing
    parsed_at      TEXT NOT NULL,
    PRIMARY KEY (source, listing_id),
    FOREIGN KEY (source, listing_id) REFERENCES listings_raw(source, listing_id)
);

CREATE TABLE IF NOT EXISTS listings_extracted (
    source              TEXT NOT NULL,
    listing_id          TEXT NOT NULL,
    floor               INTEGER,
    construction_year   INTEGER,
    renovation_year     INTEGER,
    heating_type        TEXT,
    has_parking         INTEGER,    -- 0/1
    has_elevator        INTEGER,
    has_storage         INTEGER,
    is_furnished        INTEGER,
    energy_class        TEXT,
    bedrooms            INTEGER,
    bathrooms           INTEGER,
    extras_json         TEXT,       -- anything else the LLM returned
    extracted_at        TEXT NOT NULL,
    model               TEXT,
    PRIMARY KEY (source, listing_id),
    FOREIGN KEY (source, listing_id) REFERENCES listings_raw(source, listing_id)
);

CREATE TABLE IF NOT EXISTS listings_geo (
    source        TEXT NOT NULL,
    listing_id    TEXT NOT NULL,
    lat           REAL,
    lon           REAL,
    geocoded_at   TEXT NOT NULL,
    provider      TEXT,
    PRIMARY KEY (source, listing_id)
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path = DB_PATH) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)


def upsert_raw(
    conn: sqlite3.Connection,
    *,
    source: str,
    listing_id: str,
    url: str,
    html: str,
    http_status: int | None = 200,
) -> None:
    conn.execute(
        """
        INSERT INTO listings_raw (source, listing_id, url, fetched_at, http_status, html)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(source, listing_id) DO UPDATE SET
          url = excluded.url,
          fetched_at = excluded.fetched_at,
          http_status = excluded.http_status,
          html = excluded.html
        """,
        (source, listing_id, url, now_iso(), http_status, html),
    )


def upsert_parsed(
    conn: sqlite3.Connection,
    *,
    source: str,
    listing_id: str,
    url: str,
    fields: dict[str, Any],
) -> None:
    payload = {
        "source": source,
        "listing_id": listing_id,
        "url": url,
        "title": fields.get("title"),
        "price_eur": fields.get("price_eur"),
        "area_m2": fields.get("area_m2"),
        "rooms": fields.get("rooms"),
        "address_text": fields.get("address_text"),
        "neighborhood": fields.get("neighborhood"),
        "description": fields.get("description"),
        "attributes_json": json.dumps(
            fields.get("attributes") or {}, ensure_ascii=False
        ),
        "parsed_at": now_iso(),
    }
    conn.execute(
        """
        INSERT INTO listings_parsed (
          source, listing_id, url, title, price_eur, area_m2, rooms,
          address_text, neighborhood, description, attributes_json, parsed_at
        ) VALUES (
          :source, :listing_id, :url, :title, :price_eur, :area_m2, :rooms,
          :address_text, :neighborhood, :description, :attributes_json, :parsed_at
        )
        ON CONFLICT(source, listing_id) DO UPDATE SET
          url = excluded.url,
          title = excluded.title,
          price_eur = excluded.price_eur,
          area_m2 = excluded.area_m2,
          rooms = excluded.rooms,
          address_text = excluded.address_text,
          neighborhood = excluded.neighborhood,
          description = excluded.description,
          attributes_json = excluded.attributes_json,
          parsed_at = excluded.parsed_at
        """,
        payload,
    )


def already_scraped_ids(conn: sqlite3.Connection, source: str) -> set[str]:
    rows = conn.execute(
        "SELECT listing_id FROM listings_raw WHERE source = ?", (source,)
    ).fetchall()
    return {r["listing_id"] for r in rows}


def unextracted_listings(
    conn: sqlite3.Connection,
    *,
    source: str | None = None,
    limit: int | None = None,
) -> list[sqlite3.Row]:
    """Listings that have a parsed row but no extracted row yet.

    Returns the rows we'll feed to the LLM. Source-agnostic by default
    so the extractor can run across Spitogatos + XE in one pass.
    """
    sql = """
        SELECT p.source, p.listing_id, p.url, p.title, p.description,
               p.attributes_json
          FROM listings_parsed p
     LEFT JOIN listings_extracted e
            ON e.source = p.source AND e.listing_id = p.listing_id
         WHERE e.listing_id IS NULL
           AND COALESCE(p.title, p.description) IS NOT NULL
    """
    params: list = []
    if source:
        sql += " AND p.source = ?"
        params.append(source)
    sql += " ORDER BY p.parsed_at"
    if limit:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


def ungeocoded_listings(
    conn: sqlite3.Connection,
    *,
    source: str | None = None,
    limit: int | None = None,
) -> list[sqlite3.Row]:
    """Listings with an address but no geo row yet."""
    sql = """
        SELECT p.source, p.listing_id, p.address_text, p.neighborhood
          FROM listings_parsed p
     LEFT JOIN listings_geo g
            ON g.source = p.source AND g.listing_id = p.listing_id
         WHERE g.listing_id IS NULL
           AND p.address_text IS NOT NULL
           AND TRIM(p.address_text) <> ''
    """
    params: list = []
    if source:
        sql += " AND p.source = ?"
        params.append(source)
    sql += " ORDER BY p.parsed_at"
    if limit:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


def geocode_cache(conn: sqlite3.Connection) -> dict[str, tuple[float, float]]:
    """address_text → (lat, lon) for listings we've already geocoded.

    Lets repeat addresses skip the Nominatim round-trip across runs.
    Returns only non-null coordinates.
    """
    rows = conn.execute(
        """
        SELECT p.address_text AS addr, g.lat AS lat, g.lon AS lon
          FROM listings_geo g
          JOIN listings_parsed p
            ON p.source = g.source AND p.listing_id = g.listing_id
         WHERE g.lat IS NOT NULL AND g.lon IS NOT NULL
           AND p.address_text IS NOT NULL
        """
    ).fetchall()
    return {r["addr"]: (r["lat"], r["lon"]) for r in rows}


def upsert_geo(
    conn: sqlite3.Connection,
    *,
    source: str,
    listing_id: str,
    lat: float | None,
    lon: float | None,
    provider: str = "nominatim",
) -> None:
    conn.execute(
        """
        INSERT INTO listings_geo (source, listing_id, lat, lon, geocoded_at, provider)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(source, listing_id) DO UPDATE SET
          lat = excluded.lat,
          lon = excluded.lon,
          geocoded_at = excluded.geocoded_at,
          provider = excluded.provider
        """,
        (source, listing_id, lat, lon, now_iso(), provider),
    )


def upsert_extracted(
    conn: sqlite3.Connection,
    *,
    source: str,
    listing_id: str,
    fields: dict[str, Any],
    model: str,
) -> None:
    payload = {
        "source": source,
        "listing_id": listing_id,
        "floor": fields.get("floor"),
        "construction_year": fields.get("construction_year"),
        "renovation_year": fields.get("renovation_year"),
        "heating_type": fields.get("heating_type"),
        "has_parking": fields.get("has_parking"),
        "has_elevator": fields.get("has_elevator"),
        "has_storage": fields.get("has_storage"),
        "is_furnished": fields.get("is_furnished"),
        "energy_class": fields.get("energy_class"),
        "bedrooms": fields.get("bedrooms"),
        "bathrooms": fields.get("bathrooms"),
        "extras_json": json.dumps(
            fields.get("extras_json") or {}, ensure_ascii=False
        ),
        "extracted_at": now_iso(),
        "model": model,
    }
    conn.execute(
        """
        INSERT INTO listings_extracted (
          source, listing_id, floor, construction_year, renovation_year,
          heating_type, has_parking, has_elevator, has_storage, is_furnished,
          energy_class, bedrooms, bathrooms, extras_json, extracted_at, model
        ) VALUES (
          :source, :listing_id, :floor, :construction_year, :renovation_year,
          :heating_type, :has_parking, :has_elevator, :has_storage, :is_furnished,
          :energy_class, :bedrooms, :bathrooms, :extras_json, :extracted_at, :model
        )
        ON CONFLICT(source, listing_id) DO UPDATE SET
          floor = excluded.floor,
          construction_year = excluded.construction_year,
          renovation_year = excluded.renovation_year,
          heating_type = excluded.heating_type,
          has_parking = excluded.has_parking,
          has_elevator = excluded.has_elevator,
          has_storage = excluded.has_storage,
          is_furnished = excluded.is_furnished,
          energy_class = excluded.energy_class,
          bedrooms = excluded.bedrooms,
          bathrooms = excluded.bathrooms,
          extras_json = excluded.extras_json,
          extracted_at = excluded.extracted_at,
          model = excluded.model
        """,
        payload,
    )
