# Athens Rent Analyzer

An end-to-end pipeline that scrapes Greek rental listings from XE.gr,
uses GPT-4o-mini to extract structured features from Greek free text,
geocodes addresses with OpenStreetMap, trains an XGBoost model to
predict price per m², and serves an interactive Streamlit dashboard
with SHAP explanations.

Built as a personal data-science / ML project — not for redistribution.

![EDA dashboard](docs/dashboard_eda.png)

---

## What it does

```
   XE.gr (rentals)
        │
        ▼
 ┌──────────────────┐
 │  Playwright      │  Polite async scraping with retries.
 │  scraper         │  Saves raw HTML + a first pass of fields
 └────────┬─────────┘  parsed from JSON-LD into SQLite.
          │
          ▼
 ┌──────────────────┐
 │  GPT-4o-mini     │  OpenAI structured outputs against a
 │  extractor       │  Pydantic schema. Pulls floor, heating,
 └────────┬─────────┘  energy class, etc. from Greek text.
          │
          ▼
 ┌──────────────────┐
 │  Nominatim       │  Free OSM geocoder, rate-limited at
 │  geocoder        │  1 req/sec, with persistent address cache.
 └────────┬─────────┘
          │
          ▼
 ┌──────────────────┐
 │  XGBoost +       │  Predicts log(price/m²). SHAP TreeExplainer
 │  SHAP            │  pre-built for fast inference.
 └────────┬─────────┘
          │
          ▼
 ┌──────────────────┐
 │  Streamlit       │  EDA page (distributions + map).
 │  dashboard       │  Fair-price page (input → prediction
 └──────────────────┘  + SHAP breakdown of "why").
```

Each stage writes to its own SQLite table, so any stage can be
re-run without redoing the work of earlier stages.

---

## Project layout

```
athens-rent-analyzer/
├── config.py                 # paths, scrape/geocode env knobs
├── requirements.txt
├── .env.example              # copy to .env
├── data/
│   └── athens_rentals.db     # SQLite (gitignored)
├── models/
│   ├── xgboost.joblib        # trained model
│   ├── shap_explainer.joblib # pre-built SHAP TreeExplainer
│   ├── linear_regression.joblib  # Ridge baseline
│   └── metrics.json          # held-out test scores
├── src/
│   ├── scraper/
│   │   ├── base.py           # async scraper base class
│   │   ├── xe.py             # XE.gr implementation (works)
│   │   └── spitogatos.py     # Spitogatos impl (blocked by Imperva)
│   ├── extractor/
│   │   ├── schema.py         # ListingFeatures Pydantic model
│   │   └── llm_extractor.py  # OpenAI structured-output runner
│   ├── geocoding/
│   │   └── geocoder.py       # Nominatim + rate limiter + cache
│   ├── storage/
│   │   └── db.py             # SQLite schema + helpers
│   └── modeling/
│       ├── features.py       # join parsed+extracted+geo into a dataset
│       ├── train.py          # Ridge baseline + XGBoost + SHAP
│       └── predict.py        # inference + SHAP for the dashboard
├── scripts/
│   ├── run_scraper.py
│   ├── run_extraction.py
│   ├── run_geocoding.py
│   └── train_model.py
├── app/
│   └── streamlit_app.py      # dashboard
└── tests/
```

---

## Prerequisites

- **Python 3.10 or newer.** numpy 2.x and pandas 2.x require it. On
  macOS, `brew install python@3.12` works; this project was developed
  against 3.12.6.
- **OpenAI API key.** GPT-4o-mini is used for feature extraction;
  budget ~$0.0001/listing (under $1 per 10,000 listings).
- **Free disk space.** Playwright's Chromium is ~150 MB; the venv with
  all deps is ~700 MB.

---

## Setup

```bash
# 1. Create a Python 3.10+ virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install Python deps
pip install -U pip
pip install -r requirements.txt

# 3. Install the Chromium binary Playwright will drive
playwright install chromium

# 4. Configure secrets
cp .env.example .env
# Edit .env and put your OPENAI_API_KEY
# Also set NOMINATIM_USER_AGENT to include a contact email
# (OSM's usage policy requires identifying who you are).
```

The `.env` file is gitignored. **Never paste a real API key into chat
or commit it** — rotate immediately if you do.

---

## End-to-end pipeline

Every step below writes to a different SQLite table. They are
idempotent: re-running only processes rows the previous step hasn't
touched.

```bash
# 1. Scrape listings (default: 5 search pages, ~170 listings, ~10 min)
python -m scripts.run_scraper --source xe --pages 5

# 2. Extract structured features with GPT-4o-mini (~5 min for 170 rows)
python -m scripts.run_extraction

# 3. Geocode addresses via Nominatim (~3 min, rate-limited)
python -m scripts.run_geocoding

# 4. Train both models (Ridge baseline + XGBoost + SHAP). <1 min.
python -m scripts.train_model

# 5. Open the dashboard
streamlit run app/streamlit_app.py
# → http://localhost:8501
```

---

## Step-by-step

### 1. Scraping (`src/scraper/`)

The scraper is async Playwright + BeautifulSoup with:

- **Polite delays** — random 3–7s between every page fetch
  (configurable via `SCRAPE_MIN_DELAY_SEC` / `SCRAPE_MAX_DELAY_SEC` in
  `.env`).
- **Retries with exponential backoff** — Tenacity catches navigation
  timeouts and retries up to 3 times.
- **Resume by listing ID** — re-running the scraper skips listings
  already present in `listings_raw`.
- **Fresh page per navigation** — Chromium tabs accumulate JS/DOM state
  on hydrated React sites and crash after ~60 navigations on the same
  tab. The base class allocates a new tab per request and closes it on
  exit.
- **Resource blocking** — image, font, and media requests are aborted
  in the route handler to keep traffic light. (This is why
  `wait_until="load"` would hang — those resources never finish; we use
  `domcontentloaded` instead.)

```bash
# Default: 5 search pages of XE rentals
python -m scripts.run_scraper --source xe --pages 5

# More aggressive run (longer wall time, more data)
python -m scripts.run_scraper --source xe --pages 20

# Re-scrape from scratch (ignore resume cache)
python -m scripts.run_scraper --source xe --pages 2 --no-resume
```

#### Why XE and not Spitogatos?

The original goal was Spitogatos.gr, but it's protected by
**Imperva Advanced Bot Protection** (the "Pardon Our Interruption"
challenge page). Imperva fingerprints the browser and runs JS
challenges, blocking automated access by design. Bypassing it would
constitute active circumvention of access controls, which is a ToS
violation and arguably an anti-circumvention-law issue in some
jurisdictions. The Spitogatos scraper code is left in the repo for
reference but does not work in practice.

XE.gr returns clean HTML to Playwright with no detection wall.

#### What gets stored

Each listing produces:

- `listings_raw.html` — the verbatim HTML response. Letting parsing/LLM
  steps run against this without re-fetching is the whole point of
  storing it.
- `listings_parsed.{title, price_eur, area_m2, rooms, address_text,
  neighborhood, description, attributes_json}` — fields parsed from the
  page's JSON-LD `RealEstateListing` block plus the URL slug. The slug
  itself encodes price + area (e.g. `…/voyliagmenh-kavoyri-1300-85` →
  €1300, 85 m²).

### 2. LLM feature extraction (`src/extractor/`)

```bash
# Extract everything not yet extracted (default)
python -m scripts.run_extraction

# Cost-cap a run
python -m scripts.run_extraction --limit 50

# Try a different model
python -m scripts.run_extraction --model gpt-4o-mini
```

The extractor reads from `listings_parsed`, sends `title +
description + attributes_json` to GPT-4o-mini, and validates the
response against [`ListingFeatures`](src/extractor/schema.py). Results
land in `listings_extracted`.

The Pydantic class is used three ways:
1. As the OpenAI **`response_format`** with `strict: true`. The model
   literally cannot return malformed JSON or unknown fields.
2. As a **post-validation guard** if anything slips through.
3. As the canonical mapping into the SQLite columns.

#### Extracted fields

| Field | Type | Notes |
|---|---|---|
| `floor` | int | 0 = ground (Ισόγειο), -1 = basement, mezzanine = 1 |
| `construction_year` | int | 4-digit year |
| `renovation_year` | int | only if a year is given, not just "renovated" |
| `heating_type` | enum | `central` / `autonomous` / `ac` / `gas` / `oil` / `none` / `other` |
| `has_parking`, `has_elevator`, `has_storage`, `is_furnished` | bool | null when not stated (not false) |
| `energy_class` | enum | `A+` … `G` |
| `bedrooms`, `bathrooms` | int | bedrooms only when stated separately from total rooms |

`null` is preferred over a guess. XGBoost handles NaNs natively, so
empty fields don't reduce sample size.

#### Cross-source consistency

By design, the LLM is **source-agnostic**: it reads from the
normalized `listings_parsed` table and writes to a single
`listings_extracted` schema. If both XE and Spitogatos scrapers were
running, their extracted features would be perfectly comparable —
per-site differences only exist in the HTML parsers, which run before
the LLM.

#### Cost note

GPT-4o-mini at typical token sizes works out to **~$0.0001 per
listing** — about $1 per 10,000 listings.

### 3. Geocoding (`src/geocoding/`)

```bash
python -m scripts.run_geocoding
python -m scripts.run_geocoding --limit 100
```

Uses geopy's Nominatim client with `RateLimiter(min_delay_seconds=1.1)`.
Nominatim's usage policy mandates ≤1 req/sec and a unique identifying
user agent — both are respected.

Two layers of caching:
- **Persistent**: on startup, the in-memory address-to-coords map is
  seeded from `listings_geo` joined to `listings_parsed`. Addresses
  already resolved are never re-queried, even across runs.
- **Within-run**: two listings on the same street only hit Nominatim
  once.

Queries are anchored with `, Athens, Greece` and `country_codes="gr"`
to avoid false positives.

Expected hit rate on a typical XE batch is **~80%**. Misses are mostly
short address strings ("Βάρη", "Καλύβια Θορικού") that don't pin down
a unique geographic feature.

### 4. Modeling (`src/modeling/`)

```bash
python -m scripts.train_model
```

The trainer:

1. Loads a join of `listings_parsed + listings_extracted + listings_geo`
   filtered to listings with both `price_eur` and `area_m2` and a
   `price/m²` in **[2, 100] €**. (Filters out scams, typos, and Mykonos
   vacation rentals.)
2. Builds the feature matrix:
   - **Numerics**: `area_m2, rooms, floor, construction_year,
     renovation_year, bedrooms, bathrooms, lat, lon`
   - **Booleans**: `has_parking, has_elevator, has_storage, is_furnished`
   - **One-hot categoricals**: `neighborhood, heating_type, energy_class, source`
3. Targets `log(price / area)`. The log transform tames the long tail
   so MAE isn't dominated by luxury outliers.
4. Trains two models:
   - **Ridge baseline** (alpha=1.0). Plain `LinearRegression` overfits
     catastrophically with ~85 features on ~130 rows — predictions
     overflow when exponentiated. Ridge keeps the baseline finite.
   - **XGBoost** with early stopping (n_estimators=600,
     learning_rate=0.05, max_depth=6).
5. Builds and pickles a SHAP **TreeExplainer**. The dashboard loads
   it once at startup so per-prediction SHAP is instant.

Outputs:
- `models/linear_regression.joblib` (Ridge model + feature names + metrics)
- `models/xgboost.joblib` (XGBoost model + feature names + metrics)
- `models/shap_explainer.joblib` (TreeExplainer, ready for `predict.py`)
- `models/metrics.json` (held-out test scores for both)

#### Reading the metrics

| Metric | Meaning |
|---|---|
| `mae_eur_per_m2` | Mean absolute error on the original €/m² scale. The interpretable headline number. |
| `r2_log` | R² on the log scale (what we trained on). |
| `r2_eur_per_m2` | R² on the original scale, penalizing big absolute misses. |

A negative R² on Ridge with this small a dataset is expected —
high-dimension OLS can't extract signal from 85 mostly-zero one-hot
columns over 130 rows. XGBoost wins easily because it ignores
non-informative splits.

#### Indicative numbers (5-page XE scrape, 165 modelable rows)

| Model | MAE | R² |
|---|---|---|
| Ridge | €4.62/m² | −0.28 |
| **XGBoost** | **€2.92/m²** | **0.39** |

R²=0.39 means the model explains ~40% of price-per-m² variance, with
typical predictions within €3/m² of true value. To push R² above 0.6,
target 500+ rows; for production-quality predictions, 1000+.

### 5. Streamlit dashboard (`app/`)

```bash
streamlit run app/streamlit_app.py
# → http://localhost:8501
```

Two pages, switchable from the sidebar:

![Fair-price form filled out and predicted](docs/dashboard_prediction.png)

#### EDA

- Top-line metrics: listing count, median €/m², median price, median area.
- Histograms of price/m² and area.
- Top-25 neighborhoods bar chart (median €/m² with listing-count tooltip).
- Plotly scatter map of geocoded listings, colored by €/m² (clipped to
  the 5th–95th percentile so a single Mykonos listing doesn't wash out
  the rest).

#### Fair-price checker

- A form for entering listing features (asking price, area, rooms,
  floor, year, neighborhood, heating, energy class, amenity flags).
- On submit:
  - The model's predicted €/m² and total €.
  - Asking vs predicted, with a +/-% delta.
  - A SHAP bar chart explaining which features pushed the prediction
    up (red) or down (blue), expressed as a percentage effect on the
    predicted €/m².
  - Test-set MAE shown so the user knows how much trust to put in the
    point estimate.

> **Caveat:** the neighborhood dropdown shows transliterated slugs
> (`athhna`, `glyfada`, `voyla`…) because that's how XE encodes them
> in URLs. There's no slug → Greek display-name mapping yet.

---

## Database schema

All persistence is one local SQLite file: `data/athens_rentals.db`.
Every table is keyed on `(source, listing_id)`.

| Table | Purpose | Written by |
|---|---|---|
| `listings_raw` | verbatim HTML — re-parsing is free | scraper |
| `listings_parsed` | first-pass fields from JSON-LD + slug | scraper |
| `listings_extracted` | LLM-extracted structured features | extractor |
| `listings_geo` | lat/lon from Nominatim | geocoder |

Raw HTML is stored separately so:
- Parser tweaks can re-run against `listings_raw` without rescraping.
- New LLM prompts can re-extract from `listings_parsed` without
  re-parsing.

---

## Configuration knobs

All settings live in `.env`:

```ini
OPENAI_API_KEY=sk-...

# Scraper politeness
SCRAPE_MIN_DELAY_SEC=3
SCRAPE_MAX_DELAY_SEC=7
SCRAPE_USER_AGENT=Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) ...
SCRAPE_HEADLESS=true

# Nominatim policy compliance
NOMINATIM_USER_AGENT=athens-rent-analyzer/0.1 (you@example.com)
```

If you see XE returning fewer listings or the renderer crashing,
**increase the delays** before doing anything else.

---

## Known issues, fixes applied, and gotchas

A few non-obvious problems came up during build-out, all now fixed in
the code. Documented here so future debugging starts in the right place:

| Symptom | Cause | Fix |
|---|---|---|
| Spitogatos returns 2.7 KB "Pardon Our Interruption" page | Imperva ABP bot protection | Switched to XE.gr |
| `wait_until="networkidle"` hangs | XE's analytics holds long-lived connections open | Use `domcontentloaded` |
| `wait_until="load"` times out | Base class aborts image/font requests, so the load event never fires | Use `domcontentloaded` |
| "Page crashed" cascading after ~60 navigations | Chromium tab accumulates state, OOMs on hydrated React pages | Allocate a fresh page per `goto`, close on exit |
| `TypeError: Client.__init__() got an unexpected keyword argument 'proxies'` | `openai==1.54` predates `httpx==0.28` (which renamed `proxies` → `proxy`) | Pinned `openai>=2.0` |
| OpenAI 400: "Invalid schema for response_format … Extra required key 'extras'" | OpenAI strict structured outputs reject open-ended `dict[str, str]` | Removed `extras` field; loose attributes already live in `attributes_json` |
| `LinearRegression` predictions overflow when exponentiated | 85 features over 130 rows, no regularization | Switched baseline to `Ridge` |

---

## Re-running individual stages

The pipeline is graph-shaped, not linear. For example, after improving
the LLM prompt, you only need to re-run extraction:

```bash
# Don't re-scrape, don't re-geocode. Just re-extract.
sqlite3 data/athens_rentals.db "DELETE FROM listings_extracted;"
python -m scripts.run_extraction
python -m scripts.train_model
```

To completely start over with the same listings:

```bash
sqlite3 data/athens_rentals.db <<'SQL'
DELETE FROM listings_extracted;
DELETE FROM listings_geo;
SQL
rm -f models/*.joblib models/metrics.json
python -m scripts.run_extraction
python -m scripts.run_geocoding
python -m scripts.train_model
```

To rescrape (rare — the raw HTML rarely needs refreshing):

```bash
rm -f data/athens_rentals.db
python -m scripts.run_scraper --source xe --pages 5
```

---

## Politeness and legal notes

- The defaults (3–7s delays, image/font blocking, polite UA) target a
  small personal-use crawl. **Crank delays up if XE responds with 429s
  or unusual page content.**
- Don't redistribute scraped data. The point of this project is local
  data analysis, not building a competing listing service.
- Nominatim's usage policy explicitly forbids "heavy" use of their
  shared service. The 1.1 s delay and identifying user agent in
  `.env` are the bare minimum for compliance. If you scale this up,
  switch to a self-hosted Nominatim or a commercial geocoder.

---

## Quickstart

```bash
# one-time
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env  # add OPENAI_API_KEY

# every run
python -m scripts.run_scraper    --source xe --pages 5
python -m scripts.run_extraction
python -m scripts.run_geocoding
python -m scripts.train_model
streamlit run app/streamlit_app.py
```
