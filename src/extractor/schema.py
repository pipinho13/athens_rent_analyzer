"""Pydantic schema for LLM-extracted listing features.

This single class is used three ways:
  1. As the OpenAI structured-output `response_format` — gpt-4o-mini is
     forced to return JSON matching exactly these fields and types.
  2. As a validator on the way out of the LLM (extra safety even though
     structured outputs are strict).
  3. As the canonical mapping into the `listings_extracted` SQLite table.
     Field names here MUST match column names in db.py.

All fields are Optional and default to None so the model can say "I don't
know" instead of hallucinating. We'd rather have a null than a wrong int.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


HeatingType = Literal[
    "central",      # Κεντρική (building-wide boiler)
    "autonomous",   # Αυτόνομη (per-apartment, usually gas/oil)
    "ac",           # Κλιματιστικά / Α/C only
    "gas",          # Φυσικό αέριο
    "oil",          # Πετρέλαιο
    "none",         # Καμία θέρμανση
    "other",
]

EnergyClass = Literal[
    "A+", "A", "B+", "B", "C", "D", "E", "F", "G",
]


class ListingFeatures(BaseModel):
    """Structured features extracted from a Greek rental listing."""

    floor: Optional[int] = Field(
        default=None,
        description=(
            "Floor number. 0 = ground floor (Ισόγειο). -1 = basement "
            "(Υπόγειο/Ημιυπόγειο). Mezzanine (Ημιόροφος) → 1. Otherwise "
            "the integer of the floor (1ος → 1, 2ος → 2, etc.). "
            "Null if not stated."
        ),
    )
    construction_year: Optional[int] = Field(
        default=None,
        description=(
            "Year the building was originally built (Έτος κατασκευής). "
            "Four-digit year like 1985. Null if not stated."
        ),
    )
    renovation_year: Optional[int] = Field(
        default=None,
        description=(
            "Year of last major renovation (Ανακαίνιση/Ανακαινισμένο). "
            "Four-digit year. Null if the listing only says 'renovated' "
            "without a year, or if not mentioned."
        ),
    )
    heating_type: Optional[HeatingType] = Field(
        default=None,
        description=(
            "Type of heating. Map Greek: Κεντρική→central, Αυτόνομη→autonomous, "
            "Φυσικό αέριο→gas, Πετρέλαιο→oil, Κλιματιστικά→ac, Καμία→none. "
            "Use 'other' for heat pumps / fireplaces / unusual systems. "
            "Null if not mentioned."
        ),
    )
    has_parking: Optional[bool] = Field(
        default=None,
        description="True if a parking spot (θέση στάθμευσης / πάρκινγκ) is included.",
    )
    has_elevator: Optional[bool] = Field(
        default=None,
        description="True if the building has an elevator (ασανσέρ).",
    )
    has_storage: Optional[bool] = Field(
        default=None,
        description="True if a storage room (αποθήκη) is included.",
    )
    is_furnished: Optional[bool] = Field(
        default=None,
        description="True if the apartment is furnished (επιπλωμένο).",
    )
    energy_class: Optional[EnergyClass] = Field(
        default=None,
        description=(
            "Greek energy efficiency rating (Ενεργειακή κλάση), A+ through G. "
            "Null if not stated."
        ),
    )
    bedrooms: Optional[int] = Field(
        default=None,
        description=(
            "Number of bedrooms (υπνοδωμάτια). Note Greek listings often "
            "report total rooms (δωμάτια) instead — only fill this if "
            "bedrooms are stated separately."
        ),
    )
    bathrooms: Optional[int] = Field(
        default=None,
        description="Number of bathrooms (μπάνια), including WCs.",
    )
    # NOTE: no `extras` map here on purpose. OpenAI strict structured
    # outputs don't allow free-form dict[str, str]. The raw amenity
    # key/value pairs are already captured in listings_parsed.attributes_json
    # by the scraper's JSON-LD extraction, so we don't lose any signal.

    def to_db_row(self) -> dict:
        """Convert to the column shape of listings_extracted."""
        def b(x: Optional[bool]) -> Optional[int]:
            return None if x is None else int(x)

        return {
            "floor": self.floor,
            "construction_year": self.construction_year,
            "renovation_year": self.renovation_year,
            "heating_type": self.heating_type,
            "has_parking": b(self.has_parking),
            "has_elevator": b(self.has_elevator),
            "has_storage": b(self.has_storage),
            "is_furnished": b(self.is_furnished),
            "energy_class": self.energy_class,
            "bedrooms": self.bedrooms,
            "bathrooms": self.bathrooms,
            "extras_json": None,
        }
