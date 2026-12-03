import csv
import html
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal

from dotenv import load_dotenv

_SOL_DIR = Path(__file__).resolve().parent
load_dotenv(_SOL_DIR / ".env")
load_dotenv(_SOL_DIR.parent / ".env")

import jsonschema
from gaik.software_components.extractor import (
    DataExtractor,
    ExtractionRequirements,
    FieldSpec,
)
from gaik.software_components.llm import get_llm_config
from gaik.software_components.RAG.embedder import Embedder
from gaik.software_components.RAG.vector_store import VectorStore
from gaik.software_components.transcriber import Transcriber
from pydantic import BaseModel, Field, model_validator

from build_index import (
    APPROVED_JSON,
    BASE_DIR,
    DEFAULT_PERSIST_PATH,
    REF_DIR,
    SAMPLE_INPUTS_DIR,
    SAMPLE_OUTPUTS_DIR,
    TEMPLATES_DIR,
    approved_record_to_document,
    ensure_index_ready,
)

# ---------------------------------------------------------------------------
# Reference data loaders
# ---------------------------------------------------------------------------


def load_categories() -> list[dict[str, Any]]:
    return json.loads((REF_DIR / "product_categories.json").read_text(encoding="utf-8"))


def load_conditions() -> dict[str, dict[str, Any]]:
    return json.loads((REF_DIR / "conditions.json").read_text(encoding="utf-8"))


def load_pricing_rules() -> dict[str, Any]:
    return json.loads((REF_DIR / "pricing_rules.json").read_text(encoding="utf-8"))


def load_product_record_schema() -> dict[str, Any]:
    return json.loads((REF_DIR / "product_record_schema.json").read_text(encoding="utf-8"))


def load_label_template() -> dict[str, Any]:
    return json.loads(
        (TEMPLATES_DIR / "price_label_template.json").read_text(encoding="utf-8")
    )


def load_stores() -> list[dict[str, Any]]:
    with (REF_DIR / "stores.csv").open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_sample_transcripts() -> list[dict[str, Any]]:
    jsonl_path = SAMPLE_INPUTS_DIR / "voice_transcripts.jsonl"
    items: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


CATEGORIES_LIST = load_categories()
CATEGORIES_BY_CODE: dict[str, dict[str, Any]] = {c["category_code"]: c for c in CATEGORIES_LIST}
CONDITIONS_MAP = load_conditions()
PRICING_RULES = load_pricing_rules()
PRODUCT_RECORD_SCHEMA = load_product_record_schema()
STORES_LIST = load_stores()
STORES_BY_ID: dict[str, dict[str, Any]] = {s["store_id"]: s for s in STORES_LIST}

# ---------------------------------------------------------------------------
# Exact Schema-Aligned Enums & Pydantic Models
# ---------------------------------------------------------------------------

CategoryCode = Literal[
    "VAA-NAI-TAK",
    "VAA-NAI-NEU",
    "VAA-NAI-MEK",
    "VAA-NAI-HOU",
    "VAA-MIE-TAK",
    "VAA-MIE-PAI",
    "VAA-MIE-HOU",
    "VAA-LAS",
    "KEN",
    "AST-KAH",
    "AST-LAU",
    "AST-LAS",
    "KEI",
    "KIR-ROM",
    "KIR-LAS",
    "KIR-TIE",
    "MED",
    "ELE-PIE",
    "ELE-VIH",
    "LEL",
    "KOT",
    "SIS",
    "HUO-PIE",
    "HUO-ISO",
    "URH",
    "LAU",
]

ConditionGrade = Literal[
    "uusi",
    "erinomainen",
    "hyvä",
    "kohtalainen",
    "huono",
]

RouteType = Literal[
    "sell",
    "textile_recycling",
    "disposal",
    "manager_approval",
]

PriceSourceType = Literal[
    "employee",
    "ai_recommendation_accepted",
    "ai_recommendation_adjusted",
]

_CATEGORY_GUIDE_STR = "; ".join(
    f"{c['category_code']} = {c['name_fi']} ({c['name_en']})" for c in CATEGORIES_LIST
)

_SAFETY_DISPOSAL_KEYWORDS = (
    "turvaistuin",
    "turvakaukalo",
    "car seat",
    "bilbarnstol",
    "pinnasänky",
    "crib",
    "spjälsäng",
    "kypärä",
    "helmet",
    "hjälm",
    "kosmetiikka",
    "cosmetic",
    "meikki",
)


class ProductAttributes(BaseModel):
    """Closed structured attributes matching all category attribute keys in product_categories.json."""

    size: str | None = Field(
        default=None,
        description="Adult clothing, textile, or general size (e.g. '40', 'L', '32/32', 'M', '38')",
    )
    size_cm: str | None = Field(
        default=None,
        description="Children's clothing size in cm (e.g. '104', '116')",
    )
    size_eu: str | None = Field(
        default=None,
        description="Shoe size (or collar size if applicable), e.g. '39', '42'",
    )
    color: str | None = Field(
        default=None,
        description="Primary color in Finnish (e.g. 'tummansininen', 'punainen', 'musta', 'kirkas')",
    )
    material: str | None = Field(
        default=None,
        description="Material in Finnish (e.g. 'villa', 'puuvilla', 'koivu', 'hopea', 'nahka')",
    )
    season: str | None = Field(
        default=None,
        description="Season if seasonal item: 'talvi' (winter), 'kesä' (summer), or 'välikausi' (mid-season)",
    )
    series: str | None = Field(
        default=None,
        description="Product/design series or pattern (e.g. 'Paratiisi', 'Aalto', '24h Avec', 'Unikko', 'Tuulikki', 'Kånken')",
    )
    quantity: int | None = Field(
        default=None,
        description="Number of pieces if sold as a set or multi-pack (e.g. 6, 4, 2); None or 1 for single item",
    )
    author: str | None = Field(
        default=None,
        description="Book author if applicable (e.g. 'Sofi Oksanen')",
    )
    title: str | None = Field(
        default=None,
        description="Book title if applicable (e.g. 'Puhdistus', 'Tatu ja Patu Helsingissä')",
    )
    language: str | None = Field(
        default=None,
        description="Book/media content language in Finnish (e.g. 'suomi', 'ruotsi', 'englanti')",
    )
    format: str | None = Field(
        default=None,
        description="Book or media format (e.g. 'pokkari', 'kovakantinen', 'vinyyli LP', 'CD', 'DVD')",
    )
    artist_or_title: str | None = Field(
        default=None,
        description="Music/movie artist and title for MED category (e.g. 'Eppu Normaali - Aku Ankkaa')",
    )
    model: str | None = Field(
        default=None,
        description="Model identifier (e.g. 'KB741', '501', 'Jakkara 60')",
    )
    tested: bool | None = Field(
        default=None,
        description="For electronics: True if tested and working, False if explicitly not tested ('en ole testannut'), None if not mentioned",
    )
    complete: bool | None = Field(
        default=None,
        description="For toys/games/puzzles: True if complete, False if pieces may be missing / open bag / incomplete ('en tiedä onko kaikki palat tallessa'), None if not mentioned",
    )
    age: str | None = Field(
        default=None,
        description="Age recommendation or group for children's items/toys if mentioned",
    )
    dimensions_cm: str | None = Field(
        default=None,
        description="Dimensions or height/weight detail (e.g. '15 cm / 150 mm', '1 kg')",
    )
    type: str | None = Field(
        default=None,
        description="Specific item subtype (e.g. 'nastalenkkarit', 'toppatakki', 'palapeli 1000 palaa', 'turvaistuin')",
    )

    def to_clean_dict(self, brand: str | None = None, category_code: str | None = None) -> dict[str, Any]:
        raw = {k: v for k, v in self.model_dump().items() if v is not None and v != ""}
        if brand and category_code in CATEGORIES_BY_CODE:
            if "brand" in CATEGORIES_BY_CODE[category_code].get("attributes", []):
                raw.setdefault("brand", brand)
        return raw


class DonatedProduct(BaseModel):
    """Structured donated item extracted from employee voice input."""

    category_code: CategoryCode | None = Field(
        default=None,
        description=(
            "Exact category code from product_categories.json, or None ONLY if impossible to tell. "
            f"Allowed codes: {_CATEGORY_GUIDE_STR}. "
            "Note: decorative vases like Aalto-maljakko map to AST-LAS; bluetooth speakers, headphones, "
            "TVs and audio gear map to ELE-VIH (small kitchen/home appliances like coffee makers/blenders map to ELE-PIE); "
            "jewelry/watches/backpacks/hats map to LAU."
        ),
    )
    title_fi: str = Field(
        description=(
            "Concise Finnish item title suitable for a price label (aim <= 32 chars), "
            "e.g. 'Iittala Aalto-maljakko 150mm', 'Reima talvihaalari 104', 'Hugo Boss kauluspaita 41'. "
            "Always translate into Finnish even if spoken in English or Swedish."
        )
    )
    description_fi: str | None = Field(
        default=None,
        description="Brief factual Finnish summary of condition notes, defects, untested status, or included parts mentioned.",
    )
    brand: str | None = Field(
        default=None,
        description=(
            "Brand name normalized to canonical spelling (e.g. 'Arabia', 'Iittala', 'Marimekko', "
            "'Kalevala Koru', 'Artek', 'Fjällräven', 'Levi\\'s', 'H&M', 'Reima', 'Sony'), or None if unbranded."
        ),
    )
    condition: ConditionGrade | None = Field(
        default=None,
        description=(
            "Condition grade ONLY when physical wear/condition is stated or clearly described in the transcript: "
            "'uusi' (new with tags / laput kiinni / nyskick), "
            "'erinomainen' (excellent / uudenveroinen / virheetön / ei lohkeamia erinomainen), "
            "'hyvä' (good / siisti / ehjä / muuten hyvä / näyttää hyvältä / käytetty yksi talvi nastat tallessa), "
            "'kohtalainen' (fair / vähän kulunut / maalijälkiä), "
            "'huono' (poor / reikä / rikkinäinen / nyppyyntynyt ja hihassa reikä). "
            "IMPORTANT: Return None if physical wear/condition is NOT mentioned at all (e.g. speaker ONLY says untested/missing charger or open puzzle bag)!"
        ),
    )
    attributes: ProductAttributes = Field(
        default_factory=ProductAttributes,
        description="Category-specific item attributes explicitly mentioned by the speaker.",
    )
    label_notes: list[str] = Field(
        default_factory=list,
        description=(
            "Special notes to print on the sticker per chain rules: "
            "'Testaamaton / Untested' if electronics not tested; "
            "'Puutteellinen' if puzzle/game completeness is uncertain or incomplete."
        ),
    )
    route: RouteType = Field(
        default="sell",
        description=(
            "Routing decision: ONLY use 'disposal' for safety-prohibited items (children's car seats/turvaistuin, "
            "cribs/pinnasänky, helmets/kypärä, cosmetics); ONLY use 'textile_recycling' for clothing in 'huono' condition (holes/tears); "
            "use 'sell' for all sellable items including untested electronics and incomplete puzzles!"
        ),
    )
    employee_stated_price_eur: float | None = Field(
        default=None,
        description="Price in EUR ONLY if the speaker explicitly named a price in the transcript; None otherwise.",
    )
    needs_review: bool = Field(
        default=False,
        description="Flagged True when critical pricing attributes are missing or special routing applies.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Critical attributes missing from the spoken input.",
    )

    @model_validator(mode="after")
    def _validate_pricing_readiness_and_rules(self) -> "DonatedProduct":
        missing: list[str] = []

        if not self.title_fi or not self.title_fi.strip():
            missing.append("title_fi")
        if self.category_code is None:
            missing.append("category_code")
        if self.condition is None:
            missing.append("condition")

        # Normalize brand "—" to None
        if self.brand and self.brand.strip() in {"—", "-", "ei merkkiä", "unbranded", "none"}:
            self.brand = None

        # Deterministic safety disposal & routing rules check (special rules #2-#5, #7)
        combined_text = " ".join(
            filter(
                None,
                [
                    self.title_fi,
                    self.description_fi,
                    self.attributes.type,
                ],
            )
        ).lower()

        is_safety_disposal = any(kw in combined_text for kw in _SAFETY_DISPOSAL_KEYWORDS)
        if is_safety_disposal:
            self.route = "disposal"
        elif (
            self.category_code
            and self.category_code.startswith("VAA")
            and (self.condition == "huono" or "reikä" in combined_text)
        ):
            if self.condition is None and "reikä" in combined_text:
                self.condition = "huono"
                if "condition" in missing:
                    missing.remove("condition")
            self.route = "textile_recycling"
        else:
            # Untested electronics, incomplete games, or missing fields stay route='sell'
            # (manager_approval is promoted deterministically only when price > 150 EUR)
            self.route = "sell"

        # Deterministic untested electronics rule check (special rule #2)
        notes = list(dict.fromkeys(n.strip() for n in self.label_notes if n and n.strip()))
        if self.category_code in {"ELE-PIE", "ELE-VIH"}:
            if any(
                phrase in combined_text
                for phrase in ("testaamaton", "ei testattu", "en ole testannut", "untested", "not tested")
            ):
                self.attributes.tested = False
            if self.attributes.tested is False:
                if "Testaamaton / Untested" not in notes:
                    notes.append("Testaamaton / Untested")
            elif self.attributes.tested is None:
                missing.append("attributes.tested")

        # Deterministic incomplete games/puzzles rule check (special rule #3)
        if self.category_code == "LEL" and self.attributes.complete is False:
            if "Puutteellinen" not in notes:
                notes.append("Puutteellinen")

        self.label_notes = notes
        # Merge any model-supplied missing_fields with deterministic ones
        all_missing = list(dict.fromkeys([*missing, *(m for m in self.missing_fields if m in missing)]))
        self.missing_fields = all_missing

        # Deterministic needs_review gate
        if (
            bool(self.missing_fields)
            or self.route != "sell"
            or (self.category_code in {"ELE-PIE", "ELE-VIH"} and self.attributes.tested is not True)
            or (self.category_code == "LEL" and self.attributes.complete is False)
        ):
            self.needs_review = True
        else:
            self.needs_review = False

        return self


class PriceRecommendation(BaseModel):
    """AI-assisted price recommendation grounded in chain rules, sales history, and market benchmarks."""

    suggested_price_eur: float = Field(
        description=(
            "Recommended charity store price in EUR rounded to chain price endings "
            "(below 10 EUR -> nearest 0.50; 10-50 EUR -> nearest 1.00; above 50 EUR -> nearest 5.00). "
            "Use 0.0 if item route is 'disposal' or 'textile_recycling'."
        )
    )
    min_price_eur: float = Field(
        description="Reasonable lower bound in EUR for quick sell-through (0.0 if not for resale)."
    )
    max_price_eur: float = Field(
        description="Reasonable upper bound in EUR for charity store pricing (0.0 if not for resale)."
    )
    rationale: str = Field(
        description=(
            "Clear, concise explanation (2-4 sentences) citing the applicable chain formula/special rules, "
            "retrieved 2026 historical sales outcomes, and second-hand market reference benchmarks."
        )
    )


class ComparableHit(BaseModel):
    """Single retrieved RAG chunk with cosine similarity score."""

    source_type: str
    score: float
    content: str
    metadata: dict[str, Any]


class PipelineResult(BaseModel):
    """Complete result returned by the Option 2 Voice + AI Pricing pipeline."""

    transcript: str
    raw_transcript: str | None = None
    store_id: str
    product: DonatedProduct
    recommendation: PriceRecommendation
    formula_anchor: dict[str, Any]
    comparables: dict[str, list[ComparableHit]]

    @model_validator(mode="after")
    def _enforce_high_value_approval(self) -> "PipelineResult":
        max_auto = float(PRICING_RULES["max_price_without_approval_eur"])
        if self.recommendation.suggested_price_eur > max_auto:
            if self.product.route == "sell":
                self.product.route = "manager_approval"
            self.product.needs_review = True
        return self


# ---------------------------------------------------------------------------
# ExtractionRequirements for GAIK DataExtractor
# ---------------------------------------------------------------------------

DONATED_PRODUCT_REQUIREMENTS = ExtractionRequirements(
    use_case_name="salvation_army_donated_product_extraction",
    fields=[
        FieldSpec(
            field_name="category_code",
            field_type="str",
            description="Category code from product_categories.json, or None if unknown",
            nullable=True,
            enum=[c["category_code"] for c in CATEGORIES_LIST],
        ),
        FieldSpec(
            field_name="title_fi",
            field_type="str",
            description="Concise Finnish product title for the 50x30mm label",
            nullable=False,
        ),
        FieldSpec(
            field_name="description_fi",
            field_type="str",
            description="Short Finnish description of item details and defects",
            nullable=True,
        ),
        FieldSpec(
            field_name="brand",
            field_type="str",
            description="Canonical brand name if mentioned, else None",
            nullable=True,
        ),
        FieldSpec(
            field_name="condition",
            field_type="str",
            description="Condition grade ONLY if mentioned or described, else None",
            nullable=True,
            enum=list(CONDITIONS_MAP.keys()),
        ),
        FieldSpec(
            field_name="label_notes",
            field_type="list[str]",
            description="Mandatory label notes such as 'Testaamaton / Untested' or 'Puutteellinen'",
            nullable=False,
        ),
        FieldSpec(
            field_name="route",
            field_type="str",
            description="Item route: sell, textile_recycling, disposal, or manager_approval",
            nullable=False,
            enum=["sell", "textile_recycling", "disposal", "manager_approval"],
            default="sell",
            has_explicit_default=True,
        ),
        FieldSpec(
            field_name="employee_stated_price_eur",
            field_type="float",
            description="Employee stated EUR price if spoken, else None",
            nullable=True,
        ),
        FieldSpec(
            field_name="needs_review",
            field_type="bool",
            description="Whether human review is required",
            nullable=False,
            default="false",
            has_explicit_default=True,
        ),
        FieldSpec(
            field_name="missing_fields",
            field_type="list[str]",
            description="Missing critical attributes",
            nullable=False,
        ),
    ],
)

PRICE_RECOMMENDATION_REQUIREMENTS = ExtractionRequirements(
    use_case_name="salvation_army_price_recommendation",
    fields=[
        FieldSpec(
            field_name="suggested_price_eur",
            field_type="float",
            description="Suggested price in EUR rounded to chain price endings",
            nullable=False,
        ),
        FieldSpec(
            field_name="min_price_eur",
            field_type="float",
            description="Minimum recommended price in EUR",
            nullable=False,
        ),
        FieldSpec(
            field_name="max_price_eur",
            field_type="float",
            description="Maximum recommended price in EUR",
            nullable=False,
        ),
        FieldSpec(
            field_name="rationale",
            field_type="str",
            description="Concise rationale citing rules, historical sales, and market benchmarks",
            nullable=False,
        ),
    ],
)


# ---------------------------------------------------------------------------
# Deterministic Pricing Formula Helpers (from pricing_rules.json)
# ---------------------------------------------------------------------------


def round_to_price_ending(price: float) -> float:
    """Apply chain price endings: <10 -> nearest 0.50, 10-50 -> nearest 1.00, >50 -> nearest 5.00."""
    if price <= 0:
        return 0.0
    if price < 10.0:
        return round(price * 2.0) / 2.0
    if price <= 50.0:
        return float(round(price))
    return float(round(price / 5.0) * 5)


def resolve_brand_tier(brand: str | None) -> tuple[str, float]:
    if not brand:
        return "basic", float(PRICING_RULES["brand_tier_factor"]["basic"])
    b_lower = brand.strip().lower()
    for tier, brands in PRICING_RULES["brand_tiers"].items():
        for candidate in brands:
            if candidate.lower() == b_lower or (
                len(candidate) >= 4 and candidate.lower() in b_lower
            ):
                return tier, float(PRICING_RULES["brand_tier_factor"][tier])
    return "basic", float(PRICING_RULES["brand_tier_factor"]["basic"])


def resolve_season_factor(
    product: DonatedProduct,
    registration_month: int | None = None,
) -> tuple[str, float]:
    month = registration_month or datetime.now().month
    season_cfg = PRICING_RULES["season_factor"]
    winter_months = set(season_cfg["winter_items_in_season_months"])
    summer_months = set(season_cfg["summer_items_in_season_months"])

    season_hint = (product.attributes.season or "").lower()
    combined = f"{product.title_fi} {product.description_fi or ''} {product.attributes.type or ''}".lower()

    is_winter = "talvi" in season_hint or any(
        w in combined for w in ("talvi", "toppatakki", "untuvatakki", "nastalenkkarit", "pipo")
    )
    is_summer = "kesä" in season_hint or any(
        w in combined for w in ("kesä", "shortsit", "sandaalit", "hellemekko")
    )

    if is_winter:
        if month in winter_months:
            return "winter_in_season", float(season_cfg["in_season"])
        return "winter_off_season", float(season_cfg["off_season"])
    if is_summer:
        if month in summer_months:
            return "summer_in_season", float(season_cfg["in_season"])
        return "summer_off_season", float(season_cfg["off_season"])
    return "neutral", 1.0


def compute_formula_anchor(
    product: DonatedProduct,
    store_id: str,
    registration_month: int | None = None,
) -> dict[str, Any]:
    """Compute the deterministic chain-rule baseline price before market/RAG adjustments."""
    if product.route in {"disposal", "textile_recycling"}:
        return {
            "applicable": False,
            "formula_price_eur": 0.0,
            "explanation": f"Item routed to '{product.route}' — not accepted for retail sale.",
        }

    cat = product.category_code
    if not cat or cat not in PRICING_RULES["base_price_eur"]:
        return {
            "applicable": False,
            "formula_price_eur": None,
            "explanation": "Category missing; deterministic base price cannot be computed yet.",
        }

    base = float(PRICING_RULES["base_price_eur"][cat])
    cond_key = product.condition or "hyvä"
    cond_factor = float(PRICING_RULES["condition_factor"].get(cond_key, 1.0))
    brand_tier, brand_factor = resolve_brand_tier(product.brand)

    store_info = STORES_BY_ID.get(store_id, {})
    zone = store_info.get("price_zone", "B")
    zone_factor = float(PRICING_RULES["zone_factor"].get(zone, 1.0))

    season_label, season_factor = resolve_season_factor(product, registration_month)

    raw_single = base * cond_factor * brand_factor * zone_factor * season_factor
    modifiers: list[str] = []

    qty = product.attributes.quantity
    if qty and qty > 1:
        raw_total = raw_single * qty * 0.8
        modifiers.append(f"set_quantity({qty} x 0.8)")
    else:
        raw_total = raw_single

    if product.category_code in {"ELE-PIE", "ELE-VIH"} and product.attributes.tested is False:
        raw_total *= 0.5
        modifiers.append("untested_electronics(x0.5)")

    if product.category_code == "LEL" and product.attributes.complete is False:
        raw_total *= 0.5
        modifiers.append("incomplete_game_or_puzzle(x0.5)")

    rounded = max(float(PRICING_RULES["min_price_eur"]), round_to_price_ending(raw_total))

    return {
        "applicable": True,
        "category_code": cat,
        "base_price_eur": base,
        "condition_used": cond_key,
        "condition_assumed": product.condition is None,
        "condition_factor": cond_factor,
        "brand_tier": brand_tier,
        "brand_factor": brand_factor,
        "price_zone": zone,
        "zone_factor": zone_factor,
        "season_status": season_label,
        "season_factor": season_factor,
        "special_modifiers": modifiers,
        "unrounded_eur": round(raw_total, 2),
        "formula_price_eur": rounded,
    }


# ---------------------------------------------------------------------------
# Core Pipeline Functions (Transcription, Extraction, RAG, Approval)
# ---------------------------------------------------------------------------


def get_openai_llm_config() -> dict[str, Any]:
    return get_llm_config("openai")


def transcribe_audio_file(
    audio_path: str | Path,
    config: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Transcribe a .wav recording (Finnish, English, or Swedish) with GAIK Transcriber."""
    cfg = config or get_openai_llm_config()
    transcriber = Transcriber(
        api_config=cfg,
        output_dir=BASE_DIR / "transcriber_workspace",
        enhanced_transcript=True,
        language="auto",
        default_prompt=(
            "Salvation Army (Pelastusarmeijan kirpputori) charity store employee describing a "
            "donated second-hand item in Finnish, English, or Swedish (brands like Iittala, Arabia, "
            "Marimekko, Reima, Fjällräven, Kalevala Koru, Artek, Moccamaster, Icebug, Luhta)."
        ),
    )
    res = transcriber.transcribe(audio_path)
    clean_text = (res.enhanced_transcript or res.raw_transcript or "").strip()
    raw_text = (res.raw_transcript or clean_text).strip()
    return clean_text, raw_text


def extract_donated_product(
    transcript: str,
    config: dict[str, Any] | None = None,
    extractor: DataExtractor | None = None,
) -> DonatedProduct:
    """Extract schema-aligned DonatedProduct from transcript using GAIK DataExtractor."""
    cfg = config or get_openai_llm_config()
    ext = extractor or DataExtractor(config=cfg)

    user_prompt = (
        "Extract structured donated item details from the charity store employee's spoken transcript. "
        "Rules:\n"
        "1. Extract ONLY facts explicitly stated or clearly described in the transcript; do NOT guess missing condition or sizes.\n"
        "2. Always write title_fi and description_fi in concise Finnish (translating from English or Swedish if needed).\n"
        "3. Map category_code strictly to the closest allowed code in product_categories.json "
        "(note: Iittala Aalto-maljakko is AST-LAS in the chain's market price table; backpacks/jewelry/hats are LAU).\n"
        "4. If physical wear/condition is NOT described at all (e.g. only 'untested' or 'bag was open'), leave condition as null so human review is triggered.\n"
        "5. Apply special routing rules: children's car seats/turvaistuin, cribs, helmets, cosmetics -> route='disposal'; "
        "clothing in 'huono' condition (holes/tears) -> route='textile_recycling'."
    )

    extracted_list = ext.extract(
        extraction_model=DonatedProduct,
        requirements=DONATED_PRODUCT_REQUIREMENTS,
        user_requirements=user_prompt,
        documents=[transcript],
    )
    prod_dict = extracted_list[0]
    # Ensure transcript-level untested cues are captured even if description_fi omitted them
    t_lower = transcript.lower()
    if prod_dict.get("category_code") in {"ELE-PIE", "ELE-VIH"}:
        attrs = prod_dict.get("attributes") or {}
        if attrs.get("tested") is None and any(
            kw in t_lower for kw in ("en ole testannut", "ei testattu", "testaamaton", "not tested", "untested")
        ):
            attrs["tested"] = False
            prod_dict["attributes"] = attrs
    return DonatedProduct.model_validate(prod_dict)


def retrieve_comparables(
    product: DonatedProduct,
    transcript: str,
    store_id: str,
    vector_store: VectorStore | None = None,
    embedder: Embedder | None = None,
    config: dict[str, Any] | None = None,
    top_k_sales: int = 5,
    top_k_rules: int = 4,
    top_k_market: int = 4,
) -> dict[str, list[ComparableHit]]:
    """Retrieve top matching comparables across sales_history, pricing_rule, and market_reference."""
    cfg = config or get_openai_llm_config()
    vs = vector_store or ensure_index_ready(DEFAULT_PERSIST_PATH)
    emb = embedder or Embedder(
        config=cfg,
        model=cfg.get("embedding_model") or "text-embedding-3-small",
    )

    cat_info = CATEGORIES_BY_CODE.get(product.category_code or "", {})
    store_info = STORES_BY_ID.get(store_id, {})
    attrs_dict = product.attributes.to_clean_dict(product.brand, product.category_code)
    attrs_str = ", ".join(f"{k}={v}" for k, v in attrs_dict.items())

    query_parts = [
        f"Item: {product.title_fi}",
        f"Category: {product.category_code or ''} {cat_info.get('name_fi', '')} {cat_info.get('name_en', '')}",
        f"Brand: {product.brand or 'unbranded'}",
        f"Condition: {product.condition or 'unknown'}",
        f"Attributes: {attrs_str}" if attrs_str else "",
        f"Store: {store_id} zone {store_info.get('price_zone', '')}",
        f"Transcript: {transcript}",
    ]
    query_text = " | ".join(p for p in query_parts if p)
    query_vec = emb.embed_query(query_text)

    def _to_hits(raw_hits: list[tuple[Any, float]], source_type: str) -> list[ComparableHit]:
        return [
            ComparableHit(
                source_type=source_type,
                score=round(float(score), 4),
                content=doc.page_content,
                metadata=dict(doc.metadata or {}),
            )
            for doc, score in raw_hits
        ]

    # 1. Sales history (prefer same category_code + include any live_approved matches)
    sales_raw: list[tuple[Any, float]] = []
    seen_sales_ids: set[str] = set()

    if product.category_code:
        live_cat = vs.search(
            query_vec,
            top_k=2,
            filters={
                "source_type": "sales_history",
                "category_code": product.category_code,
                "origin": "live_approved",
            },
        )
        for doc, sc in live_cat:
            doc_id = str(doc.metadata.get("document_id", doc.page_content))
            if doc_id not in seen_sales_ids and sc >= 0.45:
                seen_sales_ids.add(doc_id)
                sales_raw.append((doc, sc))

        cat_sales = vs.search(
            query_vec,
            top_k=top_k_sales,
            filters={"source_type": "sales_history", "category_code": product.category_code},
        )
        for doc, sc in cat_sales:
            doc_id = str(doc.metadata.get("document_id", doc.page_content))
            if doc_id not in seen_sales_ids:
                seen_sales_ids.add(doc_id)
                sales_raw.append((doc, sc))

    if len(sales_raw) < top_k_sales:
        broad_sales = vs.search(
            query_vec,
            top_k=top_k_sales,
            filters={"source_type": "sales_history"},
        )
        for doc, sc in broad_sales:
            doc_id = str(doc.metadata.get("document_id", doc.page_content))
            if doc_id not in seen_sales_ids:
                seen_sales_ids.add(doc_id)
                sales_raw.append((doc, sc))

    sales_raw.sort(key=lambda x: x[1], reverse=True)
    sales_hits = _to_hits(sales_raw[:top_k_sales], "sales_history")

    # 2. Pricing rules (guarantee category base rule if category known + semantic special/tier rules)
    rules_raw: list[tuple[Any, float]] = []
    seen_rule_ids: set[str] = set()
    if product.category_code:
        cat_rule = vs.search(
            query_vec,
            top_k=1,
            filters={"source_type": "pricing_rule", "category_code": product.category_code},
        )
        for doc, sc in cat_rule:
            doc_id = str(doc.metadata.get("document_id", doc.page_content))
            seen_rule_ids.add(doc_id)
            rules_raw.append((doc, sc))

    broad_rules = vs.search(
        query_vec,
        top_k=top_k_rules + 2,
        filters={"source_type": "pricing_rule"},
    )
    for doc, sc in broad_rules:
        doc_id = str(doc.metadata.get("document_id", doc.page_content))
        if doc_id not in seen_rule_ids:
            seen_rule_ids.add(doc_id)
            rules_raw.append((doc, sc))

    rules_hits = _to_hits(rules_raw[:top_k_rules], "pricing_rule")

    # 3. Market reference prices (combine category-matched benchmarks + top semantic matches)
    market_raw: list[tuple[Any, float]] = []
    seen_market_ids: set[str] = set()
    if product.category_code:
        cat_mkt = vs.search(
            query_vec,
            top_k=2,
            filters={"source_type": "market_reference", "category_code": product.category_code},
        )
        for doc, sc in cat_mkt:
            doc_id = str(doc.metadata.get("document_id", doc.page_content))
            seen_market_ids.add(doc_id)
            market_raw.append((doc, sc))

    broad_mkt = vs.search(
        query_vec,
        top_k=top_k_market + 2,
        filters={"source_type": "market_reference"},
    )
    for doc, sc in broad_mkt:
        doc_id = str(doc.metadata.get("document_id", doc.page_content))
        if doc_id not in seen_market_ids:
            seen_market_ids.add(doc_id)
            market_raw.append((doc, sc))

    market_raw.sort(key=lambda x: x[1], reverse=True)
    market_hits = _to_hits(market_raw[:top_k_market], "market_reference")

    return {
        "sales_history": sales_hits,
        "pricing_rule": rules_hits,
        "market_reference": market_hits,
    }


def _match_market_floor(
    product: DonatedProduct,
    market_hits: list[ComparableHit],
) -> dict[str, Any] | None:
    """Check if the top retrieved market_reference row matches this product's brand & item type."""
    if not market_hits or not product.category_code:
        return None

    prod_brand = (product.brand or "").strip().lower()
    title_words = set(
        re.findall(
            r"[a-zäöå0-9]{4,}",
            f"{product.title_fi} {product.attributes.series or ''} {product.attributes.model or ''} {product.attributes.type or ''}".lower(),
        )
    )

    for hit in market_hits:
        m = hit.metadata
        if m.get("category_code") != product.category_code:
            continue
        ref_brand = str(m.get("brand") or "").strip().lower()
        brand_matches = (
            (not prod_brand and ref_brand in {"", "—"})
            or (bool(prod_brand) and (prod_brand in ref_brand or ref_brand in prod_brand))
        )
        if not brand_matches:
            continue

        item_text = str(m.get("item") or "").lower()
        item_words = set(re.findall(r"[a-zäöå0-9]{4,}", item_text))
        overlap = title_words & item_words
        if hit.score >= 0.56 or bool(overlap):
            low = float(m["typical_resale_low_eur"])
            high = float(m["typical_resale_high_eur"])
            adj_floor = low
            qty = product.attributes.quantity
            if qty and qty > 1 and "kpl" not in item_text:
                adj_floor = low * qty * 0.8
            if product.category_code in {"ELE-PIE", "ELE-VIH"} and product.attributes.tested is False:
                adj_floor *= 0.5
            if product.category_code == "LEL" and product.attributes.complete is False:
                adj_floor *= 0.5
            return {
                "matched_item": f"{m.get('brand', '—')} – {m.get('item', '')}",
                "typical_resale_low_eur": low,
                "typical_resale_high_eur": high,
                "effective_floor_eur": round_to_price_ending(adj_floor),
                "similarity": hit.score,
            }
    return None


def generate_price_recommendation(
    product: DonatedProduct,
    transcript: str,
    store_id: str,
    comparables: dict[str, list[ComparableHit]],
    formula_anchor: dict[str, Any],
    config: dict[str, Any] | None = None,
    extractor: DataExtractor | None = None,
) -> PriceRecommendation:
    """Extract structured PriceRecommendation grounded in RAG comparables and chain rules."""
    if product.route in {"disposal", "textile_recycling"}:
        reason = (
            "Tuotetta ei hyväksytä myyntiin turvallisuusohjeen vuoksi (ohjataan hävitettäväksi / disposal)."
            if product.route == "disposal"
            else "Huonokuntoisia vaatteita ei myydä myymälässä ketjun säännön mukaisesti (ohjataan poistotekstiiliin / textile_recycling)."
        )
        return PriceRecommendation(
            suggested_price_eur=0.0,
            min_price_eur=0.0,
            max_price_eur=0.0,
            rationale=reason,
        )

    market_floor = _match_market_floor(product, comparables.get("market_reference", []))
    if market_floor is not None:
        formula_anchor["matched_market_benchmark"] = market_floor

    cfg = config or get_openai_llm_config()
    ext = extractor or DataExtractor(config=cfg)
    store_info = STORES_BY_ID.get(store_id, {})

    def _fmt_hits(hits: list[ComparableHit]) -> str:
        if not hits:
            return "  (none)"
        return "\n".join(f"  - [sim={h.score:.3f}] {h.content}" for h in hits)

    context_doc = (
        f"STORE CONTEXT: {store_id} – {store_info.get('store_name', '')} "
        f"(City: {store_info.get('city', '')}, Price Zone: {store_info.get('price_zone', 'B')}), "
        f"Registration Date: {datetime.now().strftime('%Y-%m-%d')}\n\n"
        f"EMPLOYEE TRANSCRIPT:\n{transcript}\n\n"
        f"EXTRACTED ITEM ATTRIBUTES:\n{json.dumps(product.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        f"DETERMINISTIC CHAIN FORMULA & MARKET FLOOR ANCHOR:\n{json.dumps(formula_anchor, ensure_ascii=False, indent=2)}\n\n"
        f"RETRIEVED CHAIN PRICING RULES:\n{_fmt_hits(comparables.get('pricing_rule', []))}\n\n"
        f"RETRIEVED SECOND-HAND MARKET BENCHMARKS:\n{_fmt_hits(comparables.get('market_reference', []))}\n\n"
        f"RETRIEVED 2026 HISTORICAL STORE SALES:\n{_fmt_hits(comparables.get('sales_history', []))}\n"
    )

    pricing_prompt = (
        "Recommend an optimal EUR resale price (suggested_price_eur, min_price_eur, max_price_eur, rationale) "
        "for this donated item at a Salvation Army charity store in Finland.\n"
        "Follow chain pricing rules strictly:\n"
        "1. Start from formula_price_eur (base_price x condition x brand x zone x season, plus x0.8 for multi-item sets, "
        "x0.5 for untested electronics, x0.5 for incomplete games/puzzles).\n"
        "2. Special Rule #6 (Market Price Floor): If matched_market_benchmark is present in the anchor (meaning the item matches "
        "a row in reference_market_prices.csv), recommend AT LEAST matched_market_benchmark.effective_floor_eur "
        "(and slightly above the low floor if condition is 'erinomainen' or 'uusi').\n"
        "3. Cross-check 2026 Historical Store Sales (sold vs unsold items and days on shelf) to calibrate min_price_eur and max_price_eur.\n"
        "4. Round suggested_price_eur, min_price_eur, and max_price_eur using official endings: "
        "<10 EUR to nearest 0.50; 10-50 EUR to nearest 1.00; >50 EUR to nearest 5.00. Minimum price is 1.00 EUR.\n"
        "5. Write rationale clearly citing the formula factors, matching market benchmark (if any), and comparable sales."
    )

    rec_list = ext.extract(
        extraction_model=PriceRecommendation,
        requirements=PRICE_RECOMMENDATION_REQUIREMENTS,
        user_requirements=pricing_prompt,
        documents=[context_doc],
    )
    rec = PriceRecommendation.model_validate(rec_list[0])

    # Deterministic rounding, market floor & bounds post-check
    min_allowed = float(PRICING_RULES["min_price_eur"])
    floor_eur = (
        max(min_allowed, float(market_floor["effective_floor_eur"]))
        if market_floor is not None
        else min_allowed
    )
    rec.suggested_price_eur = max(floor_eur, round_to_price_ending(rec.suggested_price_eur))
    rec.min_price_eur = max(min_allowed, round_to_price_ending(min(rec.min_price_eur, rec.suggested_price_eur)))
    rec.max_price_eur = max(rec.suggested_price_eur, round_to_price_ending(rec.max_price_eur))

    # Special rule #7: suggested price > 150 EUR requires store manager approval
    if rec.suggested_price_eur > float(PRICING_RULES["max_price_without_approval_eur"]):
        if product.route == "sell":
            product.route = "manager_approval"
        product.needs_review = True

    return rec


def run_pricing_pipeline(
    *,
    transcript: str | None = None,
    audio_path: str | Path | None = None,
    store_id: str = "S01",
    vector_store: VectorStore | None = None,
    embedder: Embedder | None = None,
    extractor: DataExtractor | None = None,
    config: dict[str, Any] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Run the full Option 2 pipeline from audio or transcript to PriceRecommendation."""
    cfg = config or get_openai_llm_config()
    ext = extractor or DataExtractor(config=cfg)
    vs = vector_store or ensure_index_ready(DEFAULT_PERSIST_PATH)
    emb = embedder or Embedder(
        config=cfg,
        model=cfg.get("embedding_model") or "text-embedding-3-small",
    )

    raw_transcript: str | None = None
    if audio_path is not None:
        if progress_callback:
            progress_callback("Transcribing voice recording with GAIK Transcriber...")
        clean_transcript, raw_transcript = transcribe_audio_file(audio_path, config=cfg)
    elif transcript is not None and transcript.strip():
        clean_transcript = transcript.strip()
    else:
        raise ValueError("Provide either 'transcript' or 'audio_path'.")

    if progress_callback:
        progress_callback("Extracting schema-aligned product attributes with GAIK DataExtractor...")
    product = extract_donated_product(clean_transcript, config=cfg, extractor=ext)

    if progress_callback:
        progress_callback("Searching persistent Chroma RAG store (sales history, rules, market benchmarks)...")
    comparables = retrieve_comparables(
        product=product,
        transcript=clean_transcript,
        store_id=store_id,
        vector_store=vs,
        embedder=emb,
        config=cfg,
    )

    formula_anchor = compute_formula_anchor(product, store_id=store_id)

    if progress_callback:
        progress_callback("Generating grounded EUR price recommendation...")
    recommendation = generate_price_recommendation(
        product=product,
        transcript=clean_transcript,
        store_id=store_id,
        comparables=comparables,
        formula_anchor=formula_anchor,
        config=cfg,
        extractor=ext,
    )

    return PipelineResult(
        transcript=clean_transcript,
        raw_transcript=raw_transcript,
        store_id=store_id,
        product=product,
        recommendation=recommendation,
        formula_anchor=formula_anchor,
        comparables=comparables,
    )


# ---------------------------------------------------------------------------
# Human-in-the-Loop Approval, Schema Validation & Live Chroma Re-Indexing
# ---------------------------------------------------------------------------


def _next_product_id(store_id: str, existing_records: list[dict[str, Any]]) -> str:
    """Generate sequential ID matching ^PA-S\\d{2}-\\d{8}$."""
    if not re.match(r"^S\d{2}$", store_id):
        raise ValueError(f"Invalid store_id '{store_id}'; expected format S01..S14.")
    max_seq = 0
    prefix = f"PA-{store_id}-"
    for rec in existing_records:
        pid = str(rec.get("product_id", ""))
        if pid.startswith(prefix):
            tail = pid[len(prefix) :]
            if tail.isdigit():
                max_seq = max(max_seq, int(tail))
    return f"PA-{store_id}-{max_seq + 1:08d}"


def load_approved_records(approved_path: Path = APPROVED_JSON) -> list[dict[str, Any]]:
    if not approved_path.exists():
        return []
    try:
        data = json.loads(approved_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def approve_and_index(
    *,
    store_id: str,
    category_code: str,
    title_fi: str,
    condition: str,
    final_price_eur: float,
    recommended_price_eur: float | None,
    registered_by: str = "E101",
    description_fi: str | None = None,
    brand: str | None = None,
    attributes: dict[str, Any] | None = None,
    label_notes: list[str] | None = None,
    route: str = "sell",
    input_mode: str = "voice+ai",
    price_source_override: str | None = None,
    approved_path: Path = APPROVED_JSON,
    vector_store: VectorStore | None = None,
    embedder: Embedder | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Validate and save an employee-approved product record to approved_records.json
    (strictly conforming to product_record_schema.json) AND immediately index it
    into the live Chroma vector store.
    """
    existing = load_approved_records(approved_path)
    product_id = _next_product_id(store_id, existing)

    if price_source_override in {"employee", "ai_recommendation_accepted", "ai_recommendation_adjusted"}:
        price_source = price_source_override
    elif recommended_price_eur is None:
        price_source = "employee"
    elif abs(float(final_price_eur) - float(recommended_price_eur)) < 0.01:
        price_source = "ai_recommendation_accepted"
    else:
        price_source = "ai_recommendation_adjusted"

    registered_at = datetime.now().astimezone().isoformat(timespec="seconds")

    record: dict[str, Any] = {
        "product_id": product_id,
        "store_id": store_id,
        "category_code": category_code,
        "title_fi": title_fi.strip(),
        "condition": condition,
        "recommended_price_eur": (
            round(float(recommended_price_eur), 2) if recommended_price_eur is not None else None
        ),
        "final_price_eur": round(float(final_price_eur), 2),
        "price_source": price_source,
        "label_notes": [n.strip() for n in (label_notes or []) if n and n.strip()],
        "route": route,
        "input_mode": input_mode,
        "registered_at": registered_at,
        "registered_by": registered_by.strip() or "E101",
    }

    if description_fi and description_fi.strip():
        record["description_fi"] = description_fi.strip()
    if brand and brand.strip() and brand.strip() != "—":
        record["brand"] = brand.strip()
    clean_attrs = {
        k: v
        for k, v in (attributes or {}).items()
        if v is not None and v != ""
    }
    record["attributes"] = clean_attrs

    # Strict JSON Schema conformance check against context-data/reference-data/product_record_schema.json
    jsonschema.validate(instance=record, schema=PRODUCT_RECORD_SCHEMA)

    existing.append(record)
    approved_path.parent.mkdir(parents=True, exist_ok=True)
    approved_path.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Immediately embed and insert into live chroma_store so subsequent items see it
    cfg = config or get_openai_llm_config()
    vs = vector_store or ensure_index_ready(DEFAULT_PERSIST_PATH)
    emb = embedder or Embedder(
        config=cfg,
        model=cfg.get("embedding_model") or "text-embedding-3-small",
    )
    live_doc = approved_record_to_document(
        record=record,
        categories=CATEGORIES_BY_CODE,
        conditions=CONDITIONS_MAP,
        stores=STORES_BY_ID,
    )
    embeddings, docs_out = emb.embed([live_doc], batch_size=1)
    vs.add(docs_out, embeddings)

    if approved_path.resolve() == APPROVED_JSON.resolve():
        save_price_labels_html(existing, SAMPLE_OUTPUTS_DIR / "sample_price_label.html")

    return record


# ---------------------------------------------------------------------------
# Code 128B Pure-Python SVG Barcode & 50x30mm Official Sticker Renderer
# ---------------------------------------------------------------------------

_CODE128_PATTERNS = [
    "212222", "222122", "222221", "121223", "121322", "131222", "122213", "122312",
    "132212", "221213", "221312", "231212", "112232", "122132", "122231", "113222",
    "123122", "123221", "223211", "221132", "221231", "213212", "223112", "312131",
    "311222", "321122", "321221", "312212", "322112", "322211", "212123", "212321",
    "232121", "111323", "131123", "131321", "112313", "132113", "132311", "211313",
    "231113", "231311", "112133", "112331", "132131", "113123", "113321", "133121",
    "313121", "211331", "231131", "213113", "213311", "213131", "311123", "311321",
    "331121", "312113", "312311", "332111", "314111", "221411", "431111", "111224",
    "111422", "121124", "121421", "141122", "141221", "112214", "112412", "122114",
    "122411", "142112", "142211", "241211", "221114", "413111", "241112", "134111",
    "111242", "121142", "121241", "114212", "124112", "124211", "411212", "421112",
    "421211", "212141", "214121", "412121", "111143", "111341", "131141", "114113",
    "114311", "411113", "411311", "113141", "114131", "311141", "411131", "211412",
    "211214", "211232", "2331112",
]


def render_code128b_svg(value: str, width_mm: float = 26.5, height_mm: float = 9.0) -> str:
    """Generate a crisp standards-compliant Code 128B SVG barcode."""
    clean = "".join(ch for ch in value if 32 <= ord(ch) <= 126) or "PA-S01-00000001"
    codes = [104]  # Start Code B
    checksum = 104
    for idx, ch in enumerate(clean, start=1):
        code_val = ord(ch) - 32
        codes.append(code_val)
        checksum += idx * code_val
    codes.append(checksum % 103)
    codes.append(106)  # Stop pattern

    bars: list[tuple[int, int]] = []
    x = 0
    for code in codes:
        pat = _CODE128_PATTERNS[code]
        for i, width_char in enumerate(pat):
            w = int(width_char)
            if i % 2 == 0:  # bar
                bars.append((x, w))
            x += w

    total_modules = x
    rects = "".join(
        f'<rect x="{bx}" y="0" width="{bw}" height="100" fill="#111111" />'
        for bx, bw in bars
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_modules} 100" '
        f'preserveAspectRatio="none" style="width:{width_mm}mm;height:{height_mm}mm;display:block;">'
        f"{rects}</svg>"
    )


def format_size_or_detail(record: dict[str, Any]) -> str:
    attrs = record.get("attributes") or {}
    parts: list[str] = []
    if record.get("brand"):
        parts.append(str(record["brand"]))
    for key in ("size", "size_cm", "size_eu"):
        if attrs.get(key):
            prefix = "Koko " if key in {"size", "size_eu"} else ""
            suffix = " cm" if key == "size_cm" and "cm" not in str(attrs[key]) else ""
            parts.append(f"{prefix}{attrs[key]}{suffix}")
            break
    if attrs.get("quantity") and int(attrs["quantity"]) > 1:
        parts.append(f"{attrs['quantity']} kpl")
    elif attrs.get("series"):
        parts.append(str(attrs["series"]))
    elif attrs.get("format"):
        parts.append(str(attrs["format"]))
    elif attrs.get("color"):
        parts.append(str(attrs["color"]))
    parts.append(str(record.get("condition", "")))
    return " · ".join(p for p in parts if p)[:38]


def render_price_sticker_html(
    record: dict[str, Any],
    store_info: dict[str, Any],
    template: dict[str, Any],
    scale: float = 2.2,
) -> str:
    """
    Render the official 50x30 mm sticker conforming to context-data/templates/price_label_template.json.
    Note: template pos_mm [x, y] uses bottom-left origin in mm (50x30 mm thermal label).
    """
    w_mm, h_mm = template.get("label_size_mm", [50, 30])
    fields_by_name = {f["name"]: f for f in template.get("fields", [])}

    store_name = html.escape(store_info.get("store_name", record["store_id"]))
    max_title_chars = int(fields_by_name.get("title_fi", {}).get("max_chars", 32))
    title_fi = html.escape(str(record["title_fi"])[:max_title_chars])
    size_detail = html.escape(format_size_or_detail(record))
    price_val = float(record["final_price_eur"])
    price_str = f"{price_val:.2f}".replace(".", ",") + " €"
    notes_str = html.escape(" | ".join(record.get("label_notes") or []))
    product_id = html.escape(record["product_id"])

    barcode_cfg = fields_by_name.get("barcode", {"pos_mm": [2, 2], "height_mm": 9})
    barcode_h_mm = float(barcode_cfg.get("height_mm", 9))
    barcode_svg = render_code128b_svg(
        record["product_id"],
        width_mm=26.5 * scale,
        height_mm=barcode_h_mm * scale,
    )

    def _pos_bottom_left(name: str, default_x: float, default_y: float) -> str:
        x_mm, y_mm = fields_by_name.get(name, {}).get("pos_mm", [default_x, default_y])
        return f"left:{x_mm * scale:.2f}mm; bottom:{y_mm * scale:.2f}mm;"

    price_x, price_y = fields_by_name.get(name := "price", {}).get("pos_mm", [48, 15])
    right_margin_mm = (w_mm - price_x) * scale

    route = record.get("route", "sell")
    route_banner = ""
    if route != "sell":
        badge_map = {
            "disposal": ("EI MYYNTIIN – HÄVITETTÄVÄ / DISPOSAL", "#b91c1c"),
            "textile_recycling": ("EI MYYNTIIN – POISTOTEKSTIILI", "#b45309"),
            "manager_approval": ("MYYMÄLÄPÄÄLLIKÖN HYVÄKSYNTÄ (>150 €)", "#1d4ed8"),
        }
        txt, col = badge_map.get(route, (route.upper(), "#374151"))
        route_banner = (
            f'<div style="margin-bottom:8px;padding:6px 10px;border-radius:6px;'
            f'background:{col};color:#fff;font-family:sans-serif;font-size:12px;font-weight:700;">'
            f"⚠️ {txt}</div>"
        )

    return f"""
    <div style="font-family: 'Inter', 'Segoe UI', Arial, sans-serif; padding: 6px 2px;">
      {route_banner}
      <div class="printable-sticker" style="
          position: relative;
          width: {w_mm * scale:.1f}mm;
          height: {h_mm * scale:.1f}mm;
          background: #ffffff;
          color: #111111;
          border: 1.5px solid #222222;
          border-radius: {1.8 * scale:.1f}mm;
          box-shadow: 0 4px 14px rgba(0,0,0,0.12);
          box-sizing: border-box;
          overflow: hidden;
      ">
        <!-- store_name [2, 26] 6pt -->
        <div style="position:absolute; {_pos_bottom_left('store_name', 2, 26)}
                    font-size:{6 * scale:.1f}pt; color:#444; white-space:nowrap; line-height:1.1;">
          {store_name}
        </div>

        <!-- title_fi [2, 21] 7pt bold (max 32 chars) -->
        <div style="position:absolute; {_pos_bottom_left('title_fi', 2, 21)}
                    font-size:{7 * scale:.1f}pt; font-weight:700; color:#000; white-space:nowrap; line-height:1.15;">
          {title_fi}
        </div>

        <!-- size_or_detail [2, 17.5] 6pt -->
        <div style="position:absolute; {_pos_bottom_left('size_or_detail', 2, 17.5)}
                    font-size:{6 * scale:.1f}pt; color:#222; white-space:nowrap; line-height:1.1; max-width:{31 * scale:.1f}mm; overflow:hidden; text-overflow:ellipsis;">
          {size_detail}
        </div>

        <!-- price [48, 15] right-aligned 14pt bold -->
        <div style="position:absolute; right:{right_margin_mm:.2f}mm; bottom:{price_y * scale:.2f}mm;
                    font-size:{14 * scale:.1f}pt; font-weight:800; color:#000; text-align:right; line-height:1.0; background:rgba(255,255,255,0.92); padding-left:4px;">
          {price_str}
        </div>

        <!-- label_notes [2, 14] 5pt -->
        <div style="position:absolute; {_pos_bottom_left('label_notes', 2, 14)}
                    font-size:{5 * scale:.1f}pt; font-weight:600; color:#991b1b; white-space:nowrap; line-height:1.1;">
          {notes_str}
        </div>

        <!-- barcode [2, 2] height 9mm Code128 -->
        <div style="position:absolute; {_pos_bottom_left('barcode', 2, 2)}">
          {barcode_svg}
        </div>

        <!-- product_id_text [30, 2] 5pt -->
        <div style="position:absolute; {_pos_bottom_left('product_id_text', 30, 2.5)}
                    font-family: 'Courier New', monospace; font-size:{5.2 * scale:.1f}pt; font-weight:700; color:#111; white-space:nowrap;">
          {product_id}
        </div>
      </div>
      <div class="no-print" style="margin-top:8px; display:flex; align-items:center; gap:12px; font-size:12px; color:#666;">
        <span>📐 Official 50×30 mm template ({template.get('printer_dpi', 203)} DPI · Code128B · {store_info.get('label_printer', 'Thermal Printer')})</span>
        <button onclick="window.print()" style="cursor:pointer; padding:4px 10px; border-radius:5px; border:1px solid #ccc; background:#f8fafc; font-size:12px; font-weight:600;">
          🖨️ Print Sticker
        </button>
      </div>
    </div>
    """


def save_price_labels_html(
    records: list[dict[str, Any]],
    output_path: Path = SAMPLE_OUTPUTS_DIR / "sample_price_label.html",
    scale: float = 2.0,
) -> Path:
    """Render a standalone UTF-8 HTML sheet of 50x30 mm price stickers for approved records."""
    template = load_label_template()
    cards: list[str] = []
    for rec in records:
        store_info = STORES_BY_ID.get(rec["store_id"], {"store_name": rec["store_id"]})
        sticker = render_price_sticker_html(rec, store_info, template, scale=scale)
        cards.append(
            f'<section style="background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:16px 20px;">'
            f'<div style="font-size:13px;font-weight:600;color:#334155;margin-bottom:6px;">'
            f'{html.escape(rec["product_id"])} · {html.escape(rec["category_code"])} · '
            f'Route: <code>{html.escape(rec.get("route", "sell"))}</code> · '
            f'Source: <code>{html.escape(rec.get("price_source", ""))}</code></div>'
            f"{sticker}</section>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="fi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Pelastusarmeija · Sample 50×30 mm Price Labels</title>
  <style>
    body {{
      font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
      background: #f8fafc;
      color: #0f172a;
      margin: 24px;
    }}
    h1 {{ font-size: 20px; margin-bottom: 4px; }}
    p.sub {{ font-size: 13px; color: #475569; margin-top: 0; margin-bottom: 20px; }}
    .grid {{ display: flex; flex-wrap: wrap; gap: 20px; }}
    @media print {{
      body {{ background: #fff; margin: 0; }}
      h1, p.sub, .no-print {{ display: none !important; }}
      section {{ border: none !important; padding: 4mm !important; page-break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <h1>🏷️ Pelastusarmeija · Generated 50×30 mm Price Stickers</h1>
  <p class="sub">Rendered directly from <code>sample-outputs/approved_records.json</code> using <code>context-data/templates/price_label_template.json</code> (203 DPI · Code128B SVG).</p>
  <div class="grid">
    {"".join(cards)}
  </div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    samples = load_sample_transcripts()[:2]
    for sample in samples:
        print(f"\n=== Smoke testing {sample['transcript_id']} ({sample['store_id']}) ===")
        res = run_pricing_pipeline(
            transcript=sample["transcript"],
            store_id=sample["store_id"],
            progress_callback=lambda msg: print(f"  -> {msg}"),
        )
        print("Extracted Product:", json.dumps(res.product.model_dump(), ensure_ascii=False, indent=2))
        print("Recommendation:", json.dumps(res.recommendation.model_dump(), ensure_ascii=False, indent=2))
