import argparse
import csv
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent

load_dotenv(BASE_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")

from gaik.software_components.llm import get_llm_config
from gaik.software_components.RAG.embedder import Embedder
from gaik.software_components.RAG.vector_store import VectorStore
from langchain_core.documents import Document

CONTEXT_DATA_DIR = REPO_ROOT / "context-data"
REF_DIR = CONTEXT_DATA_DIR / "reference-data"
SAMPLE_INPUTS_DIR = CONTEXT_DATA_DIR / "sample-inputs"
TEMPLATES_DIR = CONTEXT_DATA_DIR / "templates"
SAMPLE_OUTPUTS_DIR = REPO_ROOT / "sample-outputs"

SALES_CSV = REF_DIR / "sales_history_2026.csv"
APPROVED_JSON = SAMPLE_OUTPUTS_DIR / "approved_records.json"
DEFAULT_PERSIST_PATH = BASE_DIR / "chroma_store"
COLLECTION_NAME = "gaik_rag"


def _load_reference_maps() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    categories_raw = json.loads((REF_DIR / "product_categories.json").read_text(encoding="utf-8"))
    categories = {c["category_code"]: c for c in categories_raw}

    conditions = json.loads((REF_DIR / "conditions.json").read_text(encoding="utf-8"))

    stores: dict[str, dict[str, Any]] = {}
    with (REF_DIR / "stores.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            stores[row["store_id"]] = row

    return categories, conditions, stores


def build_pricing_rule_documents(
    categories: dict[str, dict[str, Any]],
    conditions: dict[str, dict[str, Any]],
) -> list[Document]:
    rules = json.loads((REF_DIR / "pricing_rules.json").read_text(encoding="utf-8"))
    docs: list[Document] = []

    # 1. Master formula, rounding, bounds, zones, seasons, and markdown policy
    season = rules["season_factor"]
    formula_text = (
        f"Chain Pricing Formula (version {rules['version']}): {rules['formula']}. "
        f"Price endings / rounding: {rules['price_endings']} "
        f"Minimum price: {rules['min_price_eur']:.2f} EUR. "
        f"Maximum price without manager approval: {rules['max_price_without_approval_eur']:.2f} EUR. "
        f"Price zone factors: Zone A = {rules['zone_factor']['A']}x, Zone B = {rules['zone_factor']['B']}x. "
        f"Season factors: in-season = {season['in_season']}x, off-season = {season['off_season']}x "
        f"(winter in-season months: {season['winter_items_in_season_months']}; "
        f"summer in-season months: {season['summer_items_in_season_months']}). "
        f"Markdown policy: {rules['markdown_policy']}"
    )
    docs.append(
        Document(
            page_content=formula_text,
            metadata={
                "document_id": "RULE-FORMULA-MASTER",
                "source_type": "pricing_rule",
                "rule_kind": "formula",
                "min_price_eur": float(rules["min_price_eur"]),
                "max_price_without_approval_eur": float(rules["max_price_without_approval_eur"]),
            },
        )
    )

    # 2. Per-category base price & factor rules
    cond_summary = ", ".join(
        f"{k} ({v['en']}) = {v['factor']}x" for k, v in conditions.items()
    )
    for cat_code, base_eur in rules["base_price_eur"].items():
        cat_info = categories.get(cat_code, {})
        name_fi = cat_info.get("name_fi", cat_code)
        name_en = cat_info.get("name_en", cat_code)
        attrs = ", ".join(cat_info.get("attributes", []))
        text = (
            f"Pricing rule for category {cat_code} – {name_fi} / {name_en}: "
            f"Base price = {base_eur:.2f} EUR. "
            f"Condition multipliers: {cond_summary}. "
            f"Brand tier multipliers: premium = 2.5x, mid = 1.4x, basic = 1.0x. "
            f"Zone multipliers: Zone A = 1.1x, Zone B = 1.0x. "
            f"Expected category attributes: {attrs}. "
            f"Rounding: {rules['price_endings']}"
        )
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "document_id": f"RULE-CAT-{cat_code}",
                    "source_type": "pricing_rule",
                    "rule_kind": "category_base",
                    "category_code": cat_code,
                    "category_name_fi": name_fi,
                    "category_name_en": name_en,
                    "base_price_eur": float(base_eur),
                },
            )
        )

    # 3. Brand tier rules
    for tier_name, brand_list in rules["brand_tiers"].items():
        factor = rules["brand_tier_factor"][tier_name]
        brands_str = ", ".join(brand_list)
        text = (
            f"Brand tier '{tier_name}' pricing rule: brand_factor = {factor}x. "
            f"Brands in {tier_name} tier: {brands_str}."
        )
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "document_id": f"RULE-BRAND-{tier_name.upper()}",
                    "source_type": "pricing_rule",
                    "rule_kind": "brand_tier",
                    "brand_tier": tier_name,
                    "brand_factor": float(factor),
                },
            )
        )

    # 4. Special rules (sets, untested electronics, incomplete games, recycling, disposal, market floor, collector items)
    bilingual_hints = [
        "setti astiasarja kupit lautaset lasit määrä quantity set discount x0.8",
        "elektroniikka pienkoneet viihde-elektroniikka ei testattu testaamaton untested x0.5 label_notes",
        "lelut pelit palapeli puutteellinen osat palat puuttuu pussi auki incomplete x0.5",
        "vaatteet huono kunto rikkinäinen reikä nyppyyntynyt poistotekstiili textile_recycling ei myyntiin",
        "turvallisuus lasten turvaistuin pinnasänky kypärä kosmetiikka safety disposal ei myyntiin hylkäys",
        "viitehinta markkinahinta typical_resale_low_eur reference_market_prices pohjahinta",
        "keräilytuote arvoesine Arabia Kalevala Koru Artek yli 150 EUR myymäläpäällikön hyväksyntä manager_approval",
    ]
    for idx, rule_text in enumerate(rules["special_rules"], start=1):
        hint = bilingual_hints[idx - 1] if idx - 1 < len(bilingual_hints) else ""
        content = f"Special Pricing & Routing Rule #{idx}: {rule_text}"
        if hint:
            content += f" (Keywords: {hint})"
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "document_id": f"RULE-SPECIAL-{idx:02d}",
                    "source_type": "pricing_rule",
                    "rule_kind": "special_rule",
                    "rule_index": idx,
                },
            )
        )

    return docs


def build_market_reference_documents(
    categories: dict[str, dict[str, Any]],
) -> list[Document]:
    docs: list[Document] = []
    csv_path = REF_DIR / "reference_market_prices.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f), start=1):
            cat_code = row["category_code"].strip()
            cat_info = categories.get(cat_code, {})
            name_fi = cat_info.get("name_fi", cat_code)
            name_en = cat_info.get("name_en", cat_code)
            brand = row["brand"].strip()
            item = row["item"].strip()
            low_eur = float(row["typical_resale_low_eur"])
            high_eur = float(row["typical_resale_high_eur"])
            n_obs = int(row["n_listings_observed"])
            snap = row["snapshot_date"].strip()

            brand_label = brand if brand and brand != "—" else "No specific brand / generic"
            text = (
                f"Second-hand Market Reference [{cat_code} – {name_fi} / {name_en}]: "
                f"Brand: {brand_label}, Item: {item}. "
                f"Typical resale price range: {low_eur:.2f}–{high_eur:.2f} EUR "
                f"(charity store minimum benchmark: {low_eur:.2f} EUR; "
                f"based on {n_obs} marketplace listings, snapshot {snap})."
            )
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "document_id": f"MKT-{idx:03d}",
                        "source_type": "market_reference",
                        "category_code": cat_code,
                        "category_name_fi": name_fi,
                        "brand": brand,
                        "item": item,
                        "typical_resale_low_eur": low_eur,
                        "typical_resale_high_eur": high_eur,
                        "n_listings_observed": n_obs,
                        "snapshot_date": snap,
                    },
                )
            )
    return docs


def build_sales_history_documents(
    categories: dict[str, dict[str, Any]],
    conditions: dict[str, dict[str, Any]],
    stores: dict[str, dict[str, Any]],
) -> list[Document]:
    docs: list[Document] = []
    with SALES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            item_id = row["item_id"].strip()
            store_id = row["store_id"].strip()
            store_info = stores.get(store_id, {})
            zone = store_info.get("price_zone", "")
            city = store_info.get("city", "")

            cat_code = row["category_code"].strip()
            cat_info = categories.get(cat_code, {})
            name_fi = cat_info.get("name_fi", cat_code)
            name_en = cat_info.get("name_en", cat_code)

            brand = row["brand"].strip()
            brand_tier = row["brand_tier"].strip()
            cond = row["condition"].strip()
            cond_en = conditions.get(cond, {}).get("en", cond)
            color = row["color"].strip()
            initial_price = float(row["initial_price_eur"])
            sold = row["sold"].strip().lower() == "true"
            days_on_shelf = int(row["days_on_shelf"]) if row["days_on_shelf"].strip() else 0
            markdown_pct = float(row["markdown_pct"]) if row["markdown_pct"].strip() else 0.0
            sold_price = float(row["sold_price_eur"]) if row["sold_price_eur"].strip() else None
            reg_date = row["registered_date"].strip()

            brand_str = brand if brand and brand != "—" else "unbranded"
            if sold and sold_price is not None:
                outcome_str = (
                    f"SOLD at {sold_price:.2f} EUR after {days_on_shelf} days "
                    f"(markdown {markdown_pct:.0f}%)"
                )
            else:
                outcome_str = f"UNSOLD after {days_on_shelf} days on shelf"

            text = (
                f"2026 Sales History {item_id}: {name_fi} / {name_en} [{cat_code}], "
                f"brand {brand_str} ({brand_tier} tier), condition {cond} ({cond_en}), "
                f"color {color}, store {store_id} ({city}, zone {zone}), "
                f"initial price {initial_price:.2f} EUR – {outcome_str}."
            )

            meta: dict[str, Any] = {
                "document_id": item_id,
                "source_type": "sales_history",
                "origin": "historical_2026",
                "item_id": item_id,
                "store_id": store_id,
                "price_zone": zone,
                "category_code": cat_code,
                "category_name_fi": name_fi,
                "brand": brand,
                "brand_tier": brand_tier,
                "condition": cond,
                "color": color,
                "initial_price_eur": initial_price,
                "sold": sold,
                "days_on_shelf": days_on_shelf,
                "markdown_pct": markdown_pct,
                "registered_date": reg_date,
            }
            if sold_price is not None:
                meta["sold_price_eur"] = sold_price

            docs.append(Document(page_content=text, metadata=meta))

    return docs


def approved_record_to_document(
    record: dict[str, Any],
    categories: dict[str, dict[str, Any]],
    conditions: dict[str, dict[str, Any]],
    stores: dict[str, dict[str, Any]],
) -> Document:
    product_id = record["product_id"]
    store_id = record["store_id"]
    store_info = stores.get(store_id, {})
    zone = store_info.get("price_zone", "")
    city = store_info.get("city", "")
    cat_code = record["category_code"]
    cat_info = categories.get(cat_code, {})
    name_fi = cat_info.get("name_fi", cat_code)
    name_en = cat_info.get("name_en", cat_code)
    cond = record["condition"]
    cond_en = conditions.get(cond, {}).get("en", cond)
    brand = record.get("brand") or "—"
    title_fi = record["title_fi"]
    final_price = float(record["final_price_eur"])
    attrs = record.get("attributes") or {}
    attrs_str = ", ".join(f"{k}={v}" for k, v in attrs.items() if v is not None)

    text = (
        f"Registered Inventory {product_id}: {title_fi} ({name_fi} / {name_en} [{cat_code}]), "
        f"brand {brand}, condition {cond} ({cond_en}), "
        f"{('attributes: ' + attrs_str + ', ') if attrs_str else ''}"
        f"store {store_id} ({city}, zone {zone}), "
        f"approved price {final_price:.2f} EUR (route: {record.get('route', 'sell')})."
    )
    meta: dict[str, Any] = {
        "document_id": product_id,
        "source_type": "sales_history",
        "origin": "live_approved",
        "item_id": product_id,
        "store_id": store_id,
        "price_zone": zone,
        "category_code": cat_code,
        "category_name_fi": name_fi,
        "brand": brand,
        "condition": cond,
        "title_fi": title_fi,
        "initial_price_eur": final_price,
        "sold": False,
        "registered_date": str(record.get("registered_at", ""))[:10],
    }
    return Document(page_content=text, metadata=meta)


def ensure_index_ready(
    persist_path: str | Path = DEFAULT_PERSIST_PATH,
    force: bool = False,
    embed_batch_size: int = 500,
) -> VectorStore:
    resolved_path = Path(persist_path)
    if not resolved_path.is_absolute():
        resolved_path = BASE_DIR / resolved_path

    store = VectorStore(
        persist=True,
        persist_path=str(resolved_path),
        collection_name=COLLECTION_NAME,
    )

    existing_count = store.count()
    if existing_count > 0 and not force:
        return store

    config = get_llm_config("openai")
    embedding_model = config.get("embedding_model") or "text-embedding-3-small"
    embedder = Embedder(config=config, model=embedding_model, batch_size=embed_batch_size)

    categories, conditions, stores = _load_reference_maps()

    rule_docs = build_pricing_rule_documents(categories, conditions)
    market_docs = build_market_reference_documents(categories)
    sales_docs = build_sales_history_documents(categories, conditions, stores)

    approved_docs: list[Document] = []
    if APPROVED_JSON.exists():
        try:
            approved_list = json.loads(APPROVED_JSON.read_text(encoding="utf-8"))
            if isinstance(approved_list, list):
                for rec in approved_list:
                    approved_docs.append(
                        approved_record_to_document(rec, categories, conditions, stores)
                    )
        except Exception as exc:
            print(f"Warning: could not read existing approved_records.json: {exc}")

    all_docs = rule_docs + market_docs + sales_docs + approved_docs
    total = len(all_docs)
    print(
        f"Indexing {total} documents into Chroma ({resolved_path}) using '{embedding_model}' "
        f"[pricing_rule={len(rule_docs)}, market_reference={len(market_docs)}, "
        f"sales_history={len(sales_docs) + len(approved_docs)}]..."
    )

    for start in range(0, total, embed_batch_size):
        end = min(start + embed_batch_size, total)
        batch_docs = all_docs[start:end]
        embeddings, docs_out = embedder.embed(batch_docs, batch_size=embed_batch_size)
        store.add(docs_out, embeddings)
        print(f"  Indexed {end}/{total} documents...")

    print(f"Index ready! Total documents in Chroma store: {store.count()}")
    return store


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build persistent Chroma RAG index for Salvation Army Option 2 PoC."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed and upsert all documents even if chroma_store is already populated.",
    )
    parser.add_argument(
        "--persist-path",
        default=str(DEFAULT_PERSIST_PATH),
        help="Directory path for persistent Chroma store (default: solution/chroma_store).",
    )
    args = parser.parse_args()

    store = ensure_index_ready(persist_path=args.persist_path, force=args.force)
    print(f"Verified Chroma vector store count: {store.count()}")


if __name__ == "__main__":
    main()
