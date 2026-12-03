# Use-case specification / GenAI Product Canvas

Project: Salvation Army Charity Store Voice-Assisted Pricing & Labelling (Option 2)

## Users

<!-- Who will use the solution, and for which business task? -->

Sorting-room employees, store trainees/volunteers, and store managers across the Salvation Army's (*Pelastusarmeija*) 14 charity stores in Finland (`S01`–`S14`), who inspect, classify, price, route, and label hundreds of unique donated second-hand items every day.

## Current problem

<!-- What is difficult, slow or error-prone in the current way of working? -->

Every donated item is a one-off piece arriving without a barcode, product master entry, or retail price tag:
- **Manual bottleneck:** Typing titles, categories, brands, sizes, and condition notes by hand breaks hands-on sorting flow when handling garments, tableware, books, and electronics.
- **Inconsistent pricing across stores and staff:** Employees do not know every Nordic design series (e.g., *Iittala Aalto*, *Arabia Paratiisi*, *Kalevala Koru*, *Artek*) or brand tier, leading to underpricing valuable donations (lost charity funding) or overpricing everyday items (unsold stock requiring 30–50% markdowns after 14–28 days).
- **Complex policy recall:** Staff must remember 26 category codes, Zone A vs. Zone B multipliers, seasonal factors, set/untested/incomplete discounts, safety disposal bans (e.g., child car seats, helmets, cosmetics), poor-condition textile recycling rules, and manager sign-off above 150 €.

## Expected benefit

<!-- What should improve? Name a useful indicator if possible; measured results are not required. -->

- **Faster item registration & labelling:** Hands-free voice description in Finnish, Swedish, or English cuts per-item registration time (target indicator: seconds per registered item from inspection to printed sticker).
- **Higher sell-through & fairer charity revenue:** Grounding prices in 8,000+ historical 2026 store outcomes and second-hand market benchmarks reduces both underpricing of premium brands and 28-day unsold shelf stagnation (target indicators: 14/28-day sell-through rate, markdown rate, and average realized EUR per item).
- **100% schema & policy compliance:** Standardized `product_record_schema.json` inventory records across all 14 stores enable item-level stock visibility, automated markdown tracking, and consistent enforcement of safety/recycling rules.

## Inputs

<!-- What does the user provide? What reference data or templates are also needed? -->

- **User inputs at the sorting station:**
  - Selected store workstation (`S01`–`S14`) and employee ID.
  - Short spoken description (5–15 seconds via microphone in Finnish, Swedish, or English) — or a pre-transcribed text/sample entry — naming what the employee sees (item type, brand, size/dimensions, color, condition, defects, completeness, or test status).
  - Human review edits/confirmation (completing any missing required fields and accepting or adjusting the EUR price).
- **Reference data & templates (`context-data/`):**
  - `reference-data/stores.csv`, `product_categories.json`, `conditions.json`, `pricing_rules.json`, `reference_market_prices.csv`, `sales_history_2026.csv`, and `product_record_schema.json`.
  - `templates/price_label_template.json` (official `50 × 30 mm`, `203 DPI`, Code128 thermal sticker specification).

## Process

<!-- What are the main steps? Include decisions and human checks where relevant. -->

1. **Pre-indexing (`build_index.py`):** Chain pricing rules, second-hand market benchmarks, and 2026 historical sales are embedded once with GAIK `Embedder` and persisted in Chroma via GAIK `VectorStore`.
2. **Voice capture & transcription (`Transcriber`):** Employee describes the item aloud; GAIK `Transcriber(enhanced_transcript=True)` converts speech to clean text (supporting Finnish, Swedish, and English).
3. **Structured attribute extraction & deterministic guardrails (`DataExtractor` + Pydantic):** GAIK `DataExtractor` extracts a `DonatedProduct` record (Finnish label title, 26-code category, condition grade, brand, structured attributes, sticker notes, and route). A deterministic `@model_validator` checks safety disposal bans, poor-textile recycling, untested electronics (`×0.5` + sticker note), incomplete puzzles (`×0.5` + sticker note), and sets `needs_review = True` if `category_code` or `condition` was omitted.
4. **Multi-source RAG retrieval & formula anchoring (`VectorStore` + `Embedder`):** Retrieves top matching 2026 historical sales (including live-approved session items), chain pricing rules, and market reference benchmarks, alongside a deterministic chain-formula calculation (`base × condition × brand × zone × season`).
5. **AI price recommendation (`DataExtractor`):** Synthesizes a structured `PriceRecommendation` (`suggested_price_eur`, `min_price_eur`, `max_price_eur`, and cited `rationale`), post-checked for chain rounding endings (`0.50 €` / `1.00 €` / `5.00 €`), market floor rules, and `>150 €` `manager_approval` escalation.
6. **Human-in-the-loop review & approval (`app.py`):** Employee inspects retrieved comparables and warnings, fills any missing fields, optionally adjusts the final EUR price (tracked automatically as `ai_recommendation_accepted` vs. `ai_recommendation_adjusted`), and clicks **Approve & Print Label**.
7. **Validation, label rendering & live re-indexing:** Record is validated against `product_record_schema.json`, saved to `sample-outputs/approved_records.json`, immediately embedded into `chroma_store` for subsequent lookups, and rendered as a `50 × 30 mm` Code128B price sticker.

## Outputs

<!-- What should the solution produce, in what form, and who uses it? -->

- **Printable `50 × 30 mm` Barcode Price Label (HTML/SVG matching `price_label_template.json`):** Contains store name, Finnish product title (`<= 32` chars), brand/size/condition summary, comma-formatted EUR price, mandatory consumer notes (`Testaamaton / Untested`, `Puutteellinen`), and a scannable Code128B barcode (`PA-S01-00000001`). Attached to the item by sorting staff and scanned at POS checkout.
- **Validated Product Record JSON (`sample-outputs/approved_records.json`):** Strictly conforms to `product_record_schema.json` (including `recommended_price_eur`, `final_price_eur`, `price_source`, `route`, and `attributes`) for POS/ERP ingestion, store managers, and chain analytics.
- **Non-sale routing banners (`disposal`, `textile_recycling`, `manager_approval`):** Clear visual instructions preventing prohibited or damaged goods from reaching the shop floor.

## Adoption

<!-- Who would operate it? Note important tools, access requirements or barriers. -->

- **Operators:** Store employees and volunteers at sorting tables equipped with a standard PC/tablet, browser, USB/headset microphone, and existing Zebra ZD421 / Brother QL-820NWB thermal label printers (`stores.csv`).
- **Access & infrastructure:** Requires Python 3.11+ hosting for the Streamlit/backend service and an enterprise OpenAI (or Azure OpenAI via GAIK `get_llm_config("azure")`) API key. No GPU hardware is required.
- **Adoption enablers & barriers:** Noisy sorting rooms and multilingual staff (Finnish, Swedish, English) are addressed via push-to-talk `st.audio_input`, domain-prompted speech enhancement, automatic translation of spoken Swedish/English into Finnish sticker titles, and a fast 1-screen review workflow. Direct raw ZPL/ESC-P thermal printer driver spooling is currently browser-print based and would be connected to local printer queues in production.

## Risks and mitigations

<!-- Name relevant risks and concrete ways to reduce them. State whether each mitigation is implemented or proposed. -->

- **Hallucinated or ungrounded prices on unfamiliar items:**
  - *Implemented:* Hybrid pricing combines a deterministic chain-formula calculator (`compute_formula_anchor`), metadata-filtered Chroma RAG comparables (`sales_history`, `market_reference`, `pricing_rules`), deterministic market-floor and rounding post-checks, and mandatory human-in-the-loop approval before any label is generated.
- **AI guessing unmentioned attributes (e.g., inventing item condition when not spoken):**
  - *Implemented:* Extraction prompt forbids guessing unstated condition/sizes, and a deterministic Pydantic `@model_validator` flags `needs_review = True` and blocks approval in the UI until the employee supplies missing `category_code` or `condition`.
- **Unsafe or non-sellable donations accidentally priced for sale:**
  - *Implemented:* Deterministic keyword and rule validators intercept child car seats, cribs, helmets, and cosmetics (`route = "disposal"`, `0.00 €`), poor/torn clothing (`route = "textile_recycling"`, `0.00 €`), untested electronics (`×0.5` + `"Testaamaton / Untested"` note), incomplete games (`×0.5` + `"Puutteellinen"` note), and `>150 €` collector items (`route = "manager_approval"`).
- **ASR transcription errors on noisy audio or Nordic brand names:**
  - *Implemented:* GAIK `Transcriber` is configured with `enhanced_transcript=True` and a domain prompt listing key Nordic brands (*Iittala*, *Arabia*, *Marimekko*, *Fjällräven*, *Kalevala Koru*, *Artek*, *Moccamaster*, *Icebug*), while exposing editable fields for every extracted attribute.
- **API key leakage or PII in voice recordings:**
  - *Implemented:* Credentials are loaded strictly via `.env` (gitignored), temporary `.wav` buffers are deleted immediately in a `finally` block after transcription, and all records validate against a closed non-PII product schema.
  - *Proposed (for production rollout):* Route LLM/ASR calls through EU-hosted Azure OpenAI endpoints via `get_llm_config("azure")` and add POS/ZPL printer spooler authentication.
