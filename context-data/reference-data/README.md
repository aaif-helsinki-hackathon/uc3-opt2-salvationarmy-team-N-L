# Reference documents, lookup lists or other supporting data

Synthetic reference data and historical sales records for the Salvation Army (Pelastusarmeija) 14-store charity retail chain in Finland (GAIK Hackathon UC3 – Charity Store Pricing and Labelling). All files are synthetic and contain no personal or confidential records.

| File | Purpose in the Solution |
|---|---|
| `stores.csv` | Metadata for all 14 charity stores (`S01`–`S14`), including city, price zone (`A` or `B`), thermal label printer model, and camera station flag. Loaded by `solution/build_index.py`, `solution/pipeline.py`, and `solution/app.py`. |
| `product_categories.json` | 26 canonical product categories (`VAA-NAI-TAK`, `AST-LAS`, `ELE-VIH`, `LAU`, etc.) with Finnish/English names and category-specific attributes enforced by the `DonatedProduct` Pydantic model. |
| `conditions.json` | Five condition grades (`uusi`, `erinomainen`, `hyvä`, `kohtalainen`, `huono`), English descriptions, and pricing multipliers (`1.3x` down to `0.3x`). |
| `pricing_rules.json` | Chain-wide pricing formula (`base × condition × brand × zone × season`), rounding rules (`<10 €` to `0.50 €`, `10–50 €` to `1.00 €`, `>50 €` to `5.00 €`), brand tiers (`premium`, `mid`, `basic`), markdown schedule, and 7 special pricing/routing rules. Indexed as `"pricing_rule"` chunks in Chroma and used for deterministic anchor calculation. |
| `reference_market_prices.csv` | Observed Finnish second-hand marketplace price ranges (`typical_resale_low_eur`–`typical_resale_high_eur`) across 40 benchmark items. Indexed as `"market_reference"` chunks in Chroma and used to enforce Special Rule #6 (market price floor). |
| `sales_history_2026.csv` | 8,000+ item-level 2026 charity store records (`initial_price_eur`, `sold`, `days_on_shelf`, `markdown_pct`, `sold_price_eur`). Indexed as `"sales_history"` chunks in Chroma for comparable retrieval. |
| `product_record_schema.json` | Official JSON Schema (Draft 2020-12) for registered inventory records. Every approved item saved to `sample-outputs/approved_records.json` is validated against this schema via `jsonschema.validate()`. |
