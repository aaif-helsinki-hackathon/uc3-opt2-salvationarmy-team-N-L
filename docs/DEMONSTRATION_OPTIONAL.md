# Optional demonstration

Video or live application URL: [TODO: Add Demo Video / Live Application URL]

Reviewer access: Run locally without external credentials beyond a standard `OPENAI_API_KEY` in `solution/.env` by following [`../solution/README.md`](../solution/README.md) (`pip install -r requirements.txt` → `python build_index.py` → `streamlit run app.py`), or inspect the pre-generated outputs directly in [`../sample-outputs/`](../sample-outputs/).

What it demonstrates: End-to-end **Option 2 (Voice input + AI-assisted price recommendation)** workflow for the Salvation Army 14-store chain — from spoken Finnish/Swedish/English item descriptions to GAIK structured extraction, multi-source Chroma RAG comparable lookup (2026 store sales, chain pricing rules, and second-hand market benchmarks), human-in-the-loop review, live inventory re-indexing, and printable `50 × 30 mm` Code128B barcode stickers.

Known limitations:
- Thermal label printing uses browser print CSS (`window.print()`) scaled to the official `50 × 30 mm` layout rather than direct raw ZPL/Brother USB driver spooling.
- Live microphone `.wav` chunking for multi-minute recordings relies on `ffmpeg` if audio exceeds single-shot size (typical 5–15 second item descriptions and all 25 sample transcripts run without `ffmpeg`).
- Uses synthetic hackathon reference data (`sales_history_2026.csv`, `reference_market_prices.csv`) rather than a live POS integration.

---

## Step-by-step live demo walkthrough

1. **Select Store Workstation:** Launch `streamlit run app.py` inside `solution/`. Choose a store in the top bar (e.g., `S01 — Helsinki Keskusta (Zone A)` or `S04 — Oulu Keskusta (Zone B)`) and verify the loaded Chroma RAG index document count (~8,070+ docs).
2. **Scenario A — Design Item with Market Floor (`VT-007` or Live Voice):**
   - Speak into the microphone (*"Iittala Aalto-maljakko, kirkas, 150 mm, ei lohkeamia, erinomainen kunto"*) or select **`VT-007`** in **Sample Transcripts / Backup** and click **Analyze Sample Transcript**.
   - Inspect the extracted `AST-LAS` category, `Iittala` premium tier (`2.5x`), retrieved 2026 sales and `reference_market_prices.csv` benchmark, and AI suggested price + rationale.
   - Click **Approve & Print Label** to render the `50 × 30 mm` Code128B sticker, validate against `product_record_schema.json`, and index `PA-S01-00000001` live into Chroma.
3. **Scenario B — Missing Attribute & Untested Electronics Guardrail (`VT-011`):**
   - Select **`VT-011`** (*"Sony bluetooth-kaiutin, musta, ei laturia mukana, en ole testannut"*).
   - Observe the yellow **`needs_review = True`** alert flagging missing `condition`, automatic `×0.5` untested electronics discount, and pre-filled `'Testaamaton / Untested'` sticker note.
   - Select a condition grade (e.g., `kohtalainen`) in the review form, optionally adjust the EUR price, and click **Approve & Print Label**.
4. **Scenario C — Multilingual Swedish Input (`VT-017`) or Safety Disposal (`VT-012`):**
   - Run **`VT-017`** (*"Herrskjorta, Hugo Boss, storlek 41, ljusblå, nyskick"*) to see Swedish speech automatically translated into a concise Finnish sticker title (`Hugo Boss miesten kauluspaita 41`) with `uusi` condition.
   - Run **`VT-012`** (*"Lasten turvaistuin, Britax..."*) to see deterministic safety routing (`route = "disposal"`, `0,00 €`, red `"EI MYYNTIIN – HÄVITETTÄVÄ"` warning).
5. **Verify Live RAG Feedback Loop:** Re-run a similar glassware or audio item and inspect the **2026 Sales History** tab — the newly registered item appears immediately with a `🆕 LIVE INVENTORY` badge.

## Screenshots / media placeholders

- `[TODO: Add Screenshot 1 — Workstation Voice Input & Sample Selector]`
- `[TODO: Add Screenshot 2 — Human-in-the-Loop Review Form & RAG Comparables Tabs]`
- `[TODO: Add Screenshot 3 — Rendered 50×30 mm Code128B Price Sticker & Approved Inventory Table]`
