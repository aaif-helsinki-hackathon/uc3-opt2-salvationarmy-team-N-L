# Main solution artifact

Runnable Python & Streamlit Proof-of-Concept for **Option 2 (Voice input with AI-assisted price recommendations)** of the Salvation Army (*Pelastusarmeija*) 14-store charity retail pricing and labelling challenge.

## Solution files

| File | Responsibility |
|---|---|
| `build_index.py` | Builds and persists the local Chroma vector index (`solution/chroma_store/`) from `../context-data/reference-data/` (`sales_history_2026.csv`, `pricing_rules.json`, `reference_market_prices.csv`) and any existing `../sample-outputs/approved_records.json`. |
| `pipeline.py` | End-to-end voice/transcript processing pipeline: speech-to-text transcription, schema-aligned Pydantic attribute extraction, deterministic chain formula & safety rule validation, multi-source Chroma RAG retrieval, grounded EUR price recommendation, JSON Schema validation, live Chroma re-indexing, and 50×30 mm Code128B SVG/HTML sticker rendering. |
| `app.py` | Interactive Streamlit sorting-station UI supporting live microphone recording (`st.audio_input`), one-click sample transcript execution, human-in-the-loop review & price editing, RAG comparable inspection, and thermal price sticker printing. |
| `requirements.txt` | Lightweight CPU Python dependencies (`gaik[transcriber,extract,embedder,vector-store]`, `streamlit`, `pydantic`, `python-dotenv`, `jsonschema`). |
| `.env.example` | Template for API configuration (copy to `.env`; secrets are excluded from Git). |

## Concrete GAIK Toolkit (`gaik`) components used

- **`gaik.software_components.llm.get_llm_config`** (`build_index.py`, `pipeline.py`, `app.py`): Resolves OpenAI provider credentials and model configuration cleanly from environment variables.
- **`gaik.software_components.transcriber.Transcriber`** (`pipeline.py` → `transcribe_audio_file()`): Transcribes live `.wav` voice descriptions in Finnish, Swedish, or English with `enhanced_transcript=True` and domain vocabulary prompting for Nordic second-hand brands.
- **`gaik.software_components.extractor.DataExtractor`, `ExtractionRequirements`, `FieldSpec`** (`pipeline.py` → `extract_donated_product()` & `generate_price_recommendation()`):
  1. Extracts structured `DonatedProduct` attributes constrained to the 26 category codes and 5 condition grades.
  2. Extracts a grounded `PriceRecommendation` (`suggested_price_eur`, `min_price_eur`, `max_price_eur`, `rationale`) from retrieved RAG context and deterministic formula anchors.
- **`gaik.software_components.RAG.embedder.Embedder`** (`build_index.py` & `pipeline.py`): Generates `text-embedding-3-small` embeddings in batches for 8,070+ reference documents, incoming product queries, and newly approved inventory items.
- **`gaik.software_components.RAG.vector_store.VectorStore`** (`build_index.py` & `pipeline.py`): Persistent Chroma vector database (`persist=True`) supporting metadata-filtered similarity search across `source_type` (`"sales_history"`, `"pricing_rule"`, `"market_reference"`) and `category_code`, plus live incremental `store.add(...)` upon item approval.

## Step-by-step setup and run instructions

### 1. Create and activate a virtual environment

From the `solution/` directory:

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

*(Uses lightweight CPU extras of `gaik` — no heavy GPU/PyTorch installation required.)*

### 3. Configure `.env`

Copy `.env.example` to `.env` inside `solution/` (or at the repository root) and add your OpenAI API key:

```bash
cp .env.example .env
```

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

*(Optional for live microphone `.wav` chunking via `pydub`: install `ffmpeg` on your system PATH if recording long audio clips; short clips and all 25 sample transcripts work without `ffmpeg`.)*

### 4. Build the persistent Chroma RAG index

```bash
python build_index.py
```

This embeds ~8,070 documents (`sales_history_2026.csv`, `pricing_rules.json`, and `reference_market_prices.csv`) into `solution/chroma_store/` so subsequent startups load instantaneously. Use `python build_index.py --force` to rebuild from scratch. *(Note: `pipeline.py` and `app.py` also invoke `ensure_index_ready()` automatically if `chroma_store/` does not yet exist.)*

### 5. Run the CLI smoke test (optional)

```bash
python pipeline.py
```

### 6. Launch the Streamlit sorting workstation

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (default `http://localhost:8501`). Approved items are validated and written to `../sample-outputs/approved_records.json`, rendered to `../sample-outputs/sample_price_label.html`, and immediately indexed into `solution/chroma_store/`.

## Missing-input, safety routing, and failure handling

- **Missing critical attributes (`needs_review` gate):** `DonatedProduct._validate_pricing_readiness_and_rules()` deterministically sets `needs_review = True` and populates `missing_fields` whenever `category_code`, `condition`, or `title_fi` is omitted from spoken input (for example, when an employee only states an item is untested or has an open bag). The Streamlit form highlights missing attributes in yellow and blocks final label printing until the employee selects the missing category/condition.
- **Safety & condition routing rules:**
  - Safety-restricted items (children's car seats/`turvaistuin`, cribs/`pinnasänky`, helmets/`kypärä`, cosmetics) are deterministically routed to `route = "disposal"` with `0.00 €` price and a red `"EI MYYNTIIN – HÄVITETTÄVÄ"` banner.
  - Clothing (`VAA-*`) in poor (`huono`) condition or with holes (`reikä`) is routed to `route = "textile_recycling"` with `0.00 €` price.
  - Untested electronics (`ELE-PIE`, `ELE-VIH` with `tested = False`) receive a `×0.5` discount and mandatory `"Testaamaton / Untested"` sticker note; incomplete puzzles/games (`LEL` with `complete = False`) receive `×0.5` and `"Puutteellinen"`.
  - Items recommended or priced above `150.00 €` automatically switch to `route = "manager_approval"` and `needs_review = True`.
- **Strict schema & rounding enforcement:** Post-extraction logic enforces official chain price endings (`0.50 €` / `1.00 €` / `5.00 €`) and `reference_market_prices.csv` floor benchmarks, and `approve_and_index()` runs `jsonschema.validate()` against `product_record_schema.json` before persisting any record.
