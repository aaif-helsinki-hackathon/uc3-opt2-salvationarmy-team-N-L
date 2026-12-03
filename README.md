# Salvation Army Charity Store Voice-Assisted Pricing & Labelling (Option 2)

Sorting-room employees across the Salvation Army's (*Pelastusarmeija*) 14 charity stores in Finland must inspect, classify, price, and barcode-label hundreds of unique donated items every day without a product master or barcode catalog. Manual form entry slows hands-on sorting, while inconsistent brand and category knowledge leads to underpriced design goods or overpriced slow-moving stock. This solution lets employees describe donated items hands-free by voice (in Finnish, Swedish, or English), retrieves comparable 2026 store sales, chain pricing rules, and second-hand market benchmarks via RAG to recommend a grounded EUR price, enforces safety/condition routing with human-in-the-loop review, and generates validated inventory records plus printable `50 × 30 mm` Code128B price stickers.

- **Team:** Nurkki & Lurkki, Lasse Nordqvist, Johannes Lunkka
- **GAIK use:**
  - `gaik.software_components.transcriber.Transcriber` (`enhanced_transcript=True`) for multilingual voice-to-text in [`solution/pipeline.py`](solution/pipeline.py) (`transcribe_audio_file()`).
  - `gaik.software_components.extractor.DataExtractor`, `ExtractionRequirements`, and `FieldSpec` for schema-aligned `DonatedProduct` attribute extraction and grounded `PriceRecommendation` synthesis in [`solution/pipeline.py`](solution/pipeline.py) (`extract_donated_product()`, `generate_price_recommendation()`).
  - `gaik.software_components.RAG.embedder.Embedder` and `gaik.software_components.RAG.vector_store.VectorStore` (persistent Chroma store) for indexing and metadata-filtered retrieval over 8,070+ historical sales, chain pricing rules, market benchmarks, and live-approved items in [`solution/build_index.py`](solution/build_index.py) and [`solution/pipeline.py`](solution/pipeline.py).
  - `gaik.software_components.llm.get_llm_config` for provider configuration in `build_index.py`, `pipeline.py`, and `app.py`.
- **Setup:** Python 3.11+, virtual environment, lightweight CPU dependencies via `cd solution && pip install -r requirements.txt`, and `OPENAI_API_KEY` configured in `solution/.env` (copied from [`solution/.env.example`](solution/.env.example); no secrets committed). Optional `ffmpeg` on PATH only if chunking multi-minute `.wav` recordings.
- **Run:**
  1. `cd solution`
  2. `python build_index.py` *(builds persistent `solution/chroma_store/` from `../context-data/reference-data/`)*
  3. `streamlit run app.py` *(launches interactive workstation UI; CLI smoke test also available via `python pipeline.py`)*
  4. Approved items are validated against `product_record_schema.json` and written to [`sample-outputs/approved_records.json`](sample-outputs/approved_records.json) and [`sample-outputs/sample_price_label.html`](sample-outputs/sample_price_label.html), and immediately indexed into `solution/chroma_store/`.
- **Status and limitations:** End-to-end **Option 2** workflow is fully implemented and verified (live microphone transcription, 25 sample transcript runner, deterministic chain formula + Chroma RAG comparables, `needs_review` human-in-the-loop gate, safety/recycling/manager-approval routing, strict JSON Schema validation, live Chroma re-indexing, and `50 × 30 mm` Code128B SVG/HTML sticker rendering). Thermal printer output is rendered as print-ready HTML/SVG (`window.print()`) rather than direct ZPL/USB hardware spooling, and reference/sales datasets are synthetic hackathon data.

## Submission files

- **Use case:** [Completed GenAI Product Canvas](docs/USE_CASE_CANVAS.md).
- **Code/configuration:** Runnable Python & Streamlit implementation in [`solution/`](solution/) ([setup guide](solution/README.md)).
- **Context and sample inputs:** Synthetic reference data, 2026 sales history, voice transcripts, and `50 × 30 mm` sticker template in [`context-data/`](context-data/).
- **Sample outputs:** Actual generated product records (`approved_records.json`) and rendered barcode stickers (`sample_price_label.html`) in [`sample-outputs/`](sample-outputs/) ([inspection notes](sample-outputs/README.md)).
- **Optional demo:** [Live walkthrough and demo/screenshot placeholders](docs/DEMONSTRATION_OPTIONAL.md).
