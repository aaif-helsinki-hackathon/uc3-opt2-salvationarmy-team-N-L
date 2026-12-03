# Sample inputs to match to the sample outputs

Synthetic sorting-room inputs from the GAIK Hackathon UC3 dataset. No real audio recordings or personal data are included.

| File | Description |
|---|---|
| `voice_transcripts.jsonl` | 25 speech-to-text transcripts (`VT-001`–`VT-025`) of store employees describing donated items in Finnish (`fi`) and Swedish (`sv`). Entries with `"option": 2` (`VT-007`–`VT-020`) omit an employee price and request an AI-assisted price recommendation; entries with `"option": 1` include an employee-stated price. All 25 are selectable directly in the Streamlit workstation (`solution/app.py`). |
| `option3_camera_cases.json` | Reference item list provided in the hackathon dataset for Option 3 camera experiments (included for dataset completeness; our solution implements **Option 2: Voice + AI-assisted price recommendation**). |

## Matching inputs for `sample-outputs/`

The generated artifacts in [`../../sample-outputs/`](../../sample-outputs/) (`approved_records.json` and `sample_price_label.html`) were produced by running `solution/pipeline.py` end-to-end on three Option 2 transcripts from `voice_transcripts.jsonl`:

1. **`VT-007`** (`store_id: "S01"`, Finnish) — *"Iittala Aalto-maljakko, kirkas, sataviiskymmentä millimetriä korkea, ei lohkeamia, erinomainen kunto."* (Standard design glassware with market benchmark floor).
2. **`VT-011`** (`store_id: "S04"`, Finnish) — *"Sony bluetooth-kaiutin, musta, ei laturia mukana, en ole testannut."* (Untested electronics triggering `needs_review = True`, `×0.5` discount, `'Testaamaton / Untested'` sticker note, and human-in-the-loop condition selection).
3. **`VT-017`** (`store_id: "S14"`, Swedish) — *"Herrskjorta, Hugo Boss, storlek 41, ljusblå, nyskick."* (Swedish transcript automatically normalized into Finnish label fields with premium brand tier pricing).
