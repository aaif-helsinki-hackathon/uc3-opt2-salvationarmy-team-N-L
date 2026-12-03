import hashlib
import html
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_SOL_DIR = Path(__file__).resolve().parent
load_dotenv(_SOL_DIR / ".env")
load_dotenv(_SOL_DIR.parent / ".env")

import streamlit as st
import streamlit.components.v1 as components
from gaik.software_components.extractor import DataExtractor
from gaik.software_components.llm import get_llm_config
from gaik.software_components.RAG.embedder import Embedder
from gaik.software_components.RAG.vector_store import VectorStore

from build_index import DEFAULT_PERSIST_PATH, ensure_index_ready
from pipeline import (
    CATEGORIES_BY_CODE,
    CATEGORIES_LIST,
    CONDITIONS_MAP,
    ComparableHit,
    PipelineResult,
    STORES_BY_ID,
    STORES_LIST,
    approve_and_index,
    load_approved_records,
    load_label_template,
    load_sample_transcripts,
    render_price_sticker_html,
    run_pricing_pipeline,
)

st.set_page_config(
    page_title="Pelastusarmeija · AI Pricing & Labelling Workstation",
    page_icon="🏷️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Cached GAIK Resources & Reference Data
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading persistent Chroma RAG index & GAIK OpenAI components...")
def get_shared_resources() -> tuple[dict[str, Any], VectorStore, Embedder, DataExtractor]:
    config = get_llm_config("openai")
    vector_store = ensure_index_ready(DEFAULT_PERSIST_PATH)
    embedder = Embedder(
        config=config,
        model=config.get("embedding_model") or "text-embedding-3-small",
    )
    extractor = DataExtractor(config=config)
    return config, vector_store, embedder, extractor


config, vector_store, embedder, extractor = get_shared_resources()
sample_transcripts = load_sample_transcripts()
label_template = load_label_template()

# Initialize session state
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "run_counter" not in st.session_state:
    st.session_state.run_counter = 0
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None
if "last_approved_record" not in st.session_state:
    st.session_state.last_approved_record = None
if "selected_store_id" not in st.session_state:
    st.session_state.selected_store_id = "S01"
if "employee_id" not in st.session_state:
    st.session_state.employee_id = "E194"
if "input_mode_used" not in st.session_state:
    st.session_state.input_mode_used = "voice+ai"


# ---------------------------------------------------------------------------
# Header & Store Context Bar
# ---------------------------------------------------------------------------

st.title("🏷️ Pelastusarmeija · Charity Store AI Pricing & Labelling")
st.caption(
    "Option 2 PoC — Voice input with GAIK `Transcriber`, schema-aligned `DataExtractor`, "
    "persistent Chroma `VectorStore` RAG, and official 50×30 mm Code128 label generation."
)

hdr_col1, hdr_col2, hdr_col3 = st.columns([2.6, 1.0, 1.2])

store_ids = [s["store_id"] for s in STORES_LIST]
with hdr_col1:
    selected_store_id = st.selectbox(
        "Store Workstation (`context-data/reference-data/stores.csv`)",
        options=store_ids,
        index=store_ids.index(st.session_state.selected_store_id)
        if st.session_state.selected_store_id in store_ids
        else 0,
        format_func=lambda sid: (
            f"{sid} — {STORES_BY_ID[sid]['store_name']} "
            f"({STORES_BY_ID[sid]['city']} · Zone {STORES_BY_ID[sid]['price_zone']} · "
            f"{STORES_BY_ID[sid]['label_printer']})"
        ),
    )
    st.session_state.selected_store_id = selected_store_id

with hdr_col2:
    employee_id = st.text_input("Employee ID", value=st.session_state.employee_id)
    st.session_state.employee_id = employee_id.strip() or "E101"

current_store = STORES_BY_ID[selected_store_id]
with hdr_col3:
    st.metric(
        label=f"Chroma RAG Index (Zone {current_store['price_zone']})",
        value=f"{vector_store.count():,} docs",
        delta=f"Printer: {current_store['label_printer']}",
    )

st.divider()

# ---------------------------------------------------------------------------
# Voice Input & Sample Transcript Backup Section
# ---------------------------------------------------------------------------

input_col_mic, input_col_sample = st.columns([1.0, 1.25], gap="large")

with input_col_mic:
    st.subheader("🎙️ 1. Live Voice Recording")
    audio_value = st.audio_input("Describe the donated item (Finnish or English)")
    if audio_value is not None:
        audio_bytes = audio_value.getvalue()
        audio_hash = hashlib.sha256(audio_bytes).hexdigest()
        if audio_hash != st.session_state.last_audio_hash:
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                    tmp_file.write(audio_bytes)
                    tmp_path = tmp_file.name

                with st.status("Running Voice → GAIK Extraction → Chroma RAG Pipeline...", expanded=True) as status:
                    result = run_pricing_pipeline(
                        audio_path=tmp_path,
                        store_id=st.session_state.selected_store_id,
                        vector_store=vector_store,
                        embedder=embedder,
                        extractor=extractor,
                        config=config,
                        progress_callback=lambda msg: status.write(f"⏳ {msg}"),
                    )
                    status.update(label="✅ Voice transcription & AI price recommendation ready!", state="complete", expanded=False)

                st.session_state.last_audio_hash = audio_hash
                st.session_state.pipeline_result = result
                st.session_state.last_approved_record = None
                st.session_state.input_mode_used = "voice+ai"
                st.session_state.run_counter += 1
                st.rerun()
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

with input_col_sample:
    st.subheader("📋 Sample Transcripts / Backup")
    # Order Option 2 samples first for convenience while keeping all 25 available
    sorted_samples = sorted(
        sample_transcripts,
        key=lambda s: (0 if s.get("option") == 2 else 1, s["transcript_id"]),
    )
    sample_by_id = {s["transcript_id"]: s for s in sorted_samples}

    selected_tid = st.selectbox(
        "Select from `context-data/sample-inputs/voice_transcripts.jsonl`",
        options=list(sample_by_id.keys()),
        format_func=lambda tid: (
            f"{tid} [Opt {sample_by_id[tid]['option']} · {sample_by_id[tid]['store_id']} · "
            f"{sample_by_id[tid]['language']}] — {sample_by_id[tid]['transcript'][:68]}..."
        ),
    )
    chosen_sample = sample_by_id[selected_tid]
    st.caption(f"**Transcript ({chosen_sample['transcript_id']}):** *\"{chosen_sample['transcript']}\"*")

    opt_c1, opt_c2 = st.columns([1.3, 1.0])
    with opt_c1:
        sync_sample_store = st.checkbox(
            f"Switch to sample's store ({chosen_sample['store_id']}) & employee ({chosen_sample['employee_id']})",
            value=True,
        )
    with opt_c2:
        run_sample_clicked = st.button(
            "▶️ Analyze Sample Transcript",
            type="primary",
            use_container_width=True,
        )

    if run_sample_clicked:
        active_store = chosen_sample["store_id"] if sync_sample_store else st.session_state.selected_store_id
        if sync_sample_store:
            st.session_state.selected_store_id = chosen_sample["store_id"]
            st.session_state.employee_id = chosen_sample["employee_id"]

        with st.status(f"Processing {chosen_sample['transcript_id']} through GAIK Extractor + Chroma RAG...", expanded=True) as status:
            result = run_pricing_pipeline(
                transcript=chosen_sample["transcript"],
                store_id=active_store,
                vector_store=vector_store,
                embedder=embedder,
                extractor=extractor,
                config=config,
                progress_callback=lambda msg: status.write(f"⏳ {msg}"),
            )
            status.update(label=f"✅ {chosen_sample['transcript_id']} analyzed!", state="complete", expanded=False)

        st.session_state.pipeline_result = result
        st.session_state.last_approved_record = None
        st.session_state.input_mode_used = "voice+ai"
        st.session_state.run_counter += 1
        st.rerun()

    with st.expander("⌨️ Or test a custom typed description"):
        custom_text = st.text_area(
            "Custom Finnish/English item description",
            placeholder="e.g. Marimekko Unikko muki, kaksi kappaletta, uudenveroinen kunto.",
            height=68,
        )
        if st.button("Analyze Custom Description") and custom_text.strip():
            with st.status("Analyzing custom description...", expanded=True) as status:
                result = run_pricing_pipeline(
                    transcript=custom_text.strip(),
                    store_id=st.session_state.selected_store_id,
                    vector_store=vector_store,
                    embedder=embedder,
                    extractor=extractor,
                    config=config,
                    progress_callback=lambda msg: status.write(f"⏳ {msg}"),
                )
                status.update(label="✅ Custom description analyzed!", state="complete", expanded=False)
            st.session_state.pipeline_result = result
            st.session_state.last_approved_record = None
            st.session_state.input_mode_used = "voice+ai"
            st.session_state.run_counter += 1
            st.rerun()

# ---------------------------------------------------------------------------
# Human-in-the-Loop Review Form & RAG Comparables
# ---------------------------------------------------------------------------

res: PipelineResult | None = st.session_state.pipeline_result

if res is not None:
    st.divider()
    run_id = st.session_state.run_counter
    prod = res.product
    rec = res.recommendation

    review_col, comp_col = st.columns([1.15, 1.05], gap="large")

    with review_col:
        st.subheader("🧑‍💼 2. Human-in-the-Loop Review & Pricing")

        st.info(f"**Spoken Transcript:** \"{res.transcript}\"")
        if res.raw_transcript and res.raw_transcript != res.transcript:
            st.caption(f"Raw ASR before `TranscriptEnhancer`: *\"{res.raw_transcript}\"*")

        # Highlight needs_review / missing critical attributes / routing rules
        if prod.needs_review:
            reasons: list[str] = []
            if prod.missing_fields:
                reasons.append(f"Missing critical fields: **{', '.join(prod.missing_fields)}**")
            if prod.route == "disposal":
                reasons.append("Safety policy: **Not accepted for resale — route to `disposal`**")
            elif prod.route == "textile_recycling":
                reasons.append("Condition policy: **Poor-condition clothing — route to `textile_recycling`**")
            elif prod.route == "manager_approval":
                reasons.append("High-value item (>150 €): **Requires `manager_approval`**")
            if prod.category_code in {"ELE-PIE", "ELE-VIH"} and prod.attributes.tested is False:
                reasons.append("Untested electronics: **x0.5 discount & `'Testaamaton / Untested'` sticker note**")
            if prod.category_code == "LEL" and prod.attributes.complete is False:
                reasons.append("Incomplete game/puzzle: **x0.5 discount & `'Puutteellinen'` sticker note**")

            st.warning(
                "⚠️ **Human Review Required (`needs_review = True`)**\n\n"
                + "\n".join(f"- {r}" for r in reasons)
            )
        else:
            st.success("✅ All critical pricing attributes extracted cleanly (`needs_review = False`).")

        # AI Price Recommendation Card
        p_c1, p_c2, p_c3 = st.columns(3)
        p_c1.metric(
            "AI Suggested Price",
            f"{rec.suggested_price_eur:.2f} €".replace(".", ","),
        )
        p_c2.metric(
            "Recommended Range",
            f"{rec.min_price_eur:.2f}–{rec.max_price_eur:.2f} €".replace(".", ","),
        )
        anchor_val = res.formula_anchor.get("formula_price_eur")
        p_c3.metric(
            "Chain Formula Anchor",
            f"{anchor_val:.2f} €".replace(".", ",") if anchor_val is not None else "N/A",
            delta=f"Zone {STORES_BY_ID[res.store_id]['price_zone']}",
        )
        st.markdown(f"**AI Pricing Rationale:** {rec.rationale}")
        if prod.employee_stated_price_eur is not None:
            st.caption(
                f"ℹ️ Speaker also mentioned an employee price in transcript: **{prod.employee_stated_price_eur:.2f} €**"
            )

        # Editable Review Form
        cat_options = [""] + [c["category_code"] for c in CATEGORIES_LIST]
        default_cat_idx = (
            cat_options.index(prod.category_code)
            if prod.category_code in cat_options
            else 0
        )

        cond_options = [""] + list(CONDITIONS_MAP.keys())
        default_cond_idx = (
            cond_options.index(prod.condition)
            if prod.condition in cond_options
            else 0
        )

        route_options = ["sell", "textile_recycling", "disposal", "manager_approval"]
        default_route_idx = (
            route_options.index(prod.route) if prod.route in route_options else 0
        )

        with st.form(key=f"review_form_{run_id}"):
            f_title = st.text_input(
                "Finnish Label Title (`title_fi`, max 32 chars on sticker) *",
                value=prod.title_fi,
                help="Truncated to 32 characters on the 50×30 mm physical sticker.",
            )

            fc1, fc2 = st.columns(2)
            with fc1:
                f_cat = st.selectbox(
                    "Product Category (`category_code`) *",
                    options=cat_options,
                    index=default_cat_idx,
                    format_func=lambda code: (
                        "⚠️ — Select missing category —"
                        if code == ""
                        else f"{code} · {CATEGORIES_BY_CODE[code]['name_fi']} ({CATEGORIES_BY_CODE[code]['name_en']})"
                    ),
                )
            with fc2:
                f_cond = st.selectbox(
                    "Condition Grade (`condition`) *",
                    options=cond_options,
                    index=default_cond_idx,
                    format_func=lambda c: (
                        "⚠️ — Select missing condition —"
                        if c == ""
                        else f"{c} ({CONDITIONS_MAP[c]['en']} · {CONDITIONS_MAP[c]['factor']}x)"
                    ),
                )

            fc3, fc4 = st.columns(2)
            with fc3:
                f_brand = st.text_input("Brand (`brand`)", value=prod.brand or "")
            with fc4:
                f_route = st.selectbox(
                    "Item Route (`route`)",
                    options=route_options,
                    index=default_route_idx,
                )

            f_desc = st.text_input(
                "Description / Notes (`description_fi`)",
                value=prod.description_fi or "",
            )

            st.markdown("**Category & Extracted Attributes (`attributes`)**")
            raw_attrs = prod.attributes.model_dump()
            active_cat_attrs = (
                [a for a in CATEGORIES_BY_CODE.get(f_cat or prod.category_code or "", {}).get("attributes", []) if a != "brand"]
            )
            populated_attrs = [k for k, v in raw_attrs.items() if v is not None and v != ""]
            shown_attr_keys = list(dict.fromkeys([*active_cat_attrs, *populated_attrs]))
            if not shown_attr_keys:
                shown_attr_keys = ["size", "color", "material"]

            edited_attrs: dict[str, Any] = {}
            attr_cols = st.columns(min(3, max(1, len(shown_attr_keys))))
            for idx, attr_key in enumerate(shown_attr_keys):
                col = attr_cols[idx % len(attr_cols)]
                cur_val = raw_attrs.get(attr_key)
                with col:
                    if attr_key in {"tested", "complete"}:
                        bool_opts = ["(not set)", "True", "False"]
                        b_idx = 1 if cur_val is True else (2 if cur_val is False else 0)
                        picked = st.selectbox(
                            f"`{attr_key}`",
                            options=bool_opts,
                            index=b_idx,
                            key=f"attr_{attr_key}_{run_id}",
                        )
                        if picked == "True":
                            edited_attrs[attr_key] = True
                        elif picked == "False":
                            edited_attrs[attr_key] = False
                    elif attr_key == "quantity":
                        q_val = int(cur_val) if cur_val is not None else 1
                        q_out = st.number_input(
                            "`quantity`",
                            min_value=1,
                            max_value=100,
                            value=max(1, q_val),
                            step=1,
                            key=f"attr_qty_{run_id}",
                        )
                        edited_attrs["quantity"] = int(q_out)
                    else:
                        s_out = st.text_input(
                            f"`{attr_key}`",
                            value="" if cur_val is None else str(cur_val),
                            key=f"attr_{attr_key}_{run_id}",
                        )
                        if s_out.strip():
                            edited_attrs[attr_key] = s_out.strip()

            pc1, pc2 = st.columns([1.2, 1.0])
            with pc1:
                f_notes_str = st.text_input(
                    "Sticker Notes (`label_notes`, comma-separated)",
                    value=", ".join(prod.label_notes),
                    help="e.g. Testaamaton / Untested, Puutteellinen",
                )
            with pc2:
                f_price = st.number_input(
                    "Final Approved Price (EUR) *",
                    min_value=0.0,
                    max_value=5000.0,
                    value=float(rec.suggested_price_eur),
                    step=0.50,
                    format="%.2f",
                )

            approve_submitted = st.form_submit_button(
                "✅ Approve & Print Label",
                type="primary",
                use_container_width=True,
            )

        if approve_submitted:
            validation_errors: list[str] = []
            if not f_title.strip():
                validation_errors.append("`title_fi` is required.")
            if not f_cat:
                validation_errors.append("Please select a valid `category_code` before approving.")
            if not f_cond:
                validation_errors.append("Please select a `condition` grade before approving.")

            if validation_errors:
                for err in validation_errors:
                    st.error(err)
            else:
                notes_list = [n.strip() for n in f_notes_str.split(",") if n.strip()]
                # Enforce automatic safety notes if employee set tested=False or complete=False
                if f_cat in {"ELE-PIE", "ELE-VIH"} and edited_attrs.get("tested") is False:
                    if "Testaamaton / Untested" not in notes_list:
                        notes_list.append("Testaamaton / Untested")
                if f_cat == "LEL" and edited_attrs.get("complete") is False:
                    if "Puutteellinen" not in notes_list:
                        notes_list.append("Puutteellinen")

                effective_route = f_route
                if f_price > 150.0 and effective_route == "sell":
                    effective_route = "manager_approval"

                saved_record = approve_and_index(
                    store_id=st.session_state.selected_store_id,
                    category_code=f_cat,
                    title_fi=f_title.strip(),
                    condition=f_cond,
                    final_price_eur=float(f_price),
                    recommended_price_eur=float(rec.suggested_price_eur),
                    registered_by=st.session_state.employee_id,
                    description_fi=f_desc.strip() or None,
                    brand=f_brand.strip() or None,
                    attributes=edited_attrs,
                    label_notes=notes_list,
                    route=effective_route,
                    input_mode=st.session_state.input_mode_used,
                    vector_store=vector_store,
                    embedder=embedder,
                    config=config,
                )
                st.session_state.last_approved_record = saved_record
                st.rerun()

    # Right Column: Official Price Sticker (when approved) + Retrieved RAG Comparables
    with comp_col:
        if st.session_state.last_approved_record is not None:
            approved_rec = st.session_state.last_approved_record
            st.subheader("🖨️ Official 50×30 mm Price Label")
            st.success(
                f"Registered **{approved_rec['product_id']}** (`{approved_rec['price_source']}`) — "
                f"saved to `sample-outputs/approved_records.json` and indexed live into `chroma_store`!"
            )
            sticker_html = render_price_sticker_html(
                record=approved_rec,
                store_info=STORES_BY_ID[approved_rec["store_id"]],
                template=label_template,
                scale=2.3,
            )
            components.html(sticker_html, height=320, scrolling=False)

            with st.expander("📄 Validated Product Record JSON (`product_record_schema.json`)", expanded=False):
                st.json(approved_rec)

        st.subheader("🔎 3. Retrieved RAG Comparables")
        sales_hits: list[ComparableHit] = res.comparables.get("sales_history", [])
        rule_hits: list[ComparableHit] = res.comparables.get("pricing_rule", [])
        market_hits: list[ComparableHit] = res.comparables.get("market_reference", [])

        tab_sales, tab_market, tab_rules = st.tabs(
            [
                f"📈 2026 Sales History ({len(sales_hits)})",
                f"🛒 Market Benchmarks ({len(market_hits)})",
                f"📏 Chain Pricing Rules ({len(rule_hits)})",
            ]
        )

        with tab_sales:
            if not sales_hits:
                st.caption("No comparable sales found.")
            for hit in sales_hits:
                m = hit.metadata
                is_live = m.get("origin") == "live_approved"
                sold = m.get("sold", False)
                badge = (
                    "🆕 LIVE INVENTORY"
                    if is_live
                    else ("✅ SOLD" if sold else "⏳ UNSOLD")
                )
                price_disp = (
                    f"{float(m['sold_price_eur']):.2f} € (init {float(m['initial_price_eur']):.2f} €)"
                    if sold and m.get("sold_price_eur") is not None
                    else f"{float(m.get('initial_price_eur', 0.0)):.2f} €"
                )
                with st.container(border=True):
                    st.markdown(
                        f"**{m.get('item_id', '')}** · {badge} · **{price_disp}** "
                        f"· `sim={hit.score:.3f}`"
                    )
                    st.caption(hit.content)

        with tab_market:
            if not market_hits:
                st.caption("No market reference benchmarks found.")
            for hit in market_hits:
                m = hit.metadata
                with st.container(border=True):
                    st.markdown(
                        f"**{m.get('brand', '—')} — {m.get('item', '')}** (`{m.get('category_code', '')}`) · "
                        f"**{m.get('typical_resale_low_eur', 0)}–{m.get('typical_resale_high_eur', 0)} €** "
                        f"· `sim={hit.score:.3f}`"
                    )
                    st.caption(hit.content)

        with tab_rules:
            for hit in rule_hits:
                m = hit.metadata
                with st.container(border=True):
                    st.markdown(
                        f"**{m.get('document_id', 'RULE')}** (`{m.get('rule_kind', 'rule')}`) "
                        f"· `sim={hit.score:.3f}`"
                    )
                    st.caption(hit.content)

        with st.expander("🧮 Deterministic Chain Formula Breakdown"):
            st.json(res.formula_anchor)

# ---------------------------------------------------------------------------
# Footer: Live Approved Inventory Log
# ---------------------------------------------------------------------------

approved_all = load_approved_records()
if approved_all:
    st.divider()
    with st.expander(f"📦 Registered Session Inventory (`sample-outputs/approved_records.json` — {len(approved_all)} items)", expanded=False):
        st.dataframe(
            [
                {
                    "product_id": r["product_id"],
                    "store_id": r["store_id"],
                    "category_code": r["category_code"],
                    "title_fi": r["title_fi"],
                    "brand": r.get("brand", ""),
                    "condition": r["condition"],
                    "recommended_eur": r.get("recommended_price_eur"),
                    "final_price_eur": r["final_price_eur"],
                    "price_source": r["price_source"],
                    "route": r.get("route", "sell"),
                    "registered_at": r["registered_at"],
                }
                for r in reversed(approved_all)
            ],
            use_container_width=True,
        )
