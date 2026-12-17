"""Streamlit frontend for the Exam-Oriented RAG Study Assistant."""

from __future__ import annotations

import csv
import html
import io
import os
import time

import pandas as pd
import streamlit as st

from rag_engine import (
    ABSTENTION_MESSAGE,
    DEFAULT_ABSTENTION_THRESHOLD,
    STUDY_MODES,
    RetrievedChunk,
    StudyRAGEngine,
    extract_questions_from_text,
    find_chunk_overlap,
    get_groq_api_key,
    get_groq_model,
    parse_pdf,
    should_abstain,
)

st.set_page_config(
    page_title="ExamPrep RAG — BTech Study Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_engine() -> StudyRAGEngine:
    """Initialize and cache the persistent ChromaDB-backed RAG engine."""
    return StudyRAGEngine()


def _init_session_state() -> None:
    defaults = {
        "messages": [],
        "pending_prompt": None,
        "inspector_query_results": None,
        "mock_paper_md": None,
        "flashcards": None,
        "pyq_text_input": "",
        "pyq_last_upload": None,
        "pyq_results": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _serialize_chunks(chunks: list[RetrievedChunk]) -> list[dict]:
    """Convert RetrievedChunk dataclasses into JSON/session-serializable dicts."""
    return [
        {
            "source": c.source,
            "page": c.page,
            "text": c.text,
            "vector_score": c.vector_score,
            "bm25_score": c.bm25_score,
            "similarity": c.similarity,
        }
        for c in chunks
    ]


def _render_sources(sources: list[dict | RetrievedChunk]) -> None:
    """Render expandable retrieved source chunks with page citations and scores."""
    if not sources:
        return

    with st.expander(f"📚 Retrieved Sources ({len(sources)} chunks)", expanded=False):
        for idx, item in enumerate(sources, start=1):
            if isinstance(item, RetrievedChunk):
                source = item.source
                page = item.page
                text = item.text
                v_score = item.vector_score
                b_score = item.bm25_score
                sim = item.similarity
            else:
                source = item["source"]
                page = item["page"]
                text = item["text"]
                v_score = item["vector_score"]
                b_score = item["bm25_score"]
                sim = item.get("similarity", 0.0)

            st.markdown(
                f"**[{idx}] {source} — Page {page}** "
                f"`Similarity: {sim:.2f} | Vector: {v_score:.2f} | BM25: {b_score:.2f}`"
            )
            st.caption(text[:450] + ("..." if len(text) > 450 else ""))
            if idx < len(sources):
                st.divider()


def _render_sidebar(
    engine: StudyRAGEngine,
) -> tuple[str, int, float, int, int, list[str] | None]:
    """Render sidebar controls for PDF ingestion, document filter, and exam mode."""
    with st.sidebar:
        st.title("🎓 ExamPrep RAG")
        st.caption("4th-Year BTech Exam-Oriented Study Assistant")
        st.divider()

        if not get_groq_api_key():
            entered_key = st.text_input(
                "Groq API Key",
                type="password",
                placeholder="gsk_...",
                help="Used for this session only; your .env file is not modified.",
            )
            if entered_key.strip():
                os.environ["GROQ_API_KEY"] = entered_key.strip()

        st.caption(f"🤖 Model: `{get_groq_model()}`")

        # Study Mode & Retrieval Controls
        st.subheader("📝 Exam Study Mode")
        study_mode = st.selectbox(
            "Response format",
            options=list(STUDY_MODES.keys()),
            index=1,
            help="Tailors the answer structure to university exam marking schemes.",
        )

        top_k = st.slider(
            "Context chunks to retrieve (top-k)",
            min_value=3,
            max_value=10,
            value=5,
            step=1,
        )

        abstention_threshold = st.slider(
            "Abstention threshold",
            min_value=0.0,
            max_value=0.70,
            value=DEFAULT_ABSTENTION_THRESHOLD,
            step=0.05,
            help="Queries whose best hybrid similarity falls below this threshold are rejected as out-of-scope.",
        )

        with st.expander("⚙️ Chunking Settings", expanded=False):
            chunk_size = st.number_input("Chunk size (chars)", 300, 2000, 850, 50)
            chunk_overlap = st.number_input("Chunk overlap (chars)", 0, 500, 150, 25)

        st.divider()

        # PDF Ingestion
        st.subheader("📄 Upload Study PDFs")
        uploaded_files = st.file_uploader(
            "Notes, textbooks, or question banks",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if st.button(
            "Index Uploaded PDFs",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        ):
            for uploaded in uploaded_files:
                with st.spinner(f"Parsing & indexing {uploaded.name}..."):
                    try:
                        stats = engine.ingest_pdf(
                            pdf_bytes=uploaded.getvalue(),
                            filename=uploaded.name,
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                        )
                        st.success(
                            f"Indexed **{stats['source']}**: "
                            f"{stats['pages_parsed']} pages, {stats['chunk_count']} chunks "
                            f"({stats['parser']})."
                        )
                    except Exception as exc:
                        st.error(f"Failed on {uploaded.name}: {exc}")

        st.divider()

        # Indexed Knowledge Base Management
        docs = engine.list_documents()
        st.subheader(f"🗂️ Indexed Library ({len(docs)})")

        selected_sources: list[str] | None = None
        if not docs:
            st.info("No PDFs indexed yet. Upload lecture notes or syllabus PDFs above.")
        else:
            doc_names = [d["source"] for d in docs]
            selected = st.multiselect(
                "Filter search to specific PDFs",
                options=doc_names,
                default=doc_names,
            )
            selected_sources = list(selected)
            if not selected_sources:
                st.warning("Select at least one PDF above to enable search.")

            for doc in docs:
                col_info, col_del = st.columns([4, 1])
                with col_info:
                    st.caption(
                        f"**{doc['source']}**\n\n{doc['pages']} pages · {doc['chunks']} chunks"
                    )
                with col_del:
                    if st.button(
                        "🗑️", key=f"del_{doc['source']}", help=f"Remove {doc['source']}"
                    ):
                        engine.delete_document(doc["source"])
                        st.rerun()

            col_clear_chat, col_clear_db = st.columns(2)
            with col_clear_chat:
                if st.button("Clear Chat", use_container_width=True):
                    st.session_state.messages = []
                    st.rerun()
            with col_clear_db:
                if st.button("Reset DB", use_container_width=True):
                    engine.clear_database()
                    st.rerun()

        return (
            study_mode,
            top_k,
            abstention_threshold,
            int(chunk_size),
            int(chunk_overlap),
            selected_sources,
        )


def _render_study_chat_tab(
    engine: StudyRAGEngine,
    docs: list[dict],
    study_mode: str,
    top_k: int,
    abstention_threshold: float,
    selected_sources: list[str] | None,
) -> None:
    """Tab 1: Grounded Exam Study Chat with citations, abstention, and latency."""
    if not st.session_state.messages:
        st.markdown("#### Quick Study Prompts")
        quick_prompts = [
            "Summarize the most important exam concepts and definitions from these notes.",
            "Generate 3 exam-style MCQs with answers and explanations.",
            "List key formulas, algorithms, or theorems we should memorize.",
            "Explain the main architecture or workflow in a 10-mark exam format.",
        ]
        cols = st.columns(2)
        for idx, q_text in enumerate(quick_prompts):
            with cols[idx % 2]:
                if st.button(q_text, use_container_width=True, disabled=not docs):
                    st.session_state.pending_prompt = q_text
                    st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("metrics"):
                    st.caption(msg["metrics"])
                if msg.get("sources"):
                    _render_sources(msg["sources"])

    user_input = st.chat_input(
        "Ask an exam question from your uploaded PDFs..."
        if docs
        else "Upload and index a PDF in the sidebar to start studying...",
        disabled=not docs,
    )
    prompt = st.session_state.pending_prompt or user_input
    st.session_state.pending_prompt = None

    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not get_groq_api_key():
            error_msg = (
                "Please set `GROQ_API_KEY` in your `.env` file or enter it in the sidebar."
            )
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            return

        t0 = time.perf_counter()
        with st.spinner("Searching notes with hybrid retrieval..."):
            chunks = engine.retrieve(
                query=prompt,
                top_k=top_k,
                selected_sources=selected_sources,
            )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        if should_abstain(chunks, threshold=abstention_threshold):
            best_sim = max((c.similarity for c in chunks), default=0.0)
            abstain_note = (
                f"{ABSTENTION_MESSAGE}\n\n"
                f"*(Guardrail triggered: top similarity `{best_sim:.2f}` < threshold `{abstention_threshold:.2f}`)*"
            )
            st.warning(abstain_note)
            metrics_line = (
                f"⏱️ Retrieval: {retrieval_ms:.0f} ms · Top Similarity: {best_sim:.2f} "
                f"(Threshold: {abstention_threshold:.2f}) · Abstained"
            )
            st.caption(metrics_line)
            serialized = _serialize_chunks(chunks)
            _render_sources(serialized)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": abstain_note,
                    "metrics": metrics_line,
                    "sources": serialized,
                }
            )
            return

        try:
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            t_gen = time.perf_counter()
            answer_text = st.write_stream(
                engine.stream_answer(
                    question=prompt,
                    chunks=chunks,
                    study_mode=study_mode,
                    chat_history=history,
                )
            )
            gen_s = time.perf_counter() - t_gen
            best_sim = max(c.similarity for c in chunks)
            metrics_line = (
                f"⏱️ Retrieval: {retrieval_ms:.0f} ms · Generation: {gen_s:.2f} s · "
                f"Top Similarity: {best_sim:.2f}"
            )
            st.caption(metrics_line)
            serialized_sources = _serialize_chunks(chunks)
            _render_sources(serialized_sources)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "metrics": metrics_line,
                    "sources": serialized_sources,
                }
            )
        except Exception as exc:
            err_text = f"Error generating answer from Groq: {exc}"
            st.error(err_text)
            st.session_state.messages.append({"role": "assistant", "content": err_text})


def _highlight_chunk_html(text: str, overlap: str, position: str) -> str:
    """Safely render chunk text in a styled container with highlighted overlap."""
    if not overlap:
        body = html.escape(text).replace("\n", "<br>")
    elif position == "end" and text.endswith(overlap):
        prefix = text[: -len(overlap)]
        body = (
            html.escape(prefix).replace("\n", "<br>")
            + "<mark style='background:#facc15;color:#111827;padding:1px 3px;border-radius:3px;'>"
            + html.escape(overlap).replace("\n", "<br>")
            + "</mark>"
        )
    elif position == "start" and text.startswith(overlap):
        suffix = text[len(overlap) :]
        body = (
            "<mark style='background:#facc15;color:#111827;padding:1px 3px;border-radius:3px;'>"
            + html.escape(overlap).replace("\n", "<br>")
            + "</mark>"
            + html.escape(suffix).replace("\n", "<br>")
        )
    else:
        idx = text.rfind(overlap) if position == "end" else text.find(overlap)
        if idx != -1:
            before = text[:idx]
            after = text[idx + len(overlap) :]
            body = (
                html.escape(before).replace("\n", "<br>")
                + "<mark style='background:#facc15;color:#111827;padding:1px 3px;border-radius:3px;'>"
                + html.escape(overlap).replace("\n", "<br>")
                + "</mark>"
                + html.escape(after).replace("\n", "<br>")
            )
        else:
            body = html.escape(text).replace("\n", "<br>")

    return (
        "<div style='border:1px solid rgba(148,163,184,0.3);border-radius:8px;"
        "padding:12px;font-size:0.88rem;line-height:1.5;max-height:320px;overflow-y:auto;'>"
        f"{body}</div>"
    )


def _render_inspector_tab(
    engine: StudyRAGEngine,
    docs: list[dict],
    top_k: int,
    abstention_threshold: float,
    chunk_overlap: int,
    selected_sources: list[str] | None,
) -> None:
    """Tab 2: Interactive Chunking & Overlap Viewer + Retrieval Similarity Chart."""
    if not docs:
        st.info("Upload and index at least one PDF in the sidebar to inspect chunks and retrieval.")
        return

    st.subheader("1. Chunk & Overlap Viewer")
    doc_names = [d["source"] for d in docs]
    chosen_pdf = st.selectbox("Select indexed PDF to inspect", options=doc_names)
    chunks = engine.get_document_chunks(chosen_pdf)

    if not chunks:
        st.warning("No stored chunks found for this PDF.")
    else:
        avg_len = sum(c["char_length"] for c in chunks) / len(chunks)
        m1, m2, m3 = st.columns(3)
        m1.metric("Stored Chunks", len(chunks))
        m2.metric("Avg Chunk Length", f"{avg_len:.0f} chars")
        m3.metric("Configured Overlap", f"{chunk_overlap} chars")

        with st.expander("📋 View All Stored Chunks Table", expanded=False):
            table_rows = [
                {
                    "Order": idx,
                    "Chunk ID": c["chunk_id"],
                    "Page": c["page"],
                    "Chars": c["char_length"],
                    "Preview": c["text"][:110].replace("\n", " ") + ("..." if len(c["text"]) > 110 else ""),
                }
                for idx, c in enumerate(chunks)
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

        if len(chunks) == 1:
            c0 = chunks[0]
            st.markdown(
                f"**Chunk 0** · ID `{c0['chunk_id']}` · Page `{c0['page']}` · `{c0['char_length']}` chars"
            )
            st.markdown(_highlight_chunk_html(c0["text"], "", "end"), unsafe_allow_html=True)
        else:
            max_idx = len(chunks) - 2
            pair_idx = st.slider(
                "Compare consecutive chunks (N and N+1)",
                min_value=0,
                max_value=max_idx,
                value=0,
                step=1,
            )
            chunk_n = chunks[pair_idx]
            chunk_next = chunks[pair_idx + 1]
            overlap_text = find_chunk_overlap(
                chunk_n["text"],
                chunk_next["text"],
                max_overlap=max(chunk_overlap * 2, 400),
            )

            if overlap_text:
                st.success(
                    f"Detected **{len(overlap_text)} chars** of overlapping context between "
                    f"Chunk {pair_idx} and Chunk {pair_idx + 1} (highlighted in yellow)."
                )
            else:
                st.info(
                    f"No direct boundary overlap between Chunk {pair_idx} (Page {chunk_n['page']}) "
                    f"and Chunk {pair_idx + 1} (Page {chunk_next['page']}) — typically occurs across page breaks."
                )

            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown(
                    f"**Chunk {pair_idx}** · `{chunk_n['chunk_id']}` · "
                    f"Page `{chunk_n['page']}` · `{chunk_n['char_length']}` chars"
                )
                st.markdown(
                    _highlight_chunk_html(chunk_n["text"], overlap_text, "end"),
                    unsafe_allow_html=True,
                )
            with col_right:
                st.markdown(
                    f"**Chunk {pair_idx + 1}** · `{chunk_next['chunk_id']}` · "
                    f"Page `{chunk_next['page']}` · `{chunk_next['char_length']}` chars"
                )
                st.markdown(
                    _highlight_chunk_html(chunk_next["text"], overlap_text, "start"),
                    unsafe_allow_html=True,
                )

    st.divider()
    st.subheader("2. Retrieval Similarity & Abstention Threshold Chart")
    col_q, col_btn = st.columns([4, 1])
    with col_q:
        test_query = st.text_input(
            "Test retrieval query (try both an in-syllabus and an out-of-scope question)",
            placeholder="e.g., Explain deadlock prevention OR What is the capital of France?",
        )
    with col_btn:
        st.write("")
        st.write("")
        run_test = st.button("Run Search", type="primary", use_container_width=True)

    if run_test and test_query.strip():
        t0 = time.perf_counter()
        results = engine.retrieve(
            query=test_query.strip(),
            top_k=top_k,
            selected_sources=selected_sources,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st.session_state.inspector_query_results = {
            "query": test_query.strip(),
            "results": results,
            "elapsed_ms": elapsed_ms,
        }

    saved = st.session_state.inspector_query_results
    if saved:
        results: list[RetrievedChunk] = saved["results"]
        if not results:
            st.warning("No matching chunks returned for this query.")
            return

        top_sim = max(r.similarity for r in results)
        abstained = should_abstain(results, threshold=abstention_threshold)

        c1, c2, c3 = st.columns(3)
        c1.metric("Top Combined Similarity", f"{top_sim:.3f}")
        c2.metric("Abstention Threshold", f"{abstention_threshold:.3f}")
        c3.metric("Retrieval Latency", f"{saved['elapsed_ms']:.0f} ms")

        if abstained:
            st.error(
                f"🛑 **Out-of-Scope Rejected (Abstained):** Top similarity `{top_sim:.3f}` "
                f"is below threshold `{abstention_threshold:.3f}`."
            )
        else:
            st.success(
                f"✅ **Passed Guardrail:** Top similarity `{top_sim:.3f}` "
                f">= threshold `{abstention_threshold:.3f}`."
            )

        chart_df = pd.DataFrame(
            [
                {
                    "Chunk": f"#{idx} (p.{r.page})",
                    "vector_score": r.vector_score,
                    "bm25_score": r.bm25_score,
                    "similarity": r.similarity,
                    "abstention_threshold": abstention_threshold,
                }
                for idx, r in enumerate(results, start=1)
            ]
        ).set_index("Chunk")

        st.bar_chart(chart_df)

        st.dataframe(
            [
                {
                    "Rank": idx,
                    "Source": r.source,
                    "Page": r.page,
                    "Vector": r.vector_score,
                    "BM25": r.bm25_score,
                    "Similarity": r.similarity,
                    "Snippet": r.text[:140].replace("\n", " ") + "...",
                }
                for idx, r in enumerate(results, start=1)
            ],
            use_container_width=True,
            hide_index=True,
        )


def _flashcards_to_csv(cards: list[dict[str, str]]) -> str:
    """Serialize generated Front/Back flashcards into an Anki-compatible CSV string."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Front", "Back"])
    for card in cards:
        writer.writerow([card["Front"], card["Back"]])
    return buffer.getvalue()


def _render_study_pack_tab(engine: StudyRAGEngine, docs: list[dict]) -> None:
    """Tab 3: Mock Exam Paper & Anki-Ready Flashcard Generator."""
    if not docs:
        st.info("Upload and index study PDFs in the sidebar to generate mock papers and flashcards.")
        return

    doc_names = [d["source"] for d in docs]
    scope_options = ["All Indexed PDFs"] + doc_names

    col_paper, col_cards = st.columns(2)

    with col_paper:
        st.subheader("📝 Mock Exam Paper Generator")
        paper_scope = st.selectbox(
            "Select source PDF for mock paper",
            options=scope_options,
            key="paper_scope",
        )
        target_sources = None if paper_scope == "All Indexed PDFs" else [paper_scope]

        if st.button("Generate Mock Question Paper", type="primary", use_container_width=True):
            with st.spinner("Generating university-style 2M / 5M / 10M mock paper..."):
                try:
                    st.session_state.mock_paper_md = engine.generate_mock_exam_paper(
                        selected_sources=target_sources
                    )
                except Exception as exc:
                    st.error(f"Could not generate mock paper: {exc}")

    with col_cards:
        st.subheader("🃏 Flashcard Generator (Anki CSV)")
        card_scope = st.selectbox(
            "Select source PDF for flashcards",
            options=scope_options,
            key="card_scope",
        )
        num_cards = st.slider("Number of flashcards", min_value=5, max_value=15, value=10)
        card_sources = None if card_scope == "All Indexed PDFs" else [card_scope]

        if st.button("Generate Flashcards", type="primary", use_container_width=True):
            with st.spinner(f"Generating {num_cards} exam flashcards..."):
                try:
                    st.session_state.flashcards = engine.generate_flashcards(
                        num_cards=num_cards,
                        selected_sources=card_sources,
                    )
                except Exception as exc:
                    st.error(f"Could not generate flashcards: {exc}")

    if st.session_state.mock_paper_md:
        st.divider()
        h_col, dl_col = st.columns([3, 1])
        with h_col:
            st.markdown("### Generated Mock Question Paper")
        with dl_col:
            st.download_button(
                "⬇️ Download Paper (.md)",
                data=st.session_state.mock_paper_md,
                file_name="mock_exam_paper.md",
                mime="text/markdown",
                use_container_width=True,
            )
        st.markdown(st.session_state.mock_paper_md)

    if st.session_state.flashcards:
        st.divider()
        fh_col, fdl_col = st.columns([3, 1])
        with fh_col:
            st.markdown(f"### Generated Flashcards ({len(st.session_state.flashcards)})")
        with fdl_col:
            st.download_button(
                "⬇️ Download Anki CSV",
                data=_flashcards_to_csv(st.session_state.flashcards),
                file_name="exam_flashcards.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.dataframe(st.session_state.flashcards, use_container_width=True, hide_index=True)


def _format_solved_pyq_markdown(results: list[dict]) -> str:
    """Format solved PYQ questions, answers, and source citations as Markdown."""
    lines = ["# Solved Previous-Year Question Paper\n"]
    for idx, item in enumerate(results, start=1):
        lines.append(f"## Q{idx}. {item['question']}\n")
        lines.append(f"**Status:** {item['status']} (Top Similarity: {item['top_sim']:.2f})\n")
        lines.append(f"{item['answer']}\n")
        if item["sources"]:
            refs = ", ".join(
                f"{s['source']} (Page {s['page']})" for s in item["sources"]
            )
            lines.append(f"*Sources: {refs}*\n")
        lines.append("---\n")
    return "\n".join(lines)


def _render_pyq_tab(
    engine: StudyRAGEngine,
    docs: list[dict],
    study_mode: str,
    top_k: int,
    abstention_threshold: float,
    selected_sources: list[str] | None,
) -> None:
    """Tab 4: Previous-Year Question (PYQ) Paper Solver."""
    st.subheader("📄 Previous-Year Question (PYQ) Solver")
    if not docs:
        st.info("Upload and index your study notes PDFs in the sidebar first so the PYQ solver can answer from them.")

    pyq_pdf = st.file_uploader(
        "Upload a PYQ PDF (optional — or paste questions directly below)",
        type=["pdf"],
        key="pyq_pdf_uploader",
    )

    if pyq_pdf is not None:
        upload_sig = f"{pyq_pdf.name}:{pyq_pdf.size}"
        if st.session_state.pyq_last_upload != upload_sig:
            with st.spinner(f"Extracting questions from {pyq_pdf.name}..."):
                try:
                    pages = parse_pdf(pyq_pdf.getvalue(), pyq_pdf.name)
                    full_text = "\n".join(p.text for p in pages)
                    extracted = extract_questions_from_text(full_text)
                    st.session_state.pyq_text_input = "\n".join(extracted)
                    st.session_state.pyq_last_upload = upload_sig
                    st.success(f"Extracted {len(extracted)} questions from {pyq_pdf.name}.")
                except Exception as exc:
                    st.error(f"Could not parse PYQ PDF: {exc}")

    questions_raw = st.text_area(
        "Questions to solve (one question per line — feel free to edit before solving)",
        value=st.session_state.pyq_text_input,
        height=180,
        placeholder="1. Explain the four Coffman conditions for deadlock.\n2. Compare paging and segmentation.",
    )
    st.session_state.pyq_text_input = questions_raw

    parsed_questions = [
        line.strip() for line in questions_raw.splitlines() if line.strip()
    ]

    if st.button(
        f"Solve All Questions from Notes ({len(parsed_questions)})",
        type="primary",
        disabled=(not docs or not parsed_questions),
    ):
        if not get_groq_api_key():
            st.error("Please set `GROQ_API_KEY` in `.env` or enter it in the sidebar.")
        else:
            solved_list: list[dict] = []
            progress = st.progress(0, text="Solving PYQ questions...")

            for idx, q in enumerate(parsed_questions, start=1):
                progress.progress(
                    (idx - 1) / len(parsed_questions),
                    text=f"Solving Q{idx}/{len(parsed_questions)}: {q[:60]}...",
                )
                t0 = time.perf_counter()
                chunks = engine.retrieve(
                    query=q,
                    top_k=top_k,
                    selected_sources=selected_sources,
                )
                best_sim = max((c.similarity for c in chunks), default=0.0)

                if should_abstain(chunks, threshold=abstention_threshold):
                    answer = ABSTENTION_MESSAGE
                    status = "Abstained (Out of Notes)"
                else:
                    try:
                        answer = engine.generate_answer(
                            question=q,
                            chunks=chunks,
                            study_mode=study_mode,
                        )
                        status = "Solved"
                    except Exception as exc:
                        answer = f"Error calling Groq API: {exc}"
                        status = "Error"

                elapsed_s = time.perf_counter() - t0
                solved_list.append(
                    {
                        "question": q,
                        "answer": answer,
                        "status": status,
                        "top_sim": best_sim,
                        "elapsed_s": elapsed_s,
                        "sources": _serialize_chunks(chunks),
                    }
                )

            progress.progress(1.0, text="Completed solving all questions!")
            st.session_state.pyq_results = solved_list

    if st.session_state.pyq_results:
        results = st.session_state.pyq_results
        st.divider()
        top_c1, top_c2 = st.columns([3, 1])
        with top_c1:
            st.markdown(f"### Solved Questions ({len(results)})")
        with top_c2:
            st.download_button(
                "⬇️ Download Solved PYQ (.md)",
                data=_format_solved_pyq_markdown(results),
                file_name="solved_pyq.md",
                mime="text/markdown",
                use_container_width=True,
            )

        for idx, item in enumerate(results, start=1):
            st.markdown(f"#### Q{idx}. {item['question']}")
            if item["status"] == "Solved":
                st.markdown(item["answer"])
            elif item["status"].startswith("Abstained"):
                st.warning(item["answer"])
            else:
                st.error(item["answer"])

            st.caption(
                f"Status: `{item['status']}` · Top Similarity: `{item['top_sim']:.2f}` · "
                f"Time: `{item['elapsed_s']:.2f} s`"
            )
            _render_sources(item["sources"])
            st.divider()


def main() -> None:
    _init_session_state()
    engine = get_engine()
    (
        study_mode,
        top_k,
        abstention_threshold,
        _chunk_size,
        chunk_overlap,
        selected_sources,
    ) = _render_sidebar(engine)

    st.markdown("## 📚 Exam-Oriented RAG Study Assistant")
    st.caption(
        f"Active Mode: **{study_mode}** · Embeddings: `all-MiniLM-L6-v2` · "
        f"Vector DB: `ChromaDB (cosine)` · LLM: `{get_groq_model()}`"
    )

    docs = engine.list_documents()

    tab_chat, tab_inspector, tab_pack, tab_pyq = st.tabs(
        [
            "💬 Study Chat",
            "🔍 Knowledge Base Inspector",
            "📝 Study Pack Generator",
            "📄 PYQ Solver",
        ]
    )

    with tab_chat:
        _render_study_chat_tab(
            engine=engine,
            docs=docs,
            study_mode=study_mode,
            top_k=top_k,
            abstention_threshold=abstention_threshold,
            selected_sources=selected_sources,
        )

    with tab_inspector:
        _render_inspector_tab(
            engine=engine,
            docs=docs,
            top_k=top_k,
            abstention_threshold=abstention_threshold,
            chunk_overlap=chunk_overlap,
            selected_sources=selected_sources,
        )

    with tab_pack:
        _render_study_pack_tab(engine=engine, docs=docs)

    with tab_pyq:
        _render_pyq_tab(
            engine=engine,
            docs=docs,
            study_mode=study_mode,
            top_k=top_k,
            abstention_threshold=abstention_threshold,
            selected_sources=selected_sources,
        )


if __name__ == "__main__":
    main()
