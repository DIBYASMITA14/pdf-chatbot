"""Modular RAG Engine for the Exam-Oriented BTech Study Assistant.

Pipeline:
    PDF (PyMuPDF + pypdf fallback) -> Page-aware Chunking ->
    Local Embeddings (all-MiniLM-L6-v2) -> Persistent ChromaDB (cosine) ->
    Hybrid Retrieval (Vector + BM25 via RRF) -> Groq LLM (openai/gpt-oss-120b)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Generator, Iterable

import chromadb
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

try:
    import pymupdf as fitz  # PyMuPDF (modern import avoids deprecation warning)
except ImportError:  # pragma: no cover - fallback for older PyMuPDF or pypdf
    try:
        import fitz  # type: ignore[no-redef]
    except ImportError:
        fitz = None


# Load environment variables without overriding already-set process variables.
load_dotenv(override=False)

DEFAULT_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "exam_study_docs"
DEFAULT_ABSTENTION_THRESHOLD = 0.25
ABSTENTION_MESSAGE = (
    "I could not find enough information about this in your uploaded study notes."
)

STUDY_MODES: dict[str, str] = {
    "2-Mark Short Answer": (
        "Format the response for a 2-mark university exam question: "
        "give a crisp 1-2 sentence definition followed by 2-3 high-yield bullet points. "
        "Keep it concise and directly scorable."
    ),
    "5-Mark Structured Answer": (
        "Format the response for a 5-mark university exam question: "
        "include a clear Definition/Overview, structured key points or numbered steps, "
        "any relevant formulas/examples present in the notes, and a brief takeaway."
    ),
    "10-Mark Long Answer": (
        "Format the response for a 10-mark university exam question: "
        "organize with clear headings (Introduction/Definition, Detailed Explanation/Working, "
        "Key Components or Steps, Advantages/Limitations or Comparison if applicable, and Summary)."
    ),
    "Practice Questions & MCQs": (
        "Generate exam practice material strictly from the retrieved context: "
        "include 3 Multiple-Choice Questions (with options A-D, correct answer, and 1-line explanation), "
        "2 likely 2-mark questions, and 1 likely 5/10-mark question with key answer hints."
    ),
    "Quick Revision Notes": (
        "Produce high-yield revision notes from the retrieved context: "
        "bulleted key concepts, important definitions, formulas/syntax, and exam-watch points."
    ),
}


@dataclass(frozen=True)
class PageText:
    """Extracted text for a single PDF page."""

    source: str
    page: int
    text: str
    parser: str


@dataclass(frozen=True)
class TextChunk:
    """A chunk of text ready for embedding and storage."""

    chunk_id: str
    source: str
    page: int
    chunk_index: int
    file_hash: str
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by hybrid retrieval with relevance scores."""

    chunk_id: str
    source: str
    page: int
    chunk_index: int
    text: str
    vector_score: float
    bm25_score: float
    similarity: float
    hybrid_score: float


def get_groq_model() -> str:
    """Return configured Groq model name, defaulting to openai/gpt-oss-120b."""
    model = os.getenv("GROQ_MODEL", "").strip()
    return model or DEFAULT_MODEL


def get_groq_api_key() -> str:
    """Return the configured Groq API key from the environment."""
    return os.getenv("GROQ_API_KEY", "").strip()


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the local sentence-transformers embedding model."""
    return SentenceTransformer(model_name)


def _clean_text(text: str) -> str:
    """Normalize PDF whitespace while preserving paragraph and line breaks."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_tables_markdown(page: Any) -> list[str]:
    """Extract tables from a PyMuPDF page as Markdown blocks when supported."""
    if not hasattr(page, "find_tables"):
        return []

    markdown_tables: list[str] = []
    try:
        table_finder = page.find_tables()
        for table in getattr(table_finder, "tables", []):
            rows = table.extract()
            if not rows:
                continue
            cleaned_rows = [
                [re.sub(r"\s+", " ", (cell or "").strip()) for cell in row]
                for row in rows
            ]
            if not any(any(cell for cell in row) for row in cleaned_rows):
                continue
            header = cleaned_rows[0]
            lines = [
                "| " + " | ".join(header) + " |",
                "| " + " | ".join(["---"] * len(header)) + " |",
            ]
            for row in cleaned_rows[1:]:
                padded = row + [""] * (len(header) - len(row))
                lines.append("| " + " | ".join(padded[: len(header)]) + " |")
            markdown_tables.append("\n".join(lines))
    except Exception:
        # Table detection can fail on malformed PDFs; regular text still succeeds.
        return []

    return markdown_tables


def parse_pdf(pdf_bytes: bytes, filename: str) -> list[PageText]:
    """Parse PDF bytes into per-page text using PyMuPDF with pypdf fallback."""
    pages: list[PageText] = []

    if fitz is not None:
        try:
            with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
                for idx, page in enumerate(doc, start=1):
                    raw_text = page.get_text("text", sort=True) or ""
                    tables = _extract_tables_markdown(page)
                    combined = raw_text.strip()
                    if tables:
                        combined = f"{combined}\n\n" + "\n\n".join(tables) if combined else "\n\n".join(tables)
                    cleaned = _clean_text(combined)
                    if cleaned:
                        pages.append(
                            PageText(
                                source=filename,
                                page=idx,
                                text=cleaned,
                                parser="pymupdf",
                            )
                        )
        except Exception:
            pages = []

    if pages:
        return pages

    # Fallback to pypdf when PyMuPDF is unavailable or extracts no text.
    from io import BytesIO

    reader = PdfReader(BytesIO(pdf_bytes))
    for idx, page in enumerate(reader.pages, start=1):
        cleaned = _clean_text(page.extract_text() or "")
        if cleaned:
            pages.append(
                PageText(
                    source=filename,
                    page=idx,
                    text=cleaned,
                    parser="pypdf",
                )
            )

    return pages


def _split_text_recursive(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text along natural boundaries (paragraphs, lines, sentences, words)."""
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", "; ", " ", ""]
    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            split_pos = -1
            min_accept = start + max(chunk_size // 2, 1)
            for sep in separators:
                if sep == "":
                    split_pos = end
                    break
                candidate = text.rfind(sep, min_accept, end)
                if candidate != -1:
                    split_pos = candidate + len(sep)
                    break
            if split_pos == -1 or split_pos <= start:
                split_pos = end
        else:
            split_pos = text_len

        piece = text[start:split_pos].strip()
        if piece:
            chunks.append(piece)

        if split_pos >= text_len:
            break

        next_start = max(split_pos - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_pages(
    pages: Iterable[PageText],
    file_hash: str,
    chunk_size: int = 850,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk extracted PDF pages while preserving page numbers and source metadata."""
    chunks: list[TextChunk] = []
    global_idx = 0

    for page_obj in pages:
        page_pieces = _split_text_recursive(
            page_obj.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for piece in page_pieces:
            chunk_id = f"{file_hash[:12]}-p{page_obj.page}-c{global_idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    source=page_obj.source,
                    page=page_obj.page,
                    chunk_index=global_idx,
                    file_hash=file_hash,
                    text=piece,
                )
            )
            global_idx += 1

    return chunks


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for BM25 keyword scoring."""
    return re.findall(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*", text.lower())


def _compute_bm25_scores(
    query: str, documents: list[str], k1: float = 1.5, b: float = 0.75
) -> list[float]:
    """Compute BM25 scores for a query across a list of candidate documents."""
    if not documents:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return [0.0] * len(documents)

    tokenized_docs = [_tokenize(doc) for doc in documents]
    doc_count = len(tokenized_docs)
    avg_dl = sum(len(doc) for doc in tokenized_docs) / max(doc_count, 1)
    if avg_dl == 0:
        return [0.0] * len(documents)

    doc_freqs: Counter[str] = Counter()
    for doc_tokens in tokenized_docs:
        doc_freqs.update(set(doc_tokens))

    scores: list[float] = []
    for doc_tokens in tokenized_docs:
        doc_len = len(doc_tokens)
        term_freqs = Counter(doc_tokens)
        score = 0.0
        for token in query_tokens:
            df = doc_freqs.get(token, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))
            tf = term_freqs.get(token, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (doc_len / avg_dl))
            score += idf * (tf * (k1 + 1.0) / denom)
        scores.append(score)

    return scores


def find_chunk_overlap(text_a: str, text_b: str, min_overlap: int = 12, max_overlap: int = 600) -> str:
    """Find the longest overlapping boundary substring between chunk N and chunk N+1."""
    if not text_a or not text_b:
        return ""

    limit = min(len(text_a), len(text_b), max_overlap)
    for length in range(limit, min_overlap - 1, -1):
        suffix = text_a[-length:]
        if text_b.startswith(suffix):
            return suffix

    # Fallback: match on normalized whitespace at word boundaries when chunk stripping shifts spaces.
    words_a = text_a[-max_overlap:].split()
    words_b = text_b[:max_overlap].split()
    max_words = min(len(words_a), len(words_b))
    for k in range(max_words, 2, -1):
        if words_a[-k:] == words_b[:k]:
            candidate = " ".join(words_b[:k])
            if len(candidate) >= min_overlap:
                return candidate

    return ""


def extract_questions_from_text(raw_text: str) -> list[str]:
    """Extract numbered or bulleted exam questions from raw PYQ text."""
    if not raw_text or not raw_text.strip():
        return []

    question_start_re = re.compile(
        r"^(?:Q(?:uestion)?\s*\.?\s*\d+[a-zA-Z]?\s*[\.\):\-]\s*|"
        r"(?:\(\d{1,2}\)|\d{1,2}[\.\)])\s+|"
        r"(?:\([a-hA-H]\)|[a-hA-H][\.\)])\s+)"
    )
    skip_header_re = re.compile(
        r"^(?:time\s*:|max\.?\s*marks|maximum\s*marks|note\s*:|section\s*[-–:]?\s*[a-c]|"
        r"attempt\s+any|university|b\.?\s*tech|semester|roll\s*no|page\s+\d+)",
        re.IGNORECASE,
    )

    questions: list[str] = []
    current_lines: list[str] = []

    for raw_line in raw_text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue

        if question_start_re.match(line):
            if current_lines:
                questions.append(" ".join(current_lines).strip())
            cleaned = question_start_re.sub("", line, count=1).strip()
            current_lines = [cleaned] if cleaned else []
        elif current_lines:
            if not skip_header_re.match(line):
                current_lines.append(line)
        else:
            if not skip_header_re.match(line) and len(line) > 12:
                current_lines.append(line)

    if current_lines:
        questions.append(" ".join(current_lines).strip())

    return [q for q in questions if len(q) >= 6]


def should_abstain(
    chunks: list[RetrievedChunk],
    threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
) -> bool:
    """Return True when top hybrid similarity falls below the abstention threshold."""
    if not chunks:
        return True
    return max(chunk.similarity for chunk in chunks) < threshold


class StudyRAGEngine:
    """End-to-end modular RAG engine backed by ChromaDB and Groq."""

    def __init__(
        self,
        persist_dir: str = DEFAULT_CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.persist_dir = str(Path(persist_dir))
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest_pdf(
        self,
        pdf_bytes: bytes,
        filename: str,
        chunk_size: int = 850,
        chunk_overlap: int = 150,
        replace_existing: bool = True,
    ) -> dict[str, Any]:
        """Parse, chunk, embed, and store a PDF in persistent ChromaDB."""
        file_hash = hashlib.sha256(pdf_bytes).hexdigest()
        pages = parse_pdf(pdf_bytes, filename=filename)
        if not pages:
            raise ValueError(
                f"Could not extract readable text from '{filename}'. "
                "If it is a scanned image PDF, OCR is required first."
            )

        if replace_existing:
            self.delete_document(filename)

        chunks = chunk_pages(
            pages,
            file_hash=file_hash,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"No text chunks generated from '{filename}'.")

        embedder = get_embedding_model()
        texts = [c.text for c in chunks]
        embeddings = embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page,
                "chunk_index": c.chunk_index,
                "file_hash": c.file_hash,
            }
            for c in chunks
        ]

        # Upsert in batches to stay well within Chroma SQLite variable limits.
        batch_size = 100
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
            )

        return {
            "source": filename,
            "pages_parsed": len(pages),
            "chunk_count": len(chunks),
            "parser": pages[0].parser,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """List all indexed PDFs with their chunk counts and page coverage."""
        records = self.collection.get(include=["metadatas"])
        metadatas = records.get("metadatas") or []
        summary: dict[str, dict[str, Any]] = {}

        for meta in metadatas:
            if not meta:
                continue
            source = str(meta.get("source", "Unknown"))
            page = int(meta.get("page", 1))
            entry = summary.setdefault(
                source,
                {"source": source, "chunks": 0, "pages": set()},
            )
            entry["chunks"] += 1
            entry["pages"].add(page)

        return sorted(
            [
                {
                    "source": item["source"],
                    "chunks": item["chunks"],
                    "pages": len(item["pages"]),
                }
                for item in summary.values()
            ],
            key=lambda x: x["source"].lower(),
        )

    def delete_document(self, source: str) -> int:
        """Delete all chunks belonging to a specific PDF source."""
        existing = self.collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def clear_database(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def get_document_chunks(self, source: str) -> list[dict[str, Any]]:
        """Return all stored chunks for a given PDF ordered by chunk_index."""
        records = self.collection.get(
            where={"source": source},
            include=["documents", "metadatas"],
        )
        ids = records.get("ids") or []
        docs = records.get("documents") or []
        metas = records.get("metadatas") or []

        items: list[dict[str, Any]] = []
        for cid, text, meta in zip(ids, docs, metas):
            meta_dict = meta or {}
            items.append(
                {
                    "chunk_id": cid,
                    "source": str(meta_dict.get("source", source)),
                    "page": int(meta_dict.get("page", 1)),
                    "chunk_index": int(meta_dict.get("chunk_index", 0)),
                    "char_length": len(text or ""),
                    "text": text or "",
                }
            )

        items.sort(key=lambda item: (item["chunk_index"], item["page"]))
        return items

    def sample_context_chunks(
        self,
        selected_sources: list[str] | None = None,
        max_chunks: int = 18,
    ) -> list[RetrievedChunk]:
        """Evenly sample stored chunks across selected PDFs for exam/flashcard generation."""
        if selected_sources is not None and len(selected_sources) == 0:
            return []

        where_filter: dict[str, Any] | None = None
        if selected_sources:
            if len(selected_sources) == 1:
                where_filter = {"source": selected_sources[0]}
            else:
                where_filter = {"source": {"$in": selected_sources}}

        records = self.collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )
        ids = records.get("ids") or []
        docs = records.get("documents") or []
        metas = records.get("metadatas") or []

        ordered = []
        for cid, text, meta in zip(ids, docs, metas):
            meta_dict = meta or {}
            ordered.append(
                RetrievedChunk(
                    chunk_id=cid,
                    source=str(meta_dict.get("source", "Unknown")),
                    page=int(meta_dict.get("page", 1)),
                    chunk_index=int(meta_dict.get("chunk_index", 0)),
                    text=text or "",
                    vector_score=1.0,
                    bm25_score=0.0,
                    similarity=1.0,
                    hybrid_score=1.0,
                )
            )

        ordered.sort(key=lambda c: (c.source.lower(), c.chunk_index))
        if len(ordered) <= max_chunks:
            return ordered

        step = len(ordered) / max_chunks
        return [ordered[int(i * step)] for i in range(max_chunks)]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        selected_sources: list[str] | None = None,
        vector_weight: float = 0.65,
        bm25_weight: float = 0.35,
    ) -> list[RetrievedChunk]:
        """Hybrid retrieval combining Chroma cosine similarity and BM25 via RRF."""
        if selected_sources is not None and len(selected_sources) == 0:
            return []

        where_filter: dict[str, Any] | None = None
        if selected_sources:
            if len(selected_sources) == 1:
                where_filter = {"source": selected_sources[0]}
            else:
                where_filter = {"source": {"$in": selected_sources}}

        records = self.collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )
        all_ids: list[str] = records.get("ids") or []
        all_docs: list[str] = records.get("documents") or []
        all_metas: list[dict[str, Any]] = records.get("metadatas") or []

        if not all_ids:
            return []

        # 1. Semantic vector search via ChromaDB (cosine distance -> similarity).
        embedder = get_embedding_model()
        query_embedding = embedder.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        n_results = min(max(top_k * 4, 200), len(all_ids))
        vec_res = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            where=where_filter,
            include=["distances"],
        )
        vec_ids = (vec_res.get("ids") or [[]])[0]
        vec_distances = (vec_res.get("distances") or [[]])[0]

        vector_scores: dict[str, float] = {}
        vector_ranks: dict[str, int] = {}
        for rank, (cid, dist) in enumerate(zip(vec_ids, vec_distances), start=1):
            vector_ranks[cid] = rank
            vector_scores[cid] = max(0.0, 1.0 - float(dist))

        # 2. Lexical BM25 search across the filtered chunks (normalized to [0, 1)).
        bm25_raw = _compute_bm25_scores(query, all_docs)
        bm25_by_id = {
            cid: (raw / (raw + 2.0)) if raw > 0 else 0.0
            for cid, raw in zip(all_ids, bm25_raw)
        }
        bm25_sorted = sorted(
            bm25_by_id.items(), key=lambda item: item[1], reverse=True
        )
        bm25_ranks: dict[str, int] = {
            cid: rank
            for rank, (cid, score) in enumerate(bm25_sorted, start=1)
            if score > 0
        }

        # 3. Combine normalized similarity (for threshold/charts) & RRF rank fusion.
        rrf_k = 60
        doc_lookup = {
            cid: (doc, meta)
            for cid, doc, meta in zip(all_ids, all_docs, all_metas)
        }

        scored: list[RetrievedChunk] = []
        for cid in all_ids:
            v_rank = vector_ranks.get(cid)
            b_rank = bm25_ranks.get(cid)
            if v_rank is None and b_rank is None:
                continue

            v_score = vector_scores.get(cid, 0.0)
            b_score = bm25_by_id.get(cid, 0.0)
            similarity = vector_weight * v_score + bm25_weight * b_score

            v_rrf = (1.0 / (rrf_k + v_rank)) if v_rank is not None else 0.0
            b_rrf = (1.0 / (rrf_k + b_rank)) if b_rank is not None else 0.0
            hybrid_score = vector_weight * v_rrf + bm25_weight * b_rrf

            doc_text, meta = doc_lookup[cid]
            scored.append(
                RetrievedChunk(
                    chunk_id=cid,
                    source=str(meta.get("source", "Unknown")),
                    page=int(meta.get("page", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=doc_text,
                    vector_score=round(v_score, 4),
                    bm25_score=round(b_score, 4),
                    similarity=round(similarity, 4),
                    hybrid_score=round(hybrid_score, 6),
                )
            )

        scored.sort(key=lambda item: (item.hybrid_score, item.similarity), reverse=True)
        return scored[:top_k]

    @staticmethod
    def build_context(chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks with explicit source and page citations."""
        blocks = []
        for idx, chunk in enumerate(chunks, start=1):
            blocks.append(
                f"[{idx}] Source: {chunk.source} | Page {chunk.page}\n{chunk.text}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def build_messages(
        question: str,
        chunks: list[RetrievedChunk],
        study_mode: str = "5-Mark Structured Answer",
        chat_history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """Construct grounded system + conversation messages for Groq."""
        mode_instruction = STUDY_MODES.get(
            study_mode, STUDY_MODES["5-Mark Structured Answer"]
        )
        context = StudyRAGEngine.build_context(chunks)

        system_prompt = (
            "You are an Exam-Oriented Study Assistant for a 4th-year BTech student.\n"
            "Answer ONLY using the provided study material context below.\n"
            "Rules:\n"
            "1. Cite sources inline as [Filename, Page X] whenever making a factual claim.\n"
            "2. If the context does not contain enough information to answer, clearly say: "
            "'I could not find enough information about this in your uploaded study notes.' "
            "and mention what related topics (if any) were found.\n"
            "3. Never fabricate formulas, definitions, or page numbers.\n"
            f"4. Study Mode Instructions ({study_mode}): {mode_instruction}\n\n"
            f"Retrieved Context:\n{context}"
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

        # Include last few turns for natural follow-up questions without blowing context.
        if chat_history:
            for turn in chat_history[-4:]:
                role = turn.get("role")
                content = turn.get("content")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": question})
        return messages

    def stream_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        study_mode: str = "5-Mark Structured Answer",
        chat_history: list[dict[str, str]] | None = None,
        temperature: float = 0.2,
    ) -> Generator[str, None, None]:
        """Stream an exam-oriented answer from Groq API."""
        api_key = get_groq_api_key()
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Set it in your .env file or enter it in the sidebar."
            )

        client = Groq(api_key=api_key)
        model = get_groq_model()
        messages = self.build_messages(
            question=question,
            chunks=chunks,
            study_mode=study_mode,
            chat_history=chat_history,
        )

        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=2048,
            stream=True,
        )

        for event in stream:
            delta = event.choices[0].delta.content if event.choices else None
            if delta:
                yield delta

    def generate_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        study_mode: str = "5-Mark Structured Answer",
        chat_history: list[dict[str, str]] | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Non-streaming convenience wrapper returning the complete answer."""
        return "".join(
            self.stream_answer(
                question=question,
                chunks=chunks,
                study_mode=study_mode,
                chat_history=chat_history,
                temperature=temperature,
            )
        )

    def _call_groq_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 2500,
    ) -> str:
        """Execute a non-streaming Groq chat completion call."""
        api_key = get_groq_api_key()
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Set it in your .env file or enter it in the sidebar."
            )

        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=get_groq_model(),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_completion_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    def generate_mock_exam_paper(
        self,
        selected_sources: list[str] | None = None,
        max_chunks: int = 18,
    ) -> str:
        """Generate a structured 2M/5M/10M university mock question paper from indexed notes."""
        chunks = self.sample_context_chunks(
            selected_sources=selected_sources, max_chunks=max_chunks
        )
        if not chunks:
            raise ValueError("No indexed study material found to generate a mock paper.")

        context = self.build_context(chunks)
        scope_label = ", ".join(selected_sources) if selected_sources else "All Indexed Notes"
        system_prompt = (
            "You are a 4th-year BTech University Exam Paper Setter.\n"
            "Using ONLY the study material context below, create a realistic, well-balanced "
            "mock exam question paper in clean Markdown.\n"
            "Strict Format Requirements:\n"
            "- Title & Header (Subject/Scope, Time: 2 Hours, Max Marks: 35)\n"
            "- **Section A — Short Answer Questions (5 × 2 = 10 Marks)**: Exactly 5 concise 2-mark questions.\n"
            "- **Section B — Medium Answer Questions (3 × 5 = 15 Marks)**: Exactly 3 analytical/descriptive 5-mark questions.\n"
            "- **Section C — Long Answer Question (1 × 10 = 10 Marks)**: Exactly 1 comprehensive 10-mark question.\n"
            "- After each question, include a subtle reference hint like `*(Ref: Filename, Page X)*`.\n"
            "- Also add a brief **Marking & Answer Key Hints** section at the bottom.\n"
            "Do NOT include topics absent from the provided context."
        )
        user_prompt = (
            f"Create the mock question paper for scope: {scope_label}\n\n"
            f"Study Context:\n{context}"
        )
        return self._call_groq_text(system_prompt, user_prompt, temperature=0.35, max_tokens=2600)

    def generate_flashcards(
        self,
        num_cards: int = 10,
        selected_sources: list[str] | None = None,
        max_chunks: int = 18,
    ) -> list[dict[str, str]]:
        """Generate Anki-ready Front/Back flashcards grounded in indexed study notes."""
        chunks = self.sample_context_chunks(
            selected_sources=selected_sources, max_chunks=max_chunks
        )
        if not chunks:
            raise ValueError("No indexed study material found to generate flashcards.")

        context = self.build_context(chunks)
        system_prompt = (
            "You are a BTech Exam Study Coach creating high-yield Anki flashcards.\n"
            "Return ONLY a valid JSON array of objects, with no markdown code fences or extra prose.\n"
            'Each object MUST have exact keys: "Front" and "Back".\n'
            "- Front: a crisp exam concept, term, or direct question.\n"
            "- Back: a concise, exam-ready answer (1-3 sentences) ending with a `(Page X)` citation.\n"
            "Use ONLY facts from the provided context."
        )
        user_prompt = (
            f"Generate exactly {num_cards} unique flashcards from this study material:\n\n"
            f"{context}"
        )
        raw = self._call_groq_text(system_prompt, user_prompt, temperature=0.25, max_tokens=2400)

        # Strip optional markdown fences if the model included them.
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if match:
            cleaned = match.group(0)

        cards: list[dict[str, str]] = []
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and item.get("Front") and item.get("Back"):
                        cards.append(
                            {
                                "Front": str(item["Front"]).strip(),
                                "Back": str(item["Back"]).strip(),
                            }
                        )
        except json.JSONDecodeError:
            # Fallback line parser if JSON was slightly malformed.
            pairs = re.findall(
                r'"Front"\s*:\s*"([^"]+)"\s*,\s*"Back"\s*:\s*"([^"]+)"',
                raw,
                flags=re.DOTALL,
            )
            for front, back in pairs:
                cards.append({"Front": front.strip(), "Back": back.strip()})

        if not cards:
            raise ValueError("Model output could not be parsed into flashcards. Please retry.")

        return cards[:num_cards]
