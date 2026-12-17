"""Unit tests for the ExamPrep RAG engine helpers and PDF pipeline."""

from __future__ import annotations

import unittest

import pymupdf

import rag_engine


class TestRAGEngineHelpers(unittest.TestCase):
    """Tests for PDF parsing, chunking, overlap detection, PYQ extraction, and guardrails."""

    def test_parse_pdf_and_chunk_pages(self) -> None:
        doc = pymupdf.open()
        page1 = doc.new_page()
        page1.insert_textbox(
            pymupdf.Rect(50, 50, 550, 750),
            "Unit 1: Operating Systems Deadlock Prevention.\n"
            + ("Coffman conditions include mutual exclusion and hold and wait. " * 15),
        )
        page2 = doc.new_page()
        page2.insert_textbox(
            pymupdf.Rect(50, 50, 550, 750),
            "Unit 2: Virtual Memory and Paging Basics.",
        )
        pdf_bytes = doc.tobytes()

        pages = rag_engine.parse_pdf(pdf_bytes, "os_notes.pdf")
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0].page, 1)
        self.assertEqual(pages[1].page, 2)

        chunks = rag_engine.chunk_pages(pages, file_hash="abcd1234efgh5678", chunk_size=300, chunk_overlap=60)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].source, "os_notes.pdf")
        self.assertEqual(chunks[-1].page, 2)

    def test_find_chunk_overlap(self) -> None:
        text_a = "Deadlock prevention breaks one of the four Coffman conditions safely."
        text_b = "four Coffman conditions safely. Banker's algorithm handles avoidance."
        overlap = rag_engine.find_chunk_overlap(text_a, text_b)
        self.assertEqual(overlap, "four Coffman conditions safely.")

        no_overlap = rag_engine.find_chunk_overlap("Completely unrelated first page", "Second page starts fresh")
        self.assertEqual(no_overlap, "")

    def test_extract_questions_from_text(self) -> None:
        raw = (
            "University BTech Examination\n"
            "Time: 3 Hours\n"
            "Max. Marks: 70\n"
            "1. Explain the four Coffman conditions for deadlock.\n"
            "Q2. Compare paging and segmentation\nwith neat diagrams.\n"
            "a) Define thrashing in virtual memory.\n"
            "(b) Explain Belady's anomaly.\n"
        )
        questions = rag_engine.extract_questions_from_text(raw)
        self.assertEqual(len(questions), 4)
        self.assertTrue(questions[0].startswith("Explain the four Coffman"))
        self.assertIn("with neat diagrams.", questions[1])
        self.assertTrue(questions[2].startswith("Define thrashing"))
        self.assertTrue(questions[3].startswith("Explain Belady's anomaly"))

    def test_bm25_and_abstention_guardrail(self) -> None:
        docs = [
            "TCP provides reliable connection-oriented byte stream delivery.",
            "OSI model has seven layers including physical and network layers.",
        ]
        scores = rag_engine._compute_bm25_scores("reliable TCP delivery", docs)
        self.assertGreater(scores[0], scores[1])

        low_chunk = rag_engine.RetrievedChunk(
            chunk_id="c1",
            source="notes.pdf",
            page=1,
            chunk_index=0,
            text="irrelevant",
            vector_score=0.12,
            bm25_score=0.0,
            similarity=0.08,
            hybrid_score=0.01,
        )
        high_chunk = rag_engine.RetrievedChunk(
            chunk_id="c2",
            source="notes.pdf",
            page=2,
            chunk_index=1,
            text="relevant",
            vector_score=0.78,
            bm25_score=0.45,
            similarity=0.66,
            hybrid_score=0.03,
        )
        self.assertTrue(rag_engine.should_abstain([], threshold=0.25))
        self.assertTrue(rag_engine.should_abstain([low_chunk], threshold=0.25))
        self.assertFalse(rag_engine.should_abstain([low_chunk, high_chunk], threshold=0.25))


if __name__ == "__main__":
    unittest.main()
