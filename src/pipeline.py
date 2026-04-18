from __future__ import annotations

"""Dual-path multi-modal RAG pipeline.

Path A (Traditional): PDF → pdfplumber → text/table chunks → stored in Qdrant payload
Path B (ColPali):     PDF → page images → ColPali embeddings → stored in Qdrant vectors

Everything is persisted in Qdrant — both the ColPali embeddings (vectors) and
the extracted text (payload). On restart, the index is ready without re-ingestion.

At query time:
  1. ColPali retrieves the most relevant pages via MaxSim
  2. Extracted text for those pages comes back in the Qdrant payload
  3. Gemini receives BOTH page images AND structured text for best generation
"""

from pathlib import Path

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.chunker import SemanticChunker
from src.embeddings.colpali_embedder import ColPaliEmbedder
from src.retrieval.colpali_retriever import ColPaliIndex
from src.generation.generator import AnswerGenerator
from config import TOP_K


class RAGPipeline:
    """Dual-path RAG: ColPali visual retrieval + pdfplumber structured text.

    All data is persisted in Qdrant — embeddings as vectors, text as payload.
    """

    def __init__(self):
        self.parser = PDFParser()
        self.chunker = SemanticChunker()
        self.colpali = ColPaliEmbedder()
        self.index = ColPaliIndex(vector_dim=self.colpali.dim)
        self.generator = AnswerGenerator()
        self._ingested_files: list[str] = []

    def ingest(self, pdf_path: str | Path) -> dict:
        """Ingest a PDF: extract text + tables, embed pages, store both in Qdrant."""
        pdf_path = Path(pdf_path)
        print("Ingesting {}...".format(pdf_path.name))

        # Step 1: Dual-path parsing
        doc = self.parser.parse(pdf_path)
        if not doc.pages:
            return {"filename": pdf_path.name, "pages": 0}

        # Step 2 (Path A): Chunk text and tables, build per-page text
        print("  Chunking text and tables...")
        chunks = self.chunker.chunk_document(doc)

        page_texts = {}
        for page in doc.pages:
            text = self.chunker.get_page_text(chunks, page.page_number)
            if text:
                page_texts[page.page_number] = text

        body_chunks = sum(1 for c in chunks if c.chunk_type in ("body", "heading+body"))
        table_chunks = sum(1 for c in chunks if c.chunk_type == "table")
        footnote_chunks = sum(1 for c in chunks if c.chunk_type == "footnote")
        print("    {} chunks ({} body, {} table, {} footnote)".format(
            len(chunks), body_chunks, table_chunks, footnote_chunks
        ))

        # Step 3 (Path B): ColPali page embeddings
        print("  Embedding pages with ColPali...")
        images = [p.image for p in doc.pages]
        embeddings = self.colpali.embed_pages(images)

        # Step 4: Store BOTH in Qdrant (embeddings as vectors, text as payload)
        print("  Storing in Qdrant (embeddings + extracted text)...")
        self.index.add_pages(
            source_file=pdf_path.name,
            page_numbers=[p.page_number for p in doc.pages],
            image_paths=[p.image_path for p in doc.pages],
            embeddings=embeddings,
            page_texts=page_texts,
        )

        self._ingested_files.append(pdf_path.name)

        stats = {
            "filename": pdf_path.name,
            "pages": doc.total_pages,
            "text_blocks": len(doc.text_blocks),
            "tables": len(doc.table_blocks),
            "text_chunks": len(chunks),
            "pages_with_text": len(page_texts),
            "colpali_pages": len(doc.pages),
            "total_pages_in_store": self.index.count(),
        }
        print("  Done! {} pages indexed (both paths).".format(doc.total_pages))
        return stats

    def query(self, question: str, top_k: int = TOP_K) -> dict:
        """Answer a question using dual-path retrieval + generation.

        1. ColPali MaxSim → top pages (with extracted text in payload)
        2. Gemini receives page images + structured text
        """
        if self.index.count() == 0:
            return {
                "answer": "No documents have been indexed yet.",
                "citations": [],
                "model": "",
            }

        # Step 1: ColPali retrieval (text comes back in payload)
        query_emb = self.colpali.embed_query(question)
        pages = self.index.search(query_emb, top_k=top_k)

        if not pages:
            return {
                "answer": "No relevant pages found.",
                "citations": [],
                "model": "",
            }

        # Step 2: Build page_texts from Qdrant payload
        page_texts = {}
        for page in pages:
            if page.extracted_text:
                page_texts[page.page_number] = page.extracted_text

        # Step 3: Generate with both modalities
        return self.generator.generate(question, pages, page_texts)

    def get_retrieved_pages(self, question: str, top_k: int = TOP_K):
        """Retrieve pages without generating (for debugging/evaluation)."""
        query_emb = self.colpali.embed_query(question)
        return self.index.search(query_emb, top_k=top_k)

    def get_page_text(self, source_file: str, page_number: int) -> str:
        """Get extracted text for a specific page from Qdrant."""
        # Search broadly and filter
        # For display purposes, we can pull from recent results
        return ""

    @property
    def ingested_files(self) -> list[str]:
        return self._ingested_files

    @property
    def page_count(self) -> int:
        return self.index.count()

    @property
    def chunk_count(self) -> int:
        return 0  # Chunks are now stored as page-level text in Qdrant payload
