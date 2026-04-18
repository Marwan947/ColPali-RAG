"""Dual-path multi-modal RAG pipeline.

Path A (Traditional): PDF → pdfplumber → text/table chunks → stored per page
Path B (ColPali):     PDF → page images → ColPali embeddings → Qdrant (MaxSim)

At query time:
  1. ColPali retrieves the most relevant pages via MaxSim
  2. Structured text/tables for those pages are loaded from Path A
  3. Gemini receives BOTH page images AND structured text for best generation
"""

from pathlib import Path

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.chunker import SemanticChunker, Chunk
from src.embeddings.colpali_embedder import ColPaliEmbedder
from src.retrieval.colpali_retriever import ColPaliIndex
from src.generation.generator import AnswerGenerator
from config import TOP_K


class RAGPipeline:
    """Dual-path RAG: ColPali visual retrieval + pdfplumber structured text."""

    def __init__(self):
        self.parser = PDFParser()
        self.chunker = SemanticChunker()
        self.colpali = ColPaliEmbedder()
        self.index = ColPaliIndex(vector_dim=self.colpali.dim)
        self.generator = AnswerGenerator()

        # In-memory store of text chunks keyed by (source_file, page_number)
        self._page_chunks: dict[tuple[str, int], list[Chunk]] = {}
        self._ingested_files: list[str] = []
        self._ingest_stats: list[dict] = []

    def ingest(self, pdf_path: str | Path) -> dict:
        """Ingest a PDF through both paths."""
        pdf_path = Path(pdf_path)
        print(f"Ingesting {pdf_path.name}...")

        # Step 1: Dual-path parsing
        doc = self.parser.parse(pdf_path)
        if not doc.pages:
            return {"filename": pdf_path.name, "pages": 0}

        # Step 2 (Path A): Chunk text and tables, store per page
        print("  Chunking text and tables...")
        chunks = self.chunker.chunk_document(doc)
        for chunk in chunks:
            key = (chunk.source_file, chunk.page_number)
            self._page_chunks.setdefault(key, []).append(chunk)
        print(f"    {len(chunks)} chunks ({sum(1 for c in chunks if c.chunk_type == 'text')} text, "
              f"{sum(1 for c in chunks if c.chunk_type == 'table')} table)")

        # Step 3 (Path B): ColPali page embeddings → Qdrant
        print("  Embedding pages with ColPali...")
        images = [p.image for p in doc.pages]
        embeddings = self.colpali.embed_pages(images)

        print("  Storing in Qdrant...")
        self.index.add_pages(
            source_file=pdf_path.name,
            page_numbers=[p.page_number for p in doc.pages],
            image_paths=[p.image_path for p in doc.pages],
            embeddings=embeddings,
        )

        self._ingested_files.append(pdf_path.name)

        stats = {
            "filename": pdf_path.name,
            "pages": doc.total_pages,
            "text_blocks": len(doc.text_blocks),
            "tables": len(doc.table_blocks),
            "text_chunks": len(chunks),
            "colpali_pages": len(doc.pages),
            "total_pages_in_store": self.index.count(),
        }
        self._ingest_stats.append(stats)
        print(f"  Done! {doc.total_pages} pages indexed (both paths).")
        return stats

    def query(self, question: str, top_k: int = TOP_K) -> dict:
        """Answer a question using dual-path retrieval + generation.

        1. ColPali MaxSim → top pages
        2. Load structured text for those pages
        3. Gemini receives page images + structured text
        """
        if self.index.count() == 0:
            return {
                "answer": "No documents have been indexed yet.",
                "citations": [],
                "model": "",
            }

        # Step 1: ColPali retrieval
        query_emb = self.colpali.embed_query(question)
        pages = self.index.search(query_emb, top_k=top_k)

        if not pages:
            return {
                "answer": "No relevant pages found.",
                "citations": [],
                "model": "",
            }

        # Step 2: Get structured text for retrieved pages
        page_texts = {}
        for page in pages:
            key = (page.source_file, page.page_number)
            chunks = self._page_chunks.get(key, [])
            if chunks:
                page_texts[page.page_number] = self.chunker.get_page_text(
                    chunks, page.page_number
                )

        # Step 3: Generate with both modalities
        return self.generator.generate(question, pages, page_texts)

    def get_retrieved_pages(self, question: str, top_k: int = TOP_K):
        """Retrieve pages without generating (for debugging/evaluation)."""
        query_emb = self.colpali.embed_query(question)
        return self.index.search(query_emb, top_k=top_k)

    def get_page_text(self, source_file: str, page_number: int) -> str:
        """Get structured text for a specific page."""
        key = (source_file, page_number)
        chunks = self._page_chunks.get(key, [])
        return self.chunker.get_page_text(chunks, page_number)

    @property
    def ingested_files(self) -> list[str]:
        return self._ingested_files

    @property
    def page_count(self) -> int:
        return self.index.count()

    @property
    def chunk_count(self) -> int:
        return sum(len(chunks) for chunks in self._page_chunks.values())
