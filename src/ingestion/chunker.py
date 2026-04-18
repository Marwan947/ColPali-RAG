"""Semantic and structural chunking for extracted text and tables.

Produces text chunks that are stored per-page so the generator can pair
them with ColPali-retrieved page images for richer LLM context.
"""

import re
from dataclasses import dataclass, field

from config import CHUNK_SIZE, CHUNK_OVERLAP
from src.ingestion.pdf_parser import ParsedDocument


@dataclass
class Chunk:
    content: str
    chunk_type: str  # "text" or "table"
    page_number: int
    source_file: str
    chunk_id: str = ""


class SemanticChunker:
    """Splits extracted text and tables into retrieval-friendly chunks."""

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, doc: ParsedDocument) -> list[Chunk]:
        chunks = []
        idx = 0

        # Chunk text blocks with sentence-boundary splitting
        for block in doc.text_blocks:
            for text in self._split_text(block.content):
                chunks.append(Chunk(
                    content=text,
                    chunk_type="text",
                    page_number=block.page_number,
                    source_file=doc.filename,
                    chunk_id=f"{doc.filename}_text_{idx}",
                ))
                idx += 1

        # Each table becomes one chunk (preserves structure)
        for table in doc.table_blocks:
            md = table.to_markdown()
            if md.strip():
                chunks.append(Chunk(
                    content=md,
                    chunk_type="table",
                    page_number=table.page_number,
                    source_file=doc.filename,
                    chunk_id=f"{doc.filename}_table_{idx}",
                ))
                idx += 1

        return chunks

    def _split_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks respecting sentence boundaries."""
        if len(text) <= self.chunk_size:
            return [text]

        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current = ""

        for sentence in sentences:
            if len(current) + len(sentence) > self.chunk_size and current:
                chunks.append(current.strip())
                overlap = current[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                current = overlap + sentence + " "
            else:
                current += sentence + " "

        if current.strip():
            chunks.append(current.strip())

        return chunks

    def get_page_text(self, chunks: list[Chunk], page_number: int) -> str:
        """Get all text content for a given page number."""
        page_chunks = [c for c in chunks if c.page_number == page_number]
        parts = []
        for c in page_chunks:
            label = "TABLE" if c.chunk_type == "table" else "TEXT"
            parts.append(f"[{label}]\n{c.content}")
        return "\n\n".join(parts)
