from __future__ import annotations

"""Smart chunking: semantic and structural segmentation for LLM-friendly retrieval.

Chunking strategies by block type:
  - Headings:   Prepended to the following body chunk as context anchors
  - Body text:  Sentence-boundary splitting with overlap, heading context preserved
  - Tables:     Kept as single chunks with their caption/context attached
  - Footnotes:  Grouped separately so they don't pollute body chunks
"""

import re
from dataclasses import dataclass, field

from config import CHUNK_SIZE, CHUNK_OVERLAP
from src.ingestion.pdf_parser import ParsedDocument, TextBlock


@dataclass
class Chunk:
    content: str
    chunk_type: str  # "heading+body", "body", "table", "footnote"
    page_number: int
    source_file: str
    chunk_id: str = ""
    section_heading: str = ""  # The heading this chunk belongs to


class SemanticChunker:
    """Structure-aware chunker that respects document hierarchy.

    1. Groups text blocks by section (heading → body paragraphs)
    2. Splits body text at sentence boundaries with overlap
    3. Attaches heading context to each body chunk
    4. Preserves tables as whole units with their captions
    5. Separates footnotes into their own chunks
    """

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, doc: ParsedDocument) -> list[Chunk]:
        chunks = []
        idx = 0

        # --- Process text blocks by page, respecting structure ---
        pages = {}
        for block in doc.text_blocks:
            pages.setdefault(block.page_number, []).append(block)

        for page_num in sorted(pages.keys()):
            page_blocks = pages[page_num]
            current_heading = ""
            body_buffer = []
            footnote_buffer = []

            for block in page_blocks:
                if block.block_type == "heading":
                    # Flush accumulated body text before starting new section
                    if body_buffer:
                        for chunk_text in self._split_body(body_buffer, current_heading):
                            chunks.append(Chunk(
                                content=chunk_text,
                                chunk_type="heading+body" if current_heading else "body",
                                page_number=page_num,
                                source_file=doc.filename,
                                chunk_id="{}_text_{}".format(doc.filename, idx),
                                section_heading=current_heading,
                            ))
                            idx += 1
                        body_buffer = []
                    current_heading = block.content

                elif block.block_type == "footnote":
                    footnote_buffer.append(block.content)

                else:  # body
                    body_buffer.append(block.content)

            # Flush remaining body text
            if body_buffer:
                for chunk_text in self._split_body(body_buffer, current_heading):
                    chunks.append(Chunk(
                        content=chunk_text,
                        chunk_type="heading+body" if current_heading else "body",
                        page_number=page_num,
                        source_file=doc.filename,
                        chunk_id="{}_text_{}".format(doc.filename, idx),
                        section_heading=current_heading,
                    ))
                    idx += 1

            # Footnotes as a separate chunk (don't mix with body)
            if footnote_buffer:
                footnote_text = "[FOOTNOTES]\n" + "\n".join(footnote_buffer)
                chunks.append(Chunk(
                    content=footnote_text,
                    chunk_type="footnote",
                    page_number=page_num,
                    source_file=doc.filename,
                    chunk_id="{}_footnote_{}".format(doc.filename, idx),
                ))
                idx += 1

        # --- Tables as whole chunks with context ---
        for table in doc.table_blocks:
            md = table.to_markdown()
            if md.strip():
                chunks.append(Chunk(
                    content=md,
                    chunk_type="table",
                    page_number=table.page_number,
                    source_file=doc.filename,
                    chunk_id="{}_table_{}".format(doc.filename, idx),
                ))
                idx += 1

        return chunks

    def _split_body(self, paragraphs: list[str], heading: str) -> list[str]:
        """Split body paragraphs into chunks, prepending the section heading.

        Keeps paragraphs intact when possible. Only splits a paragraph
        if it exceeds chunk_size on its own.
        """
        # Calculate available space after heading prefix
        heading_prefix = "[Section: {}]\n".format(heading) if heading else ""
        available = self.chunk_size - len(heading_prefix)

        result_chunks = []
        current = ""

        for para in paragraphs:
            # If adding this paragraph would exceed the limit, flush
            if current and len(current) + len(para) + 1 > available:
                result_chunks.append(heading_prefix + current.strip())
                # Overlap: keep the tail of the current chunk
                overlap = current[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                current = overlap

            # If a single paragraph exceeds chunk_size, split by sentences
            if len(para) > available:
                if current.strip():
                    result_chunks.append(heading_prefix + current.strip())
                    current = ""
                for sentence_chunk in self._split_sentences(para, available):
                    result_chunks.append(heading_prefix + sentence_chunk)
            else:
                current += para + "\n"

        if current.strip():
            result_chunks.append(heading_prefix + current.strip())

        return result_chunks if result_chunks else [heading_prefix + " ".join(paragraphs)]

    def _split_sentences(self, text: str, max_size: int) -> list[str]:
        """Split text at sentence boundaries with overlap."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current = ""

        for sentence in sentences:
            if len(current) + len(sentence) > max_size and current:
                chunks.append(current.strip())
                overlap = current[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                current = overlap + sentence + " "
            else:
                current += sentence + " "

        if current.strip():
            chunks.append(current.strip())

        return chunks

    def get_page_text(self, chunks: list[Chunk], page_number: int) -> str:
        """Get all structured text content for a given page, organized by type."""
        page_chunks = [c for c in chunks if c.page_number == page_number]

        sections = {"heading+body": [], "body": [], "table": [], "footnote": []}
        for c in page_chunks:
            sections.get(c.chunk_type, sections["body"]).append(c.content)

        parts = []

        # Body and heading+body chunks first
        for content in sections["heading+body"] + sections["body"]:
            parts.append(content)

        # Tables
        for content in sections["table"]:
            parts.append("[TABLE]\n" + content)

        # Footnotes last
        for content in sections["footnote"]:
            parts.append(content)

        return "\n\n".join(parts)
