"""Dual-path PDF parser.

Path A (Traditional): Extracts text, tables, and metadata using pdfplumber.
Path B (ColPali):     Renders each page as an image for visual embedding.

Both paths run during ingestion so the system has structured text for the LLM
AND visual embeddings for retrieval.
"""

from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
from PIL import Image
from pdf2image import convert_from_path

from config import EXTRACTED_IMAGES_DIR


# --- Path B: Page images for ColPali ---

@dataclass
class PageImage:
    image: Image.Image
    page_number: int
    image_path: str


# --- Path A: Structured extraction ---

@dataclass
class TextBlock:
    content: str
    page_number: int


@dataclass
class TableBlock:
    rows: list[list[str]]
    page_number: int

    def to_markdown(self) -> str:
        if not self.rows:
            return ""
        header = self.rows[0]
        md = "| " + " | ".join(str(c) for c in header) + " |\n"
        md += "| " + " | ".join("---" for _ in header) + " |\n"
        for row in self.rows[1:]:
            padded = row + [""] * (len(header) - len(row))
            md += "| " + " | ".join(str(c) for c in padded[:len(header)]) + " |\n"
        return md

    def to_text(self) -> str:
        return "\n".join("\t".join(str(c) if c else "" for c in row) for row in self.rows)


# --- Combined document ---

@dataclass
class ParsedDocument:
    filename: str
    total_pages: int = 0
    # Path B: page images
    pages: list[PageImage] = field(default_factory=list)
    # Path A: structured content
    text_blocks: list[TextBlock] = field(default_factory=list)
    table_blocks: list[TableBlock] = field(default_factory=list)


class PDFParser:
    """Dual-path PDF parser: structured extraction + page images."""

    def __init__(self, dpi: int = 144):
        self.dpi = dpi

    def parse(self, pdf_path: str | Path) -> ParsedDocument:
        pdf_path = Path(pdf_path)
        doc = ParsedDocument(filename=pdf_path.name)

        # --- Path A: Text and table extraction via pdfplumber ---
        print("  Extracting text and tables (pdfplumber)...")
        with pdfplumber.open(pdf_path) as pdf:
            doc.total_pages = len(pdf.pages)

            for page_num, page in enumerate(pdf.pages, start=1):
                # Text extraction
                text = page.extract_text()
                if text and text.strip():
                    doc.text_blocks.append(
                        TextBlock(content=text.strip(), page_number=page_num)
                    )

                # Table extraction
                tables = page.extract_tables()
                for table in tables:
                    if table and len(table) > 1:
                        cleaned = self._clean_table(table)
                        if cleaned:
                            doc.table_blocks.append(
                                TableBlock(rows=cleaned, page_number=page_num)
                            )

        print(f"    {len(doc.text_blocks)} text blocks, {len(doc.table_blocks)} tables")

        # --- Path B: Page images for ColPali ---
        print(f"  Rendering page images (DPI={self.dpi})...")
        doc_image_dir = EXTRACTED_IMAGES_DIR / pdf_path.stem
        doc_image_dir.mkdir(parents=True, exist_ok=True)

        try:
            images = convert_from_path(pdf_path, dpi=self.dpi)
            for page_num, img in enumerate(images, start=1):
                image_path = doc_image_dir / f"page_{page_num}.png"
                img.save(str(image_path))
                doc.pages.append(PageImage(
                    image=img,
                    page_number=page_num,
                    image_path=str(image_path),
                ))
        except Exception as e:
            print(f"    Warning: Could not render page images: {e}")

        print(f"    {len(doc.pages)} page images")
        return doc

    def _clean_table(self, table: list[list]) -> list[list[str]]:
        cleaned = []
        for row in table:
            cleaned_row = [str(cell).strip() if cell is not None else "" for cell in row]
            if any(cell for cell in cleaned_row):
                cleaned.append(cleaned_row)
        return cleaned
