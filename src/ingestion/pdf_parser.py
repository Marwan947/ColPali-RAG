from __future__ import annotations

"""Dual-path PDF parser with structural element detection.

Path A (Traditional): Extracts text, tables, headings, footnotes using pdfplumber.
Path B (ColPali):     Renders each page as an image for visual embedding.
"""

import re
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
    block_type: str = "body"  # "heading", "body", "footnote"


@dataclass
class TableBlock:
    rows: list[list[str]]
    page_number: int
    context: str = ""  # Surrounding text (caption / preceding paragraph)

    def to_markdown(self) -> str:
        if not self.rows:
            return ""
        header = self.rows[0]
        md = ""
        if self.context:
            md += f"Table context: {self.context}\n\n"
        md += "| " + " | ".join(str(c) for c in header) + " |\n"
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
    # Path B
    pages: list[PageImage] = field(default_factory=list)
    # Path A
    text_blocks: list[TextBlock] = field(default_factory=list)
    table_blocks: list[TableBlock] = field(default_factory=list)


class PDFParser:
    """Dual-path PDF parser with structural element detection."""

    # Patterns for structural detection
    HEADING_PATTERNS = [
        re.compile(r'^(?:Chapter|Section|Part)\s+\d', re.IGNORECASE),
        re.compile(r'^\d+\.[\d.]*\s+[A-Z]'),           # "1.2 Title"
        re.compile(r'^[IVXLC]+\.\s+[A-Z]'),             # "IV. Title"
        re.compile(r'^[A-Z][A-Z\s]{4,}$'),              # "ALL CAPS LINE"
    ]

    FOOTNOTE_PATTERNS = [
        re.compile(r'^\d+\s+[A-Z].*\.{0,1}$'),          # "1 Footnote text."
        re.compile(r'^Source:', re.IGNORECASE),
        re.compile(r'^Note:', re.IGNORECASE),
        re.compile(r'^\*'),
    ]

    TABLE_CONTEXT_PATTERNS = [
        re.compile(r'Table\s+\d', re.IGNORECASE),
        re.compile(r'Figure\s+\d', re.IGNORECASE),
    ]

    def __init__(self, dpi: int = 144):
        self.dpi = dpi

    def parse(self, pdf_path: str | Path) -> ParsedDocument:
        pdf_path = Path(pdf_path)
        doc = ParsedDocument(filename=pdf_path.name)

        # --- Path A: Structured extraction ---
        print("  Extracting text and tables (pdfplumber)...")
        with pdfplumber.open(pdf_path) as pdf:
            doc.total_pages = len(pdf.pages)

            for page_num, page in enumerate(pdf.pages, start=1):
                # Try multiple extraction strategies, pick the best one
                text = self._extract_text_best_effort(page)
                if text and text.strip():
                    classified = self._classify_text_blocks(text, page_num)
                    doc.text_blocks.extend(classified)

                # Table extraction with surrounding context
                tables = page.extract_tables(
                    table_settings={
                        "vertical_strategy": "lines",
                        "horizontal_strategy": "lines",
                    }
                )
                for table in tables:
                    if table and len(table) > 1:
                        cleaned = self._clean_table(table)
                        if cleaned:
                            context = self._find_table_context(text or "", table)
                            doc.table_blocks.append(
                                TableBlock(
                                    rows=cleaned,
                                    page_number=page_num,
                                    context=context,
                                )
                            )

        headings = sum(1 for b in doc.text_blocks if b.block_type == "heading")
        footnotes = sum(1 for b in doc.text_blocks if b.block_type == "footnote")
        body = sum(1 for b in doc.text_blocks if b.block_type == "body")
        print(f"    {body} body blocks, {headings} headings, "
              f"{footnotes} footnotes, {len(doc.table_blocks)} tables")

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

    def _classify_text_blocks(self, page_text: str, page_number: int) -> list[TextBlock]:
        """Split page text into paragraphs and classify each as heading, body, or footnote."""
        blocks = []
        paragraphs = self._split_into_paragraphs(page_text)

        in_footnote_zone = False

        for para in paragraphs:
            stripped = para.strip()
            if not stripped:
                continue

            # Check if we've entered the footnote zone (bottom of page)
            if self._is_footnote(stripped):
                in_footnote_zone = True

            if in_footnote_zone:
                block_type = "footnote"
            elif self._is_heading(stripped):
                block_type = "heading"
                in_footnote_zone = False  # Reset if we see a heading
            else:
                block_type = "body"

            blocks.append(TextBlock(
                content=stripped,
                page_number=page_number,
                block_type=block_type,
            ))

        return blocks

    def _split_into_paragraphs(self, text: str) -> list[str]:
        """Split text into paragraphs based on double newlines or significant whitespace."""
        # Split on double newlines (paragraph breaks)
        paragraphs = re.split(r'\n\s*\n', text)

        # If no double newlines, try single newlines with heuristics
        if len(paragraphs) <= 1:
            lines = text.split('\n')
            paragraphs = []
            current = ""
            for line in lines:
                stripped = line.strip()
                # New paragraph if: line is short (heading), starts with number, or is empty
                if (not stripped or
                    self._is_heading(stripped) or
                    (current and len(stripped) < 40 and stripped[-1:] not in '.,;:')):
                    if current.strip():
                        paragraphs.append(current.strip())
                    current = stripped + " "
                else:
                    current += stripped + " "
            if current.strip():
                paragraphs.append(current.strip())

        return paragraphs

    def _is_heading(self, text: str) -> bool:
        """Detect if a text line is likely a section heading."""
        # Short lines in title case or all caps are likely headings
        if len(text) > 150:
            return False
        for pattern in self.HEADING_PATTERNS:
            if pattern.match(text):
                return True
        # Short line that ends without period and is title-cased
        if len(text) < 80 and not text.endswith('.') and text[0].isupper():
            words = text.split()
            if len(words) <= 8 and sum(1 for w in words if w[0:1].isupper()) > len(words) * 0.5:
                return True
        return False

    def _is_footnote(self, text: str) -> bool:
        """Detect if text is likely a footnote or source note."""
        for pattern in self.FOOTNOTE_PATTERNS:
            if pattern.match(text):
                return True
        return False

    def _find_table_context(self, page_text: str, table: list) -> str:
        """Extract caption or surrounding context for a table."""
        for pattern in self.TABLE_CONTEXT_PATTERNS:
            match = pattern.search(page_text)
            if match:
                # Get the full line containing the match
                start = page_text.rfind('\n', 0, match.start()) + 1
                end = page_text.find('\n', match.end())
                if end == -1:
                    end = len(page_text)
                return page_text[start:end].strip()
        return ""

    def _extract_text_best_effort(self, page) -> str:
        """Try multiple extraction strategies and return the cleanest result.

        Some PDFs encode spaces properly (strategy 1 works), others don't
        (need character-level reconstruction with strategy 2).
        """
        # Strategy 1: Default extraction with generous tolerance
        text1 = page.extract_text(x_tolerance=3, y_tolerance=3) or ""

        # Check if text has merged words (low space-to-char ratio)
        space_ratio = text1.count(' ') / max(len(text1), 1)

        if space_ratio > 0.10:
            # Text has reasonable spacing, use it
            return self._clean_text(text1)

        # Strategy 2: Layout mode (preserves spatial positioning)
        text2 = page.extract_text(layout=True, x_tolerance=2, y_tolerance=3) or ""
        space_ratio2 = text2.count(' ') / max(len(text2), 1)

        if space_ratio2 > 0.10:
            return self._clean_text(text2)

        # Strategy 3: Character-level reconstruction with word boundaries
        text3 = self._extract_from_chars(page)
        if text3:
            return self._clean_text(text3)

        # Fallback: return best available with aggressive cleanup
        return self._clean_text(text1)

    def _extract_from_chars(self, page) -> str:
        """Reconstruct text from individual characters using position data.

        When pdfplumber merges words, we can use the x-coordinates of
        individual characters to detect word boundaries.
        """
        chars = page.chars
        if not chars:
            return ""

        # Sort by y (top), then x (left)
        chars = sorted(chars, key=lambda c: (round(c['top'], 1), c['x0']))

        lines = []
        current_line = []
        prev_top = None

        for char in chars:
            top = round(char['top'], 1)

            # New line if y-position changes significantly
            if prev_top is not None and abs(top - prev_top) > 3:
                if current_line:
                    lines.append(self._chars_to_text(current_line))
                current_line = []

            current_line.append(char)
            prev_top = top

        if current_line:
            lines.append(self._chars_to_text(current_line))

        return '\n'.join(lines)

    def _chars_to_text(self, chars: list) -> str:
        """Convert a list of character dicts to text with proper spacing."""
        if not chars:
            return ""

        result = chars[0]['text']
        for i in range(1, len(chars)):
            prev = chars[i - 1]
            curr = chars[i]

            # Calculate gap between end of previous char and start of current
            gap = curr['x0'] - prev['x1']

            # If gap is larger than ~30% of average char width, insert space
            avg_width = (prev.get('width', 5) + curr.get('width', 5)) / 2
            if gap > avg_width * 0.3:
                result += ' '

            result += curr['text']

        return result

    def _clean_text(self, text: str) -> str:
        """Fix remaining extraction issues after spacing reconstruction."""
        # Insert space before capital after lowercase (residual merges)
        text = re.sub(r'([a-z,])([A-Z])', r'\1 \2', text)
        # Insert space between closing paren/period and letter
        text = re.sub(r'([.)])([A-Z])', r'\1 \2', text)
        # Collapse multiple spaces
        text = re.sub(r'  +', ' ', text)
        # Clean up excessive whitespace lines
        text = re.sub(r'\n[ \t]+\n', '\n\n', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _clean_table(self, table: list[list]) -> list[list[str]]:
        cleaned = []
        for row in table:
            cleaned_row = [str(cell).strip() if cell is not None else "" for cell in row]
            if any(cell for cell in cleaned_row):
                cleaned.append(cleaned_row)
        return cleaned
