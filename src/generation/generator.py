"""Gemini-based multimodal answer generation.

Receives BOTH page images (from ColPali retrieval) AND structured text/tables
(from pdfplumber extraction) for maximum accuracy.
"""

import google.generativeai as genai
from PIL import Image

from config import GOOGLE_API_KEY, GEMINI_MODEL, LLM_TEMPERATURE
from src.retrieval.colpali_retriever import PageResult


SYSTEM_PROMPT = """You are a precise document QA assistant. You are given:
- Images of document pages (visual content including charts, figures, and layout)
- Extracted text and tables from those pages (structured content)

Rules:
1. Answer the question based ONLY on the provided context.
2. Use BOTH the visual content (images) and the structured text to form your answer.
3. Cite your sources using [Page X] notation after each claim.
4. If you see tables, reference specific data points from them.
5. If you see charts or figures, describe the relevant trends or data points.
6. If the answer cannot be found in the provided pages, say "I cannot find this information in the provided documents."
7. Be concise but thorough."""


class AnswerGenerator:
    """Generates answers from page images + structured text using Gemini."""

    def __init__(self, api_key: str = GOOGLE_API_KEY, model: str = GEMINI_MODEL):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(
            model_name=model,
            system_instruction=SYSTEM_PROMPT,
        )
        self.model_name = model

    def generate(
        self,
        query: str,
        pages: list[PageResult],
        page_texts: dict[int, str] | None = None,
    ) -> dict:
        """Generate an answer from page images + structured text.

        Args:
            query: The user's question.
            pages: ColPali-retrieved pages with images.
            page_texts: Mapping of page_number → extracted text/tables.
        """
        page_texts = page_texts or {}

        # Build multimodal prompt: images + structured text interleaved
        content = []

        for page in pages:
            # Visual: page image
            img = Image.open(page.image_path)
            content.append(img)
            content.append(f"[Above: Page {page.page_number} from {page.source_file}]")

            # Structured: extracted text and tables for this page
            extracted = page_texts.get(page.page_number, "")
            if extracted:
                content.append(
                    f"\n--- Extracted content from Page {page.page_number} ---\n{extracted}\n"
                )

        content.append(f"\nQuestion: {query}")

        response = self.model.generate_content(
            content,
            generation_config=genai.types.GenerationConfig(
                temperature=LLM_TEMPERATURE,
                max_output_tokens=1024,
            ),
        )

        answer = response.text

        citations = []
        for page in pages:
            has_text = bool(page_texts.get(page.page_number))
            citations.append({
                "page": page.page_number,
                "source": page.source_file,
                "score": round(page.score, 2),
                "image_path": page.image_path,
                "has_extracted_text": has_text,
            })

        return {
            "answer": answer,
            "citations": citations,
            "model": self.model_name,
        }
