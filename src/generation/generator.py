from __future__ import annotations

"""Gemini-based multimodal answer generation via Vertex AI.

Receives BOTH page images (from ColPali retrieval) AND structured text/tables
(from pdfplumber extraction) for maximum accuracy.
"""

from google import genai
from google.genai import types
from google.oauth2 import service_account
from PIL import Image

from config import (
    GOOGLE_CREDENTIALS_JSON, GOOGLE_PROJECT, GOOGLE_LOCATION,
    GEMINI_MODEL, LLM_TEMPERATURE,
)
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

    def __init__(self, model: str = GEMINI_MODEL):
        credentials = service_account.Credentials.from_service_account_file(
            str(GOOGLE_CREDENTIALS_JSON),
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
        self.client = genai.Client(
            vertexai=True,
            project=GOOGLE_PROJECT,
            location=GOOGLE_LOCATION,
            credentials=credentials,
        )
        self.model_name = model

    def generate(
        self,
        query: str,
        pages: list[PageResult],
        page_texts: dict[int, str] = None,
    ) -> dict:
        """Generate an answer from page images + structured text."""
        page_texts = page_texts or {}

        parts = []

        for page in pages:
            img = Image.open(page.image_path)
            parts.append(img)
            parts.append("[Above: Page {} from {}]".format(page.page_number, page.source_file))

            extracted = page_texts.get(page.page_number, "")
            if extracted:
                parts.append(
                    "\n--- Extracted content from Page {} ---\n{}\n".format(
                        page.page_number, extracted
                    )
                )

        parts.append("\nQuestion: {}".format(query))

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=LLM_TEMPERATURE,
                max_output_tokens=1024,
            ),
        )

        answer = response.text

        citations = []
        for page in pages:
            citations.append({
                "page": page.page_number,
                "source": page.source_file,
                "score": round(page.score, 2),
                "image_path": page.image_path,
                "extracted_text": page_texts.get(page.page_number, ""),
            })

        return {
            "answer": answer,
            "citations": citations,
            "model": self.model_name,
        }
