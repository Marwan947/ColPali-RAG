from __future__ import annotations

"""Qdrant-based ColPali retriever with native MaxSim scoring.

Stores both ColPali multi-vector embeddings AND extracted text/table
chunks as payload, so everything is persistent and retrieved together.
"""

import uuid
from dataclasses import dataclass

import numpy as np
from PIL import Image
from qdrant_client import QdrantClient, models

from config import QDRANT_URL, QDRANT_COLLECTION, QDRANT_VECTOR_NAME


@dataclass
class PageResult:
    """A retrieved page with its metadata, text, and relevance score."""
    page_number: int
    source_file: str
    image_path: str
    score: float
    extracted_text: str = ""  # Structured text from Path A

    def load_image(self) -> Image.Image:
        return Image.open(self.image_path)


class ColPaliIndex:
    """Qdrant-backed index for ColPali multi-vector page embeddings.

    Each page point stores:
      - vector:  ColPali multi-vector embedding (for MaxSim retrieval)
      - payload: source_file, page_number, image_path, extracted_text
    """

    def __init__(self, vector_dim: int, url: str = QDRANT_URL):
        self.client = QdrantClient(url)
        self.collection_name = QDRANT_COLLECTION
        self.vector_name = QDRANT_VECTOR_NAME
        self._ensure_collection(vector_dim)

    def _ensure_collection(self, vector_dim: int):
        """Create Qdrant collection with MaxSim multi-vector config."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                self.collection_name,
                vectors_config={
                    self.vector_name: models.VectorParams(
                        size=vector_dim,
                        distance=models.Distance.DOT,
                        multivector_config=models.MultiVectorConfig(
                            comparator=models.MultiVectorComparator.MAX_SIM,
                        ),
                        hnsw_config=models.HnswConfigDiff(m=0),
                    )
                },
            )

    def add_pages(
        self,
        source_file: str,
        page_numbers: list[int],
        image_paths: list[str],
        embeddings: list,
        page_texts: dict[int, str] = None,
    ):
        """Add page embeddings and extracted text to Qdrant.

        Args:
            source_file: PDF filename.
            page_numbers: List of page numbers.
            image_paths: List of page image file paths.
            embeddings: List of ColPali multi-vector embeddings.
            page_texts: Mapping of page_number → extracted text/tables.
        """
        page_texts = page_texts or {}

        for page_num, img_path, emb in zip(page_numbers, image_paths, embeddings):
            self.client.upsert(
                self.collection_name,
                points=[
                    models.PointStruct(
                        id=uuid.uuid4().hex,
                        vector={self.vector_name: emb},
                        payload={
                            "source_file": source_file,
                            "page_number": page_num,
                            "image_path": img_path,
                            "extracted_text": page_texts.get(page_num, ""),
                        },
                    )
                ],
            )

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[PageResult]:
        """Retrieve top-k pages using Qdrant's native MaxSim scoring.

        Returns page results with both image paths and extracted text.
        """
        results = self.client.query_points(
            self.collection_name,
            query=query_embedding,
            using=self.vector_name,
            limit=top_k,
            with_payload=True,
        ).points

        return [
            PageResult(
                page_number=point.payload["page_number"],
                source_file=point.payload["source_file"],
                image_path=point.payload["image_path"],
                score=point.score,
                extracted_text=point.payload.get("extracted_text", ""),
            )
            for point in results
        ]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return self.client.get_collection(self.collection_name).points_count

    def clear(self):
        """Delete and recreate the collection."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
