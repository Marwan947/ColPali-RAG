"""ColPali visual document embedder.

Loads ColPali (GPU) or ColSmol (CPU fallback) to produce multi-vector
embeddings per document page. Qdrant handles MaxSim scoring natively.
"""

import torch
from PIL import Image

from config import COLPALI_MODEL_CUDA, COLPALI_MODEL_CPU


class ColPaliEmbedder:
    """Embeds document pages and queries using ColPali / ColSmol."""

    def __init__(self):
        self.is_cuda = torch.cuda.is_available()

        if self.is_cuda:
            from colpali_engine.models import ColPali, ColPaliProcessor

            self.model_name = COLPALI_MODEL_CUDA
            self.processor = ColPaliProcessor.from_pretrained(self.model_name)
            self.model = ColPali.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
            )
        else:
            from colpali_engine.models import ColIdefics3, ColIdefics3Processor

            self.model_name = COLPALI_MODEL_CPU
            self.processor = ColIdefics3Processor.from_pretrained(self.model_name)
            self.model = ColIdefics3.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
            )

        self.device = self.model.device
        print(f"Loaded {self.model_name} on {self.device}")

    @property
    def dim(self) -> int:
        return self.model.dim

    def embed_pages(self, images: list[Image.Image], batch_size: int = 2) -> list[list[float]]:
        """Embed page images into multi-vector representations.

        Returns list of embeddings, each as a list of float vectors
        ready for Qdrant upsert.
        """
        all_embeddings = []

        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            batch = self.processor.process_images(batch_images).to(self.device)

            with torch.no_grad():
                embeddings = self.model(**batch)

            for emb in embeddings:
                # Convert to float32 list for Qdrant storage
                all_embeddings.append(emb.cpu().float().numpy().tolist())

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Embed a text query into multi-vector representation.

        Returns embedding as numpy array for Qdrant query.
        """
        batch = self.processor.process_queries([query]).to(self.device)

        with torch.no_grad():
            embeddings = self.model(**batch).to(dtype=torch.float32)

        return embeddings[0].cpu().numpy()
