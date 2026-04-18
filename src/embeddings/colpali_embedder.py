from __future__ import annotations

"""ColPali visual document embedder with MPS (Apple Silicon) support.

Device priority: CUDA → MPS (Apple Silicon) → CPU
Uses ColPali v1.3 on CUDA, ColSmol-256M on MPS/CPU.
"""

import torch
from PIL import Image

from config import COLPALI_MODEL_CUDA, COLPALI_MODEL_CPU


def _get_device():
    """Select best available device."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ColPaliEmbedder:
    """Embeds document pages and queries using ColPali / ColSmol."""

    def __init__(self):
        self.device = _get_device()
        use_cuda_model = self.device == "cuda"

        # float32 for MPS (bfloat16 not fully supported on MPS)
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        if use_cuda_model:
            from colpali_engine.models import ColPali, ColPaliProcessor

            self.model_name = COLPALI_MODEL_CUDA
            self.processor = ColPaliProcessor.from_pretrained(self.model_name)
            self.model = ColPali.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                attn_implementation="eager",
            ).to(self.device).eval()
        else:
            from colpali_engine.models import ColIdefics3, ColIdefics3Processor

            self.model_name = COLPALI_MODEL_CPU
            self.processor = ColIdefics3Processor.from_pretrained(self.model_name)
            self.model = ColIdefics3.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                attn_implementation="eager",
            ).to(self.device).eval()

        print("Loaded {} on {}".format(self.model_name, self.device))

    @property
    def dim(self) -> int:
        return self.model.dim

    def embed_pages(self, images: list[Image.Image], batch_size: int = 1) -> list[list[float]]:
        """Embed page images into multi-vector representations."""
        all_embeddings = []
        total = len(images)

        for i in range(0, total, batch_size):
            page_num = i + 1
            print("    Page {}/{}...".format(page_num, total))
            batch_images = images[i:i + batch_size]
            batch = self.processor.process_images(batch_images).to(self.device)

            with torch.no_grad():
                embeddings = self.model(**batch)

            for emb in embeddings:
                all_embeddings.append(emb.cpu().float().numpy().tolist())

        return all_embeddings

    def embed_query(self, query: str):
        """Embed a text query into multi-vector representation."""
        batch = self.processor.process_queries([query]).to(self.device)

        with torch.no_grad():
            embeddings = self.model(**batch)

        return embeddings[0].cpu().float().numpy()
