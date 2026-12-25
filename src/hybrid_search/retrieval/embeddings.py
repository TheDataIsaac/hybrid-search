"""Sentence embeddings from a local model. Vectors are normalised, so similarity is a dot product."""

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # slow to import, so only when needed

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def count_tokens(self, text: str) -> int:
        """Exact token count from the embedding model's tokenizer (excluding special tokens)."""
        return len(self.model.tokenizer.encode(text, add_special_tokens=False, truncation=False))

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=show_progress)
        return np.asarray(vectors, dtype="float32")
