from sentence_transformers import SentenceTransformer
import numpy as np


class SBERTEncoder:
    """Encode les textes avec Sentence-BERT."""

    def __init__(self, model_name="all-MiniLM-L6-v2", device="cpu"):
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts, batch_size=32, normalize_embeddings=True):
        """
        Transforme une liste de textes en matrice d'embeddings.
        Chaque ligne correspond à un texte.
        """

        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        cleaned_texts = [
            text if isinstance(text, str) else ""
            for text in texts
        ]

        embeddings = self.model.encode(
            cleaned_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings
        )

        return embeddings.astype(np.float32)

    def encode_blocks(self, blocks, batch_size=32):
        """Encode les textes contenus dans les blocs extraits."""

        texts = [block.get("text", "") for block in blocks]
        return self.encode(texts, batch_size=batch_size)
