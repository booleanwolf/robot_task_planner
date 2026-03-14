"""
Text Encoder.

Encodes natural-language instructions into dense embeddings.
Supports two backends:
    1. sentence-transformers  (preferred, produces richer embeddings)
    2. Bag-of-words TF-IDF fallback (zero-dependency, for quick runs)

Both backends expose the same interface:
    encoder.encode(text: str | List[str]) -> torch.Tensor  (B, embed_dim)
"""

import math
import torch
import torch.nn as nn
import numpy as np
from typing import List, Union


# ──────────────────────────────────────────────────────────────────────────────
# Backend detection
# ──────────────────────────────────────────────────────────────────────────────

try:
    from sentence_transformers import SentenceTransformer
    _HAS_SBERT = True
except ImportError:
    _HAS_SBERT = False


# ──────────────────────────────────────────────────────────────────────────────
# Fallback: lightweight BoW encoder
# ──────────────────────────────────────────────────────────────────────────────

class _BowEncoder:
    """
    Deterministic bag-of-characters hash encoder.
    Produces a fixed-length vector without any model weights.
    Useful for integration testing without downloading model weights.
    """

    def __init__(self, dim: int = 128):
        self.dim = dim

    def encode(
        self,
        sentences: Union[str, List[str]],
        convert_to_tensor: bool = True,
    ) -> torch.Tensor:
        if isinstance(sentences, str):
            sentences = [sentences]
        vecs = [self._hash_sentence(s) for s in sentences]
        arr  = np.stack(vecs).astype(np.float32)
        return torch.from_numpy(arr) if convert_to_tensor else arr

    def _hash_sentence(self, text: str) -> np.ndarray:
        text = text.lower()
        vec  = np.zeros(self.dim, dtype=np.float32)
        for i, ch in enumerate(text):
            idx = (ord(ch) * 31 + i * 17) % self.dim
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-8)

    @property
    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


# ──────────────────────────────────────────────────────────────────────────────
# Public encoder class
# ──────────────────────────────────────────────────────────────────────────────

class TextEncoder(nn.Module):
    """
    Wraps a sentence encoder and exposes a uniform interface.

    Parameters
    ----------
    model_name : sentence-transformers model identifier, e.g.
                 "all-MiniLM-L6-v2"  (384-dim)
                 "all-mpnet-base-v2" (768-dim)
                 or None to use the BoW fallback.
    freeze     : if True (default), encoder weights are frozen.
    bow_dim    : fallback BoW embedding dimension.
    """

    def __init__(
        self,
        model_name = "all-MiniLM-L6-v2",  # str or None
        freeze:     bool       = True,
        bow_dim:    int        = 128,
    ):
        super().__init__()
        self._use_sbert = False

        if model_name and _HAS_SBERT:
            self._model     = SentenceTransformer(model_name)
            self._use_sbert = True
            self.embed_dim  = self._model.get_sentence_embedding_dimension()
            if freeze:
                for param in self._model.parameters():
                    param.requires_grad_(False)
        else:
            if model_name and not _HAS_SBERT:
                print(
                    "[TextEncoder] sentence-transformers not found. "
                    "Falling back to BoW encoder. "
                    "Install with:  pip install sentence-transformers"
                )
            self._model    = _BowEncoder(dim=bow_dim)
            self.embed_dim = bow_dim

    # ── encode ────────────────────────────────────────────────────────────────
    def encode(
        self,
        text:   Union[str, List[str]],
        device=None,  # Optional[torch.device]
    ) -> torch.Tensor:
        """
        Encode one or more sentences.

        Returns
        -------
        embeddings : (B, embed_dim)  float32
        """
        if isinstance(text, str):
            text = [text]

        if self._use_sbert:
            with torch.no_grad():
                emb = self._model.encode(
                    text,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )
        else:
            emb = self._model.encode(text, convert_to_tensor=True)

        if device is not None:
            emb = emb.to(device)

        return emb.float()

    def forward(self, text: Union[str, List[str]], device=None) -> torch.Tensor:
        return self.encode(text, device=device)

    def __repr__(self) -> str:
        backend = "sentence-transformers" if self._use_sbert else "BoW"
        return f"TextEncoder(backend={backend!r}, embed_dim={self.embed_dim})"