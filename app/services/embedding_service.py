"""
Embedding Servisi — Dense (Qwen3-Embedding) + Sparse (BM25) hybrid embedding.
Dense: Self-hosted Qwen3-Embedding API (4096 boyutlu vektör).
Sparse: fastembed kütüphanesi ile lokal BM25 (API gerektirmez).
Dış servise bağlantı YOKTUR — tüm çağrılar iç ağa yapılır.
"""

import logging

import httpx
from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector

from app.config import settings

logger = logging.getLogger(__name__)

# BM25 sparse embedding modeli — uygulama başlangıcında bir kez yüklenir (singleton)
_bm25_model: SparseTextEmbedding | None = None


def _get_bm25_model() -> SparseTextEmbedding:
    """BM25 modelini lazy-load et (ilk çağrıda yüklenir)."""
    global _bm25_model
    if _bm25_model is None:
        logger.info("BM25 modeli yükleniyor (Qdrant/bm25)...")
        _bm25_model = SparseTextEmbedding(model_name="Qdrant/bm25")
        logger.info("BM25 modeli yüklendi.")
    return _bm25_model


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Qwen3-Embedding modeli — 4096 boyutlu dense vektör üretir.
    Self-hosted, OpenAI-uyumlu endpoint.
    """
    if not texts:
        return []

    try:
        response = httpx.post(
            url=settings.embedding_url,
            json={"model": settings.embedding_model, "input": texts},
            headers={"Authorization": f"Bearer {settings.embedding_api_key}"},
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()["data"]
        return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]
    except httpx.HTTPStatusError as e:
        logger.error(f"Embedding API HTTP hatası: {e.response.status_code} - {e.response.text}")
        raise
    except Exception as e:
        logger.error(f"Embedding API bağlantı hatası: {e}")
        raise


def get_bm25_sparse_batch(texts: list[str]) -> list[SparseVector]:
    """BM25 sparse embedding — tamamen lokal, fastembed ile. API gerektirmez."""
    if not texts:
        return []

    try:
        model = _get_bm25_model()
        embeddings = list(model.embed(texts))
        return [
            SparseVector(
                indices=emb.indices.tolist(),
                values=emb.values.tolist(),
            )
            for emb in embeddings
        ]
    except Exception as e:
        logger.error(f"BM25 embedding hatası: {e}")
        raise
