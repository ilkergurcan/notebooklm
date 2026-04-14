"""
Qdrant Vektör DB Servisi — collection yönetimi, upsert ve hybrid search.
Dense (cosine) + Sparse (BM25 IDF) hybrid search, RRF fusion ile.
Tüm çağrılar iç ağdaki Qdrant'a yapılır.
"""

import logging
from uuid import uuid5, NAMESPACE_URL

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    SparseVectorParams,
    Distance,
    Modifier,
    PointStruct,
    Prefetch,
    FusionQuery,
    Fusion,
    Filter,
    FieldCondition,
    MatchAny,
    MatchValue,
)

from app.config import settings
from app.services.embedding_service import get_embeddings_batch, get_bm25_sparse_batch
from app.utils.text_splitter import TextChunk

logger = logging.getLogger(__name__)

DENSE_VECTOR_SIZE = settings.embedding_dimension  # 4096
BATCH_SIZE = settings.batch_size  # 100

# Qdrant client — singleton
_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Qdrant client'ı lazy-load et."""
    global _client
    if _client is None:
        _client = QdrantClient(
            url=settings.qdrant_url,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key or None,
        )
        logger.info(f"Qdrant bağlantısı kuruldu: {settings.qdrant_url}:{settings.qdrant_port}")
    return _client


def ensure_collection(collection_name: str, recreate: bool = False) -> None:
    """Dense (cosine) + Sparse (BM25 IDF) hybrid collection oluştur."""
    client = get_qdrant_client()
    config_kwargs = dict(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(size=DENSE_VECTOR_SIZE, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "bm25": SparseVectorParams(modifier=Modifier.IDF),
        },
    )
    if recreate:
        client.recreate_collection(**config_kwargs)
        logger.info(f"Collection yeniden oluşturuldu: {collection_name}")
    else:
        try:
            client.create_collection(**config_kwargs)
            logger.info(f"Collection oluşturuldu: {collection_name}")
        except Exception as e:
            if "already exists" not in str(e).lower():
                raise
            logger.debug(f"Collection zaten mevcut: {collection_name}")


def delete_collection(collection_name: str) -> None:
    """Qdrant collection'ını tamamen sil."""
    client = get_qdrant_client()
    try:
        client.delete_collection(collection_name=collection_name)
        logger.info(f"Collection silindi: {collection_name}")
    except Exception as e:
        logger.error(f"Collection silme hatası ({collection_name}): {e}")


def make_point_id(doc_path: str, chunk_idx: int) -> str:
    """Aynı doküman+chunk için her zaman aynı UUID üretir — güvenli upsert."""
    return str(uuid5(NAMESPACE_URL, f"{doc_path}:{chunk_idx}"))


def upsert_chunks(
    collection_name: str,
    chunks: list[TextChunk],
    doc_path: str,
    source_id: str,
    filename: str,
) -> int:
    """
    Chunk'ları dense + sparse embedding ile Qdrant'a yaz.
    Batch halinde işler (BATCH_SIZE). Döndürür: yazılan toplam point sayısı.
    """
    client = get_qdrant_client()
    total_upserted = 0
    texts = [c.text for c in chunks]

    for batch_start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[batch_start: batch_start + BATCH_SIZE]
        batch_chunks = chunks[batch_start: batch_start + BATCH_SIZE]

        # Dense ve sparse embedding'leri al
        dense_embeddings = get_embeddings_batch(batch_texts)
        sparse_embeddings = get_bm25_sparse_batch(batch_texts)

        # Qdrant point'leri oluştur
        points = []
        for i, (chunk, dense_vec, sparse_vec) in enumerate(
            zip(batch_chunks, dense_embeddings, sparse_embeddings)
        ):
            idx = batch_start + i
            points.append(PointStruct(
                id=make_point_id(doc_path, idx),
                vector={"dense": dense_vec, "bm25": sparse_vec},
                payload={
                    "text": chunk.text,
                    "source_id": source_id,
                    "source_name": filename,
                    "chunk_idx": idx,
                    "page_number": chunk.metadata.get("page_number"),
                    "content_type": chunk.metadata.get("content_type", ""),
                },
            ))

        client.upsert(collection_name=collection_name, points=points)
        total_upserted += len(points)
        logger.info(
            f"Batch upsert: {len(points)} point yazıldı "
            f"(toplam: {total_upserted}/{len(chunks)})"
        )

    return total_upserted


def hybrid_search(
    collection_name: str,
    query_text: str,
    top_k: int = 5,
    source_ids: list[str] | None = None,
) -> list[dict]:
    """
    Hybrid search: Dense (semantic) + Sparse (BM25 keyword) → Reciprocal Rank Fusion.
    source_ids ile kaynak bazlı filtreleme yapılabilir.
    Döndürür: [{text, source_id, source_name, chunk_idx, page_number, score}]
    """
    client = get_qdrant_client()

    # Query embedding'leri al
    dense_vec = get_embeddings_batch([query_text])[0]
    sparse_vec = get_bm25_sparse_batch([query_text])[0]

    # Opsiyonel kaynak filtresi
    filter_condition = None
    if source_ids:
        filter_condition = Filter(must=[
            FieldCondition(key="source_id", match=MatchAny(any=source_ids))
        ])

    # Hybrid search — prefetch + RRF fusion
    results = client.query_points(
        collection_name=collection_name,
        prefetch=[
            Prefetch(query=dense_vec, using="dense", limit=top_k * 2, filter=filter_condition),
            Prefetch(query=sparse_vec, using="bm25", limit=top_k * 2, filter=filter_condition),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
    )

    # Sonuçları düzenle
    search_results = []
    for point in results.points:
        payload = point.payload
        search_results.append({
            "text": payload.get("text", ""),
            "source_id": payload.get("source_id", ""),
            "source_name": payload.get("source_name", ""),
            "chunk_idx": payload.get("chunk_idx", 0),
            "page_number": payload.get("page_number"),
            "content_type": payload.get("content_type", ""),
            "score": point.score,
        })

    logger.info(f"Hybrid search tamamlandı: {len(search_results)} sonuç (top_k={top_k})")
    return search_results


def delete_source_from_collection(collection_name: str, source_id: str) -> None:
    """Bir kaynağa ait tüm chunk'ları Qdrant'tan sil."""
    client = get_qdrant_client()
    client.delete(
        collection_name=collection_name,
        points_selector=Filter(must=[
            FieldCondition(key="source_id", match=MatchValue(value=source_id))
        ]),
    )
    logger.info(f"Kaynak chunk'ları silindi: source_id={source_id}")


def get_all_chunks_by_source(
    collection_name: str, source_ids: list[str] | None = None, limit: int = 1000
) -> list[dict]:
    """Belirli kaynaklara ait tüm chunk'ları getir (içerik üretimi için)."""
    client = get_qdrant_client()

    filter_condition = None
    if source_ids:
        filter_condition = Filter(must=[
            FieldCondition(key="source_id", match=MatchAny(any=source_ids))
        ])

    results = client.scroll(
        collection_name=collection_name,
        scroll_filter=filter_condition,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    chunks = []
    for point in results[0]:
        payload = point.payload
        chunks.append({
            "text": payload.get("text", ""),
            "source_id": payload.get("source_id", ""),
            "source_name": payload.get("source_name", ""),
            "chunk_idx": payload.get("chunk_idx", 0),
            "page_number": payload.get("page_number"),
        })

    # chunk_idx'e göre sırala
    chunks.sort(key=lambda x: (x["source_name"], x["chunk_idx"]))
    return chunks
