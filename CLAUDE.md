# CLAUDE.md — NotebookLM Benzeri RAG Tabanlı Doküman Asistanı

## 🔒 GÜVENLİK — MUTLAK KURAL

> **Bu proje bir BANKANIN iç kullanımı içindir. Hiçbir veri dış dünyaya çıkmamalıdır.**

- ❌ OpenAI, Anthropic, Google veya herhangi bir bulut AI servisi KULLANILMAYACAK
- ❌ Hiçbir dış API çağrısı yapılmayacak (telemetri, analytics, CDN dahil)
- ✅ Tüm LLM, Embedding, Vektör DB ve uygulama bileşenleri **on-premise / iç ağda** çalışacak
- ✅ Frontend tamamen **localhost / iç ağ** üzerinden sunulacak
- ✅ Tüm bağımlılıklar offline kurulabilir olmalı (pip wheel / vendored)
- ✅ Docker image'ları iç registry'den çekilecek

## 🎯 Proje Amacı

Google NotebookLM'e benzer, RAG (Retrieval Augmented Generation) tabanlı bir doküman asistanı uygulaması geliştiriyoruz. Podcast/ses üretimi özelliği kapsam dışıdır.

## 🏗️ Mimari

Uygulama şu katmanlardan oluşur:

1. **Doküman İşleme** — PDF, DOCX, PPTX, TXT, MD, CSV, HTML parse + chunking
2. **Embedding & Vektör DB** — Qwen3-Embedding (dense, 4096 dim) + BM25 (sparse, lokal) → Qdrant (hybrid search)
3. **RAG Motoru** — Hybrid retrieval (dense + sparse) + grounded LLM generation + citations
4. **Otomatik İçerik Üretimi** — Özet, FAQ, Briefing, Study Guide, Timeline, TOC
5. **Not Yönetimi** — Manuel/AI notlar, birleştirme, RAG kapsamına dahil etme
6. **Notebook Yönetimi** — İzole notebook'lar (kaynak, not, sohbet ayrı)
7. **Chat** — Bağlamsal sohbet, streaming, önerilen sorular, referanslar
8. **API** — FastAPI backend
9. **Frontend** — Streamlit (prototip) veya React (production) — tamamen lokal

## 🛠️ Teknoloji Stack

- **Backend:** Python 3.11+, FastAPI, SQLAlchemy, Pydantic
- **LLM:** Self-hosted Qwen 3.1 (OpenAI-uyumlu `/v1/chat/completions` endpoint)
- **Dense Embedding:** Self-hosted Qwen3-Embedding (4096 dim, OpenAI-uyumlu endpoint)
- **Sparse Embedding:** BM25 via `fastembed` kütüphanesi (lokal, API gerektirmez)
- **Vektör DB:** Qdrant (hybrid search: dense cosine + BM25 IDF sparse)
- **DB:** SQLite (dev), PostgreSQL (prod)
- **HTTP Client:** `requests` (LLM), `httpx` (Embedding — async desteği için)
- **Frontend:** Streamlit (prototip), React (production)

> ⚠️ **LangChain KULLANILMAYACAK** — Tüm LLM/Embedding çağrıları doğrudan HTTP ile yapılacak (gereksiz bağımlılık yok).

## 🤖 LLM Servisi — Referans Kod

Self-hosted Qwen 3.1 modeli, OpenAI-uyumlu API üzerinden çağrılır:

```python
import requests
import json

class LLMService:
    def __init__(self, base_url: str, model: str = "default"):
        self.base_url = base_url  # İç ağ URL'si
        self.model = model

    def generate_response(self, query: str, context: str) -> str:
        prompt = """
        Sadece verilen metinlerdeki bilgileri kullanarak cevap ver.
        Yalnızca sorulan soruya cevap ver ve açıklama yapma.
        Alıntı yaptığın metinleri gereksiz yere gösterme.
        """
        url = f"{self.base_url}/v1/chat/completions"
        data = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Metin: {context}. Soru: {query}. Cevap:"}
            ],
            "chat_template_kwargs": {
                "enable_thinking": False,
                "temperature": 0.1
            }
        }
        response = requests.post(url, json=data)
        response.raise_for_status()
        return json.loads(response.text)["choices"][0]["message"]["content"]
```

**Konfigürasyon:**
- URL: İç ağ endpoint (örn: `https://api-qwen-31-infer-....apps.datascience.prod2.deniz.denizbank.com`)
- Model: `"default"`
- Temperature: `0.1`
- `enable_thinking: False`

## 🔢 Embedding Servisi — Referans Kod

### Dense Embedding (Qwen3-Embedding — self-hosted API)

```python
import httpx

EMBEDDING_URL = "https://..."  # İç ağ embedding endpoint
EMBEDDING_API_KEY = "..."      # Bearer token

def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Batch dense embedding — Qwen3-Embedding, 4096 boyutlu vektör üretir."""
    response = httpx.post(
        url=EMBEDDING_URL,
        json={"model": "qwen3-embedding", "input": texts},
        headers={"Authorization": f"Bearer {EMBEDDING_API_KEY}"},
        timeout=120.0,
    )
    response.raise_for_status()
    data = response.json()["data"]
    return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]
```

### Sparse Embedding (BM25 — lokal, fastembed)

```python
from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector

bm25_model = SparseTextEmbedding(model_name="Qdrant/bm25")

def get_bm25_sparse_batch(texts: list[str]) -> list[SparseVector]:
    """Lokal BM25 sparse embedding — API gerektirmez."""
    embeddings = list(bm25_model.embed(texts))
    return [
        SparseVector(
            indices=emb.indices.tolist(),
            values=emb.values.tolist(),
        )
        for emb in embeddings
    ]
```

## 📦 Qdrant Vektör DB — Referans Kod

### Collection Yapısı (Hybrid: Dense + Sparse)

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, SparseVectorParams, Distance, Modifier,
    PointStruct, SparseVector,
)
from uuid import uuid5, NAMESPACE_URL

DENSE_VECTOR_SIZE = 4096  # Qwen3-Embedding output boyutu
BATCH_SIZE = 100

client = QdrantClient(url=QDRANT_URL, port=6333, api_key=QDRANT_API_KEY)

def ensure_collection(collection_name: str, recreate: bool = False):
    """Dense (cosine) + Sparse (BM25 IDF) hybrid collection oluştur."""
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
    else:
        try:
            client.create_collection(**config_kwargs)
        except Exception as e:
            if "already exists" not in str(e).lower():
                raise

def make_point_id(doc_path: str, chunk_idx: int) -> str:
    """Deterministic UUID — aynı doküman+chunk her zaman aynı ID'yi üretir."""
    return str(uuid5(NAMESPACE_URL, f"{doc_path}:{chunk_idx}"))
```

### Upsert Örneği

```python
points = []
for i, (chunk, dense_vec, sparse_vec) in enumerate(
    zip(batch_chunks, dense_embeddings, sparse_embeddings)
):
    points.append(PointStruct(
        id=make_point_id(doc_path, batch_start + i),
        vector={"dense": dense_vec, "bm25": sparse_vec},
        payload={
            "text": chunk.text,
            "source_id": source_id,
            "source_name": filename,
            "chunk_idx": batch_start + i,
            "page_number": chunk.metadata.get("page_number"),
            "content_type": chunk.metadata.get("content_type", ""),
        },
    ))
client.upsert(collection_name=collection_name, points=points)
```

### Hybrid Search Örneği

```python
from qdrant_client.models import Prefetch, FusionQuery, Fusion

def hybrid_search(collection_name: str, query_text: str, top_k: int = 5,
                  source_filter: list[str] | None = None):
    """Dense + BM25 hybrid search with optional source filtering."""
    dense_vec = get_embeddings_batch([query_text])[0]
    sparse_vec = get_bm25_sparse_batch([query_text])[0]

    filter_condition = None
    if source_filter:
        from qdrant_client.models import Filter, FieldCondition, MatchAny
        filter_condition = Filter(must=[
            FieldCondition(key="source_id", match=MatchAny(any=source_filter))
        ])

    results = client.query_points(
        collection_name=collection_name,
        prefetch=[
            Prefetch(query=dense_vec, using="dense", limit=top_k * 2, filter=filter_condition),
            Prefetch(query=sparse_vec, using="bm25", limit=top_k * 2, filter=filter_condition),
        ],
        query=FusionQuery(fusion=Fusion.RRF),  # Reciprocal Rank Fusion
        limit=top_k,
    )
    return results
```

## 📂 Proje Yapısı

```
notebooklm-clone/
├── app/
│   ├── main.py                  # FastAPI entrypoint
│   ├── config.py                # Konfigürasyon yönetimi (.env tabanlı)
│   ├── models/
│   │   ├── notebook.py
│   │   ├── source.py
│   │   ├── note.py
│   │   └── chat.py
│   ├── routers/
│   │   ├── notebooks.py
│   │   ├── sources.py
│   │   ├── chat.py
│   │   ├── notes.py
│   │   └── generate.py
│   ├── services/
│   │   ├── document_processor.py # Doküman parse + chunking
│   │   ├── embedding_service.py  # Qwen3-Embedding (dense) + BM25 (sparse)
│   │   ├── vector_store.py       # Qdrant client + hybrid search
│   │   ├── rag_engine.py         # RAG pipeline (retrieve + generate)
│   │   ├── llm_service.py        # Qwen 3.1 self-hosted LLM
│   │   ├── citation_service.py   # Alıntı/referans yönetimi
│   │   └── content_generator.py  # Otomatik içerik üretimi
│   └── utils/
│       ├── parsers.py            # Dosya parser'ları
│       └── prompts.py            # Prompt şablonları
├── frontend/
│   └── streamlit_app.py          # Streamlit UI (lokal)
├── data/
│   └── uploads/                  # Yüklenen dosyalar
├── config.yaml
├── .env                          # Tüm URL ve key'ler burada
├── requirements.txt
├── Dockerfile
├── docker-compose.yaml           # app + qdrant
└── README.md
```

## ⚙️ Konfigürasyon

Tüm ayarlar `.env` dosyasından okunur (hassas bilgiler repo'ya commit'lenmez):

```env
# LLM — Self-hosted Qwen 3.1
LLM_BASE_URL=https://api-qwen-31-infer-....apps.datascience.prod2.deniz.denizbank.com
LLM_MODEL=default
LLM_TEMPERATURE=0.1
LLM_MAX_TOKENS=4096
LLM_ENABLE_THINKING=false

# Embedding — Self-hosted Qwen3-Embedding
EMBEDDING_URL=https://...embedding-endpoint.../v1/embeddings
EMBEDDING_API_KEY=your-internal-bearer-token
EMBEDDING_MODEL=qwen3-embedding
EMBEDDING_DIMENSION=4096

# Qdrant — İç ağ
QDRANT_URL=https://qdrant-internal.apps.datascience.prod2.deniz.denizbank.com
QDRANT_PORT=6333
QDRANT_API_KEY=your-qdrant-api-key

# Uygulama
DATABASE_URL=sqlite:///./data/app.db
MAX_SOURCES_PER_NOTEBOOK=50
MAX_FILE_SIZE_MB=50
CHAT_HISTORY_LENGTH=10
RETRIEVAL_TOP_K=5
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
BATCH_SIZE=100
```

## 📏 Kodlama Kuralları

- Her dosyada Türkçe açıklayıcı yorumlar yaz
- Type hint kullan (Python typing)
- Pydantic modelleri kullan (request/response validation)
- Her servis için hata yönetimi (try/except) ve loglama ekle
- `.env` üzerinden konfigürasyon yönetimi (`python-dotenv`)
- Async endpoint'ler kullan (FastAPI async def)
- Her endpoint için docstring yaz (Swagger otomatik döküman için)
- **Hiçbir dış/bulut servise çağrı yapma** — tüm çağrılar iç ağa
- LLM/Embedding çağrıları doğrudan HTTP ile (LangChain KULLANMA)
- Frontend'de CDN bağlantısı KULLANMA, tüm asset'ler lokal

## 🔑 Kritik Tasarım Kararları

1. **Tamamen On-Premise:** Hiçbir veri bankadan dışarı çıkmaz
2. **Hybrid Search:** Dense (Qwen3-Embedding cosine) + Sparse (BM25 IDF) → RRF fusion
3. **Grounding:** LLM SADECE sağlanan chunk'lara dayalı yanıt verir, bilgi yoksa açıkça belirtir
4. **Citations:** Her yanıtta [1], [2] formatında referanslar + sonunda kaynak listesi
5. **Kaynak Filtreleme:** Kullanıcı hangi kaynakları dahil edeceğini seçebilir (Qdrant metadata filtering)
6. **Notebook İzolasyonu:** Her notebook Qdrant'ta kendi collection'ına sahip
7. **Notlar RAG'a Dahil:** Notlar isteğe bağlı olarak RAG kapsamına alınabilir
8. **Deterministic ID:** `uuid5(NAMESPACE_URL, doc_path:chunk_idx)` ile tekrarlanabilir upsert

## 🧪 Test

- `pytest` kullan
- Her servis için unit test yaz
- API endpoint'leri için integration test yaz
- Test dosyaları `tests/` klasöründe, kaynak dosyayla aynı isimde `test_` prefix ile

## 🚀 Geliştirme Öncelik Sırası

1. Doküman İşleme (parsers + chunking)
2. Embedding Servisi (Qwen3-Embedding dense + BM25 sparse)
3. Qdrant Vektör DB (collection yönetimi + hybrid search)
4. RAG Motoru (retrieval + LLM generation + citations)
5. API Katmanı (FastAPI endpoints)
6. Chat (streaming + context)
7. Otomatik İçerik Üretimi
8. Not Yönetimi
9. Frontend (Streamlit — tamamen lokal)
