# NotebookLM Benzeri RAG Tabanlı Doküman Asistanı — LLM Prompt

> Bu prompt'u bir LLM'e vererek uygulamanın kodunu ürettirebilirsiniz.
> Podcast/ses üretimi özelliği kapsam dışıdır.
> ⚠️ Bu proje tamamen ON-PREMISE çalışacak — bulut AI servisi KULLANILMAYACAK.

---

Sen deneyimli bir full-stack AI mühendisisin. Bana Google NotebookLM'e benzer, RAG (Retrieval Augmented Generation) tabanlı bir doküman asistanı uygulaması geliştirmeni istiyorum. Podcast/ses üretimi özelliği HARİÇ, aşağıdaki tüm modülleri içermelidir. Uygulama Python tabanlı olacak.

---

## 🔒 GÜVENLİK KISITLAMALARI (KRİTİK — HER MODÜLDE UYULMALI)

Bu uygulama bir **bankanın iç ağında** çalışacak. Aşağıdaki kurallar mutlak:

1. **Hiçbir dış API çağrısı yapılmayacak.** OpenAI, Anthropic, Google, Hugging Face Hub veya başka bulut servisi KULLANMA.
2. **LLM:** Bankanın kendi sunucusunda çalışan **Qwen 3.1** modeli kullanılacak (detaylar aşağıda).
3. **Embedding:** Bankanın kendi sunucusunda çalışan **Qwen3-Embedding** modeli kullanılacak (detaylar aşağıda).
4. **Vektör DB:** Bankanın iç ağında çalışan **Qdrant** kullanılacak (detaylar aşağıda).
5. **Frontend:** Tamamen lokal sunulacak. CDN, Google Fonts, veya dış kaynak KULLANMA. Tüm CSS/JS/font'lar lokal olacak.
6. **Bağımlılıklar:** LangChain KULLANMA. Tüm LLM/Embedding çağrıları doğrudan HTTP ile yapılacak.
7. **Telemetri/Analytics:** Dışarıya veri gönderen hiçbir kütüphane veya kod eklenmeyecek.

---

## 🏗️ MİMARİ GENEL BAKIŞ

Uygulama şu ana katmanlardan oluşmalı:

1. **Doküman İşleme Katmanı (Document Ingestion Pipeline)**
2. **Embedding & Vektör Veritabanı Katmanı (Qwen3-Embedding + BM25 → Qdrant)**
3. **RAG Motor Katmanı (Hybrid Retrieval + Qwen 3.1 Generation)**
4. **Not Yönetim Katmanı (Notes Management)**
5. **API Katmanı (FastAPI Backend)**
6. **Kullanıcı Arayüzü (Streamlit — Lokal Frontend)**

---

## 📦 MODÜL 1: Doküman İşleme (Document Ingestion)

### Gereksinimler:

- Desteklenen formatlar: **PDF, DOCX, PPTX, TXT, Markdown, CSV, HTML**
- Her doküman yüklendiğinde:
  - Metin çıkarımı (extraction) yapılmalı
  - Doküman **chunk**'lara bölünmeli (recursive character text splitter, chunk_size=1000, chunk_overlap=200)
  - Her chunk'a **metadata** eklenmeli: `{source_id, source_name, chunk_index, page_number, total_pages}`
  - Chunk'lar hem dense hem sparse embedding'e dönüştürülüp Qdrant'a yazılmalı
- Notebook başına **en fazla 50 kaynak** desteklenmeli
- Her kaynak için bir `source_id` (UUID) üretilmeli
- Kaynak ekleme, silme ve listeleme API'leri olmalı

### Kullanılacak Kütüphaneler:

- `pdfplumber` (PDF)
- `python-docx` (DOCX)
- `python-pptx` (PPTX)
- `BeautifulSoup4` (HTML)
- Chunking için kendi basit `RecursiveCharacterTextSplitter` implementasyonunu yaz (LangChain bağımlılığı OLMASIN)

---

## 📦 MODÜL 2: Embedding Servisi

### ⚡ MEVCUT KOD — AYNEN KULLAN

İki tür embedding kullanılacak (hybrid search için):

### 2A. Dense Embedding — Self-hosted Qwen3-Embedding API

```python
import httpx

def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Qwen3-Embedding modeli — 4096 boyutlu dense vektör üretir.
    Self-hosted, OpenAI-uyumlu endpoint.
    """
    response = httpx.post(
        url=EMBEDDING_URL,              # .env'den okunacak
        json={"model": "qwen3-embedding", "input": texts},
        headers={"Authorization": f"Bearer {EMBEDDING_API_KEY}"},
        timeout=120.0,
    )
    response.raise_for_status()
    data = response.json()["data"]
    return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]
```

**Parametreler:**
- Model: `qwen3-embedding`
- Output boyutu: **4096** float
- Auth: Bearer token
- Batch desteği var (birden fazla text tek request'te)
- Timeout: 120 saniye

### 2B. Sparse Embedding — BM25 (Lokal, API gerektirmez)

```python
from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector

bm25_model = SparseTextEmbedding(model_name="Qdrant/bm25")

def get_bm25_sparse_batch(texts: list[str]) -> list[SparseVector]:
    """BM25 sparse embedding — tamamen lokal, fastembed ile."""
    embeddings = list(bm25_model.embed(texts))
    return [
        SparseVector(
            indices=emb.indices.tolist(),
            values=emb.values.tolist(),
        )
        for emb in embeddings
    ]
```

**Parametreler:**
- Model: `Qdrant/bm25` (fastembed kütüphanesi ile lokal çalışır)
- Dışarıya API çağrısı YAPMAZ
- `bm25_model` uygulama başlangıcında bir kez yüklenir (singleton)

---

## 📦 MODÜL 3: Qdrant Vektör Veritabanı

### ⚡ MEVCUT KOD — AYNEN KULLAN

### 3A. Collection Oluşturma (Hybrid Schema)

Her notebook için ayrı bir Qdrant collection oluşturulmalı. Collection şeması:

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, SparseVectorParams, Distance, Modifier,
    PointStruct, SparseVector,
)
from uuid import uuid5, NAMESPACE_URL

DENSE_VECTOR_SIZE = 4096   # Qwen3-Embedding output boyutu
BATCH_SIZE = 100

client = QdrantClient(url=QDRANT_URL, port=6333, api_key=QDRANT_API_KEY)

def ensure_collection(collection_name: str, recreate: bool = False):
    """Dense (cosine) + Sparse (BM25 IDF) hybrid collection."""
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
```

### 3B. Deterministic Point ID

```python
def make_point_id(doc_path: str, chunk_idx: int) -> str:
    """Aynı doküman+chunk için her zaman aynı UUID üretir — güvenli upsert."""
    return str(uuid5(NAMESPACE_URL, f"{doc_path}:{chunk_idx}"))
```

### 3C. Upsert (Dense + Sparse birlikte)

```python
def upsert_chunks(collection_name, chunks, doc_path, source_id, filename):
    texts = [c.text for c in chunks]
    for batch_start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[batch_start:batch_start + BATCH_SIZE]
        batch_chunks = chunks[batch_start:batch_start + BATCH_SIZE]

        dense_embeddings = get_embeddings_batch(batch_texts)
        sparse_embeddings = get_bm25_sparse_batch(batch_texts)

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
```

### 3D. Hybrid Search (Dense + BM25 → RRF Fusion)

```python
from qdrant_client.models import Prefetch, FusionQuery, Fusion, Filter, FieldCondition, MatchAny

def hybrid_search(collection_name: str, query_text: str, top_k: int = 5,
                  source_ids: list[str] | None = None):
    """
    Hybrid search: Dense (semantic) + Sparse (BM25 keyword) → Reciprocal Rank Fusion.
    source_ids ile kaynak bazlı filtreleme yapılabilir.
    """
    dense_vec = get_embeddings_batch([query_text])[0]
    sparse_vec = get_bm25_sparse_batch([query_text])[0]

    filter_condition = None
    if source_ids:
        filter_condition = Filter(must=[
            FieldCondition(key="source_id", match=MatchAny(any=source_ids))
        ])

    results = client.query_points(
        collection_name=collection_name,
        prefetch=[
            Prefetch(query=dense_vec, using="dense", limit=top_k * 2, filter=filter_condition),
            Prefetch(query=sparse_vec, using="bm25", limit=top_k * 2, filter=filter_condition),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
    )
    return results
```

### 3E. Kaynak Silme (source_id bazlı)

```python
from qdrant_client.models import Filter, FieldCondition, MatchValue

def delete_source_from_collection(collection_name: str, source_id: str):
    """Bir kaynağa ait tüm chunk'ları Qdrant'tan sil."""
    client.delete(
        collection_name=collection_name,
        points_selector=Filter(must=[
            FieldCondition(key="source_id", match=MatchValue(value=source_id))
        ]),
    )
```

---

## 📦 MODÜL 4: LLM Servisi (Qwen 3.1 — Self-hosted)

### ⚡ MEVCUT KOD — AYNEN KULLAN

```python
import requests
import json

class LLMService:
    def __init__(self, base_url: str, model: str = "default"):
        self.url = f"{base_url}/v1/chat/completions"
        self.model = model

    def generate_response(self, query: str, context: str,
                          system_prompt: str | None = None) -> str:
        if system_prompt is None:
            system_prompt = """
            Sadece verilen metinlerdeki bilgileri kullanarak cevap ver.
            Yalnızca sorulan soruya cevap ver ve açıklama yapma.
            Alıntı yaptığın metinleri gereksiz yere gösterme.
            """
        data = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Metin: {context}. Soru: {query}. Cevap:"}
            ],
            "chat_template_kwargs": {
                "enable_thinking": False,
                "temperature": 0.1
            }
        }
        response = requests.post(self.url, json=data)
        response.raise_for_status()
        return json.loads(response.text)["choices"][0]["message"]["content"]
```

**Parametreler:**
- Endpoint: `/v1/chat/completions` (OpenAI-uyumlu)
- Model: `"default"`
- `enable_thinking: False` — reasoning modunu kapat
- `temperature: 0.1` — düşük sıcaklık, tutarlı yanıtlar
- SDK bağımlılığı YOK — sade `requests.post`

---

## 📦 MODÜL 5: RAG Motoru (Retrieval + Generation)

### Akış:

1. Kullanıcı sorusu gelir
2. `hybrid_search()` ile Qdrant'tan top-k chunk getirilir (dense + BM25)
3. Getirilen chunk'lar numaralandırılarak context string'e dönüştürülür
4. Context + soru `LLMService.generate_response()` ile Qwen 3.1'e gönderilir
5. LLM yanıtı parse edilir → citations çıkarılır → kullanıcıya döndürülür

### Alıntı/Referans Sistemi (Citations):

- LLM'in system prompt'unda referans formatı belirtilir
- Her chunk'a `[1]`, `[2]` numarası verilir
- Yanıt sonunda referans listesi: `[1] kaynak_adı, sayfa X`
- Referansa tıklandığında orijinal chunk gösterilir

### RAG System Prompt:

```
Sen bir araştırma asistanısın. Aşağıda kullanıcının yüklediği kaynaklardan
alınan ilgili bölümler verilmiştir. SADECE bu kaynaklara dayanarak yanıt ver.
Kaynaklarda bulunmayan bilgileri uydurma.

Her iddia veya bilgi parçası için kaynak referansını [1], [2] formatında belirt.
Yanıtın sonunda referansların tam listesini ver.

Eğer sorunun cevabı kaynaklarda yoksa, "Bu konuda kaynaklarınızda bilgi bulamadım" de.

KAYNAKLAR:
[1] {kaynak_adı_1, sayfa X}: {chunk_text_1}
[2] {kaynak_adı_2, sayfa Y}: {chunk_text_2}
...
```

### Grounding Kuralı:

LLM, SADECE sağlanan chunk'lardaki bilgilere dayanarak yanıt vermeli. Bilgi bulunamazsa açıkça belirtmeli. **Hallucination kabul edilemez.**

---

## 📦 MODÜL 6: Otomatik İçerik Üretimi

Kullanıcı, yüklenen kaynaklar üzerinden tek tıkla aşağıdaki çıktıları üretebilmeli:

| Özellik | Açıklama | Prompt Stratejisi |
|---|---|---|
| **Özet (Summary)** | Tüm kaynakların veya seçili kaynakların kısa özeti | Tüm chunk'lardan ana fikirleri çıkar, 500 kelimelik özet yaz |
| **Briefing Document** | Resmi brifing formatında doküman | Başlıklı, madde madde, yönetici özeti içeren format |
| **SSS (FAQ)** | Kaynaklardan 10-15 soru-cevap çıkarımı | Kaynaklardaki en önemli konuları soru-cevap formatına dönüştür |
| **Çalışma Rehberi** | Eğitim amaçlı rehber | Konu başlıkları, tanımlar, örnekler, alıştırma soruları |
| **Zaman Çizelgesi** | Kronolojik olay sıralaması | Tarih içeren bilgileri kronolojik sıraya koy |
| **İçindekiler Tablosu** | Yapısal içerik haritası | Tüm kaynakların ana başlık ve alt başlıklarını listele |

Her üretim `LLMService` üzerinden yapılır. Her üretim sonucunda referanslar gösterilmeli. Üretilen içerikler "not" olarak kaydedilebilmeli.

---

## 📦 MODÜL 7: Not Yönetimi (Notes)

### Gereksinimler:

- Kullanıcı **manuel not** oluşturabilmeli (başlık + içerik)
- AI yanıtları **tek tıkla nota dönüştürülebilmeli**
- Otomatik içerik üretim sonuçları (özet, FAQ vb.) nota kaydedilebilmeli
- Notlar **düzenlenebilir, silinebilir, birleştirilebilir** olmalı
- Notlar da isteğe bağlı olarak **RAG kapsamına dahil edilebilmeli** (chunk'lanıp Qdrant'a yazılır)
- Not veritabanı: SQLite (dev) / PostgreSQL (prod)
- Not modeli:
  ```json
  {
    "note_id": "uuid",
    "notebook_id": "uuid",
    "title": "...",
    "content": "...",
    "created_at": "timestamp",
    "updated_at": "timestamp",
    "is_ai_generated": true,
    "included_in_rag": false
  }
  ```

---

## 📦 MODÜL 8: Notebook Yönetimi

- Kullanıcı birden fazla **notebook** oluşturabilmeli
- Her notebook izole: kendi Qdrant collection'ı, notları ve sohbet geçmişi
- Notebook modeli:
  ```json
  {
    "notebook_id": "uuid",
    "name": "...",
    "created_at": "timestamp",
    "updated_at": "timestamp",
    "owner_id": "user_id"
  }
  ```
- Notebook CRUD (Create, Read, Update, Delete) API'leri
- Notebook silindiğinde ilgili Qdrant collection'ı da silinmeli

---

## 📦 MODÜL 9: Sohbet Arayüzü (Chat)

### Gereksinimler:

- Sohbet geçmişi saklanmalı (her notebook için ayrı)
- **Bağlamsal sohbet:** Önceki mesajlar bağlam olarak dahil edilmeli (son N mesaj)
- Kullanıcı mesajı gönderdiğinde:
  1. Mesaj + son bağlam ile `hybrid_search()` yapılır
  2. Getirilen chunk'lar + sohbet geçmişi + system prompt Qwen 3.1'e gönderilir
  3. Yanıt + referanslar kullanıcıya gösterilir
- **Önerilen sorular:** Her yanıttan sonra 3 adet takip sorusu önerilmeli
- **Streaming:** LLM yanıtları token token (streaming) gösterilmeli (opsiyonel, ilk versiyonda olmasa da olur)
- Sohbet modeli:
  ```json
  {
    "message_id": "uuid",
    "notebook_id": "uuid",
    "role": "user | assistant",
    "content": "...",
    "citations": [],
    "timestamp": "..."
  }
  ```

---

## 📦 MODÜL 10: API Katmanı (Backend)

### Teknoloji: **FastAPI**

### Endpoint'ler:

```
# Notebook
POST   /api/notebooks
GET    /api/notebooks
GET    /api/notebooks/{id}
DELETE /api/notebooks/{id}

# Kaynaklar (Sources)
POST   /api/notebooks/{id}/sources          (dosya yükleme)
GET    /api/notebooks/{id}/sources
DELETE /api/notebooks/{id}/sources/{source_id}
PATCH  /api/notebooks/{id}/sources/{source_id}/toggle  (RAG'a dahil et/çıkar)

# Sohbet
POST   /api/notebooks/{id}/chat             (streaming response)
GET    /api/notebooks/{id}/chat/history

# Otomatik Üretim
POST   /api/notebooks/{id}/generate/{type}  (summary|faq|briefing|study_guide|timeline|toc)

# Notlar
POST   /api/notebooks/{id}/notes
GET    /api/notebooks/{id}/notes
PUT    /api/notebooks/{id}/notes/{note_id}
DELETE /api/notebooks/{id}/notes/{note_id}
POST   /api/notebooks/{id}/notes/merge      (birden fazla notu birleştir)
```

---

## 📦 MODÜL 11: Kullanıcı Arayüzü (Frontend — Lokal)

### Teknoloji: **Streamlit** (hızlı prototip) veya **React** (production)

> ⚠️ Tüm CSS, JS, font dosyaları **lokal** olmalı. CDN kullanma. Google Fonts kullanma.

### Sayfa Yapısı:

```
┌──────────────────────────────────────────────────────┐
│  📚 Notebook Seçici (Sol Üst)                        │
├────────────┬───────────────────────┬─────────────────┤
│            │                       │                 │
│  KAYNAKLAR │     SOHBET ALANI      │    NOTLAR       │
│  (Sol)     │     (Orta)            │    (Sağ)        │
│            │                       │                 │
│ ☑ PDF 1   │  🤖 AI: Yanıt [1][2] │  📝 Not 1      │
│ ☑ PDF 2   │                       │  📝 Not 2      │
│ ☐ DOC 1   │  Önerilen sorular:    │                 │
│            │  • Soru 1?            │  [+ Yeni Not]   │
│ [+ Kaynak] │  • Soru 2?            │                 │
│            │                       │                 │
├────────────┤  ┌─────────────────┐  │                 │
│ OTOMATİK   │  │ Sorunuzu yazın… │  │                 │
│ ÜRETİM     │  └─────────────────┘  │                 │
│ • Özet     │                       │                 │
│ • FAQ      │                       │                 │
│ • Brifing  │                       │                 │
└────────────┴───────────────────────┴─────────────────┘
```

---

## ⚙️ KONFİGÜRASYON

Tüm ayarlar `.env` dosyasından okunmalı (hassas bilgiler repo'ya commit'lenmez):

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

---

## 📂 PROJE KLASÖR YAPISI

```
notebooklm-clone/
├── app/
│   ├── main.py                  # FastAPI entrypoint
│   ├── config.py                # .env'den konfigürasyon okuma (python-dotenv)
│   ├── models/
│   │   ├── notebook.py          # Notebook DB modeli (SQLAlchemy)
│   │   ├── source.py            # Source DB modeli
│   │   ├── note.py              # Note DB modeli
│   │   └── chat.py              # Chat message DB modeli
│   ├── routers/
│   │   ├── notebooks.py
│   │   ├── sources.py
│   │   ├── chat.py
│   │   ├── notes.py
│   │   └── generate.py
│   ├── services/
│   │   ├── document_processor.py # Doküman parse + chunking (LangChain KULLANMA)
│   │   ├── embedding_service.py  # Qwen3-Embedding (dense) + BM25 (sparse)
│   │   ├── vector_store.py       # Qdrant client + hybrid search + collection yönetimi
│   │   ├── rag_engine.py         # RAG pipeline (hybrid retrieve → Qwen 3.1 generate)
│   │   ├── llm_service.py        # Qwen 3.1 self-hosted LLM (requests.post)
│   │   ├── citation_service.py   # Alıntı/referans parse ve yönetimi
│   │   └── content_generator.py  # Otomatik içerik üretimi (özet, FAQ vb.)
│   └── utils/
│       ├── parsers.py            # PDF, DOCX, PPTX, HTML parser'ları
│       ├── text_splitter.py      # Kendi RecursiveCharacterTextSplitter implementasyonu
│       └── prompts.py            # Prompt şablonları
├── frontend/
│   └── streamlit_app.py          # Streamlit UI (tamamen lokal, CDN yok)
├── data/
│   └── uploads/                  # Yüklenen dosyalar
├── .env                          # Tüm URL, key ve ayarlar
├── .env.example                  # Şablon (commit'lenebilir)
├── requirements.txt
├── Dockerfile
├── docker-compose.yaml           # app + qdrant servisleri
└── README.md
```

---

## 📋 REQUIREMENTS.TXT

```
# Backend
fastapi>=0.110.0
uvicorn[standard]>=0.29.0
sqlalchemy>=2.0
pydantic>=2.0
pydantic-settings>=2.0
python-dotenv>=1.0
python-multipart>=0.0.9

# HTTP
requests>=2.31
httpx>=0.27

# Doküman İşleme
pdfplumber>=0.11
python-docx>=1.1
python-pptx>=0.6
beautifulsoup4>=4.12
openpyxl>=3.1

# Vektör DB & Embedding
qdrant-client>=1.9
fastembed>=0.3

# Frontend
streamlit>=1.35

# Geliştirme
pytest>=8.0
```

---

## 🚀 ÇIKTI BEKLENTİSİ

1. Yukarıdaki tüm modüller için **çalışır durumda Python kodu** yaz.
2. Her dosyaya **Türkçe açıklayıcı yorumlar** ekle.
3. `requirements.txt` dosyasını oluştur.
4. `docker-compose.yaml` ile tek komutla ayağa kalkabilmeli (app + qdrant).
5. `README.md` içinde kurulum ve kullanım talimatlarını yaz.
6. Hata yönetimi (try/except) ve loglama ekle.
7. Önce **Modül 1'den başla**, sırayla ilerle.
8. LLM/Embedding servislerinde yukarıdaki referans kodları **aynen** kullan, kendi wrapper yaratma.
9. **LangChain KULLANMA.** Chunking için kendi basit implementasyonunu yaz.
10. Frontend'de **dış kaynak (CDN, Google Fonts) KULLANMA.**

---

**ÖNCELİK SIRASI:** Doküman İşleme → Embedding Servisi → Qdrant Vektör DB → LLM Servisi → RAG Motoru → API → Chat → Otomatik Üretim → Not Yönetimi → Frontend
