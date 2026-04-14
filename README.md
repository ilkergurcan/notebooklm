# NotebookLM — RAG Tabanlı Doküman Asistanı

On-premise çalışan, Google NotebookLM benzeri RAG (Retrieval Augmented Generation) tabanlı doküman analiz ve sohbet uygulaması.

> **Bu uygulama tamamen iç ağda çalışır. Hiçbir veri dışarıya çıkmaz.**

## Özellikler

- **Doküman İşleme:** PDF, DOCX, PPTX, TXT, Markdown, CSV, HTML desteği
- **Hybrid Search:** Dense (Qwen3-Embedding, 4096 dim) + Sparse (BM25) → RRF Fusion
- **RAG Sohbet:** Kaynaklara dayalı, referanslı yanıtlar
- **Otomatik İçerik Üretimi:** Özet, FAQ, Brifing, Çalışma Rehberi, Zaman Çizelgesi, İçindekiler
- **Not Yönetimi:** Manuel/AI notlar, birleştirme, RAG kapsamına dahil etme
- **Notebook İzolasyonu:** Her notebook kendi Qdrant collection'ına sahip
- **Grounding:** LLM sadece sağlanan kaynaklara dayanarak yanıt verir

## Teknoloji Stack

| Bileşen | Teknoloji |
|---------|-----------|
| Backend | Python 3.11+, FastAPI, SQLAlchemy |
| LLM | Self-hosted Qwen 3.1 (OpenAI-uyumlu API) |
| Dense Embedding | Self-hosted Qwen3-Embedding (4096 dim) |
| Sparse Embedding | BM25 via fastembed (lokal) |
| Vektör DB | Qdrant (hybrid search) |
| Veritabanı | SQLite (dev) / PostgreSQL (prod) |
| Frontend | Streamlit |

## Kurulum

### 1. Gereksinimler

- Python 3.11+
- Docker & Docker Compose (opsiyonel)
- Qdrant sunucusu (Docker veya iç ağ)
- Qwen 3.1 LLM endpoint (iç ağ)
- Qwen3-Embedding endpoint (iç ağ)

### 2. Konfigürasyon

```bash
# .env dosyası oluştur
cp .env.example .env

# .env dosyasını düzenle — iç ağ URL ve key'leri gir
```

### 3a. Docker ile Çalıştırma (Önerilen)

```bash
# Tüm servisleri başlat (app + qdrant)
docker-compose up -d

# Backend: http://localhost:8000
# Frontend: http://localhost:8501
# Qdrant: http://localhost:6333
```

### 3b. Manuel Kurulum

```bash
# Sanal ortam oluştur
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Bağımlılıkları kur
pip install -r requirements.txt

# Qdrant başlat (Docker ile)
docker run -d -p 6333:6333 qdrant/qdrant

# Backend başlat
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Frontend başlat (ayrı terminalde)
streamlit run frontend/streamlit_app.py
```

## API Endpoint'leri

| Method | Endpoint | Açıklama |
|--------|----------|----------|
| POST | `/api/notebooks` | Yeni notebook oluştur |
| GET | `/api/notebooks` | Notebook'ları listele |
| GET | `/api/notebooks/{id}` | Notebook detayı |
| DELETE | `/api/notebooks/{id}` | Notebook sil |
| POST | `/api/notebooks/{id}/sources` | Dosya yükle |
| GET | `/api/notebooks/{id}/sources` | Kaynakları listele |
| DELETE | `/api/notebooks/{id}/sources/{sid}` | Kaynak sil |
| PATCH | `/api/notebooks/{id}/sources/{sid}/toggle` | Kaynak RAG toggle |
| POST | `/api/notebooks/{id}/chat` | Sohbet mesajı gönder |
| GET | `/api/notebooks/{id}/chat/history` | Sohbet geçmişi |
| POST | `/api/notebooks/{id}/generate/{type}` | Otomatik içerik üret |
| POST | `/api/notebooks/{id}/notes` | Not oluştur |
| GET | `/api/notebooks/{id}/notes` | Notları listele |
| PUT | `/api/notebooks/{id}/notes/{nid}` | Not güncelle |
| DELETE | `/api/notebooks/{id}/notes/{nid}` | Not sil |
| POST | `/api/notebooks/{id}/notes/merge` | Notları birleştir |

## Proje Yapısı

```
notebookLM/
├── app/
│   ├── main.py                  # FastAPI entrypoint
│   ├── config.py                # Konfigürasyon (.env tabanlı)
│   ├── models/
│   │   ├── database.py          # DB bağlantı yönetimi
│   │   ├── notebook.py          # Notebook modeli
│   │   ├── source.py            # Kaynak modeli
│   │   ├── note.py              # Not modeli
│   │   └── chat.py              # Sohbet mesajı modeli
│   ├── routers/
│   │   ├── notebooks.py         # Notebook CRUD API
│   │   ├── sources.py           # Kaynak yönetimi API
│   │   ├── chat.py              # Sohbet API
│   │   ├── notes.py             # Not yönetimi API
│   │   └── generate.py          # Otomatik üretim API
│   ├── services/
│   │   ├── document_processor.py # Parse + chunking
│   │   ├── embedding_service.py  # Dense + Sparse embedding
│   │   ├── vector_store.py       # Qdrant hybrid search
│   │   ├── llm_service.py        # Qwen 3.1 LLM
│   │   ├── rag_engine.py         # RAG pipeline
│   │   ├── citation_service.py   # Referans yönetimi
│   │   └── content_generator.py  # Otomatik içerik üretimi
│   └── utils/
│       ├── parsers.py            # Dosya parser'ları
│       ├── text_splitter.py      # Recursive text splitter
│       └── prompts.py            # Prompt şablonları
├── frontend/
│   └── streamlit_app.py          # Streamlit UI
├── data/uploads/                 # Yüklenen dosyalar
├── .env.example                  # Konfigürasyon şablonu
├── requirements.txt              # Python bağımlılıkları
├── Dockerfile
├── docker-compose.yaml
└── README.md
```

## Güvenlik

- Tüm bileşenler on-premise çalışır
- Hiçbir dış API çağrısı yapılmaz
- LangChain kullanılmaz — doğrudan HTTP çağrıları
- Frontend'de CDN veya dış kaynak yoktur
- Hassas bilgiler .env dosyasında saklanır (repo'ya commit'lenmez)
