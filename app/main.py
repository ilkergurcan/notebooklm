"""
FastAPI entrypoint — uygulama başlatma ve router kayıtları.
Tüm bileşenler iç ağda çalışır, dış servise bağlantı YOKTUR.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.models.database import init_db
from app.routers import notebooks, sources, chat, notes, generate

# Loglama ayarları
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama yaşam döngüsü — başlangıçta DB tablolarını oluştur."""
    logger.info("Veritabanı tabloları oluşturuluyor...")
    await init_db()
    logger.info("Uygulama hazır.")
    yield
    logger.info("Uygulama kapatılıyor.")


app = FastAPI(
    title="NotebookLM — RAG Tabanlı Doküman Asistanı",
    description="On-premise çalışan, RAG tabanlı doküman analiz ve sohbet uygulaması.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — sadece lokal frontend erişimi
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Router kayıtları
app.include_router(notebooks.router, prefix="/api/notebooks", tags=["Notebook'lar"])
app.include_router(sources.router, prefix="/api/notebooks", tags=["Kaynaklar"])
app.include_router(chat.router, prefix="/api/notebooks", tags=["Sohbet"])
app.include_router(notes.router, prefix="/api/notebooks", tags=["Notlar"])
app.include_router(generate.router, prefix="/api/notebooks", tags=["Otomatik Üretim"])


@app.get("/health", tags=["Sistem"])
async def health_check():
    """Sağlık kontrolü endpoint'i."""
    return {"status": "ok", "message": "Uygulama çalışıyor"}
