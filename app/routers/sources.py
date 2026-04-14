"""
Kaynak (Source) API — dosya yükleme, listeleme, silme ve RAG toggle.
Yüklenen dosyalar parse edilip chunk'lanır, Qdrant'a yazılır.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from datetime import datetime

from app.models.database import get_db
from app.models.notebook import Notebook
from app.models.source import Source
from app.config import settings
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import upsert_chunks, delete_source_from_collection, ensure_collection

logger = logging.getLogger(__name__)
router = APIRouter()
doc_processor = DocumentProcessor()


# --- Pydantic Şemaları ---

class SourceResponse(BaseModel):
    """Kaynak yanıt şeması."""
    id: str
    notebook_id: str
    filename: str
    file_type: str
    file_size: int
    chunk_count: int
    is_enabled: bool
    created_at: datetime


class SourceListResponse(BaseModel):
    """Kaynak listesi yanıt şeması."""
    sources: list[SourceResponse]
    total: int


# --- Endpoint'ler ---

@router.post("/{notebook_id}/sources", response_model=SourceResponse, status_code=201)
async def upload_source(
    notebook_id: str,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """
    Notebook'a dosya yükle — parse et, chunk'la ve Qdrant'a yaz.
    Desteklenen formatlar: PDF, DOCX, PPTX, TXT, MD, CSV, HTML.
    """
    # Notebook kontrolü
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    # Kaynak sayısı kontrolü
    result = await db.execute(
        select(Source).where(Source.notebook_id == notebook_id)
    )
    existing_count = len(result.scalars().all())
    if existing_count >= settings.max_sources_per_notebook:
        raise HTTPException(
            status_code=400,
            detail=f"Notebook başına maksimum {settings.max_sources_per_notebook} kaynak eklenebilir.",
        )

    # Dosyayı oku
    file_content = await file.read()

    # Dosyayı kaydet
    try:
        file_path = await doc_processor.save_uploaded_file(
            file_content=file_content,
            filename=file.filename,
            notebook_id=notebook_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # DB kaydı oluştur
    source = Source(
        notebook_id=notebook_id,
        filename=file.filename,
        file_path=file_path,
        file_type=file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else "unknown",
        file_size=len(file_content),
    )
    db.add(source)
    await db.commit()
    await db.refresh(source)

    # Parse + chunk + Qdrant'a yaz
    try:
        chunks = doc_processor.process_file(file_path, source.id, file.filename)
        if chunks:
            ensure_collection(notebook.collection_name)
            upsert_chunks(
                collection_name=notebook.collection_name,
                chunks=chunks,
                doc_path=file_path,
                source_id=source.id,
                filename=file.filename,
            )
            source.chunk_count = len(chunks)
            await db.commit()
    except Exception as e:
        logger.error(f"Dosya işleme hatası: {e}")
        # Kaynak kaydını sil, dosyayı temizle
        await db.delete(source)
        await db.commit()
        doc_processor.delete_file(file_path)
        raise HTTPException(status_code=500, detail=f"Dosya işleme hatası: {str(e)}")

    logger.info(f"Kaynak yüklendi: {file.filename} → {source.chunk_count} chunk")
    return SourceResponse(
        id=source.id,
        notebook_id=source.notebook_id,
        filename=source.filename,
        file_type=source.file_type,
        file_size=source.file_size,
        chunk_count=source.chunk_count,
        is_enabled=source.is_enabled,
        created_at=source.created_at,
    )


@router.get("/{notebook_id}/sources", response_model=SourceListResponse)
async def list_sources(
    notebook_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Notebook'a ait tüm kaynakları listele."""
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    result = await db.execute(
        select(Source)
        .where(Source.notebook_id == notebook_id)
        .order_by(Source.created_at.desc())
    )
    sources = result.scalars().all()

    items = [
        SourceResponse(
            id=s.id,
            notebook_id=s.notebook_id,
            filename=s.filename,
            file_type=s.file_type,
            file_size=s.file_size,
            chunk_count=s.chunk_count,
            is_enabled=s.is_enabled,
            created_at=s.created_at,
        )
        for s in sources
    ]

    return SourceListResponse(sources=items, total=len(items))


@router.delete("/{notebook_id}/sources/{source_id}", status_code=204)
async def delete_source(
    notebook_id: str,
    source_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Kaynağı sil — Qdrant'taki chunk'lar ve disk dosyası da silinir."""
    source = await db.execute(
        select(Source).where(Source.id == source_id, Source.notebook_id == notebook_id)
    )
    source = source.scalar_one_or_none()
    if not source:
        raise HTTPException(status_code=404, detail="Kaynak bulunamadı")

    notebook = await db.get(Notebook, notebook_id)

    # Qdrant'tan chunk'ları sil
    try:
        delete_source_from_collection(notebook.collection_name, source_id)
    except Exception as e:
        logger.error(f"Qdrant chunk silme hatası: {e}")

    # Dosyayı sil
    doc_processor.delete_file(source.file_path)

    # DB'den sil
    await db.delete(source)
    await db.commit()

    logger.info(f"Kaynak silindi: {source.filename} (source_id={source_id})")


@router.patch("/{notebook_id}/sources/{source_id}/toggle", response_model=SourceResponse)
async def toggle_source(
    notebook_id: str,
    source_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Kaynağın RAG'a dahil edilme durumunu değiştir (toggle)."""
    result = await db.execute(
        select(Source).where(Source.id == source_id, Source.notebook_id == notebook_id)
    )
    source = result.scalar_one_or_none()
    if not source:
        raise HTTPException(status_code=404, detail="Kaynak bulunamadı")

    source.is_enabled = not source.is_enabled
    await db.commit()
    await db.refresh(source)

    status = "aktif" if source.is_enabled else "devre dışı"
    logger.info(f"Kaynak {status}: {source.filename}")

    return SourceResponse(
        id=source.id,
        notebook_id=source.notebook_id,
        filename=source.filename,
        file_type=source.file_type,
        file_size=source.file_size,
        chunk_count=source.chunk_count,
        is_enabled=source.is_enabled,
        created_at=source.created_at,
    )
