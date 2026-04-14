"""
Notebook CRUD API — notebook oluşturma, listeleme, detay görüntüleme ve silme.
Her notebook izole bir çalışma alanıdır (kendi Qdrant collection'ı, notları ve sohbeti).
"""

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.notebook import Notebook
from app.services.vector_store import ensure_collection, delete_collection
from app.services.document_processor import DocumentProcessor

logger = logging.getLogger(__name__)
router = APIRouter()
doc_processor = DocumentProcessor()


# --- Pydantic Şemaları ---

class NotebookCreate(BaseModel):
    """Notebook oluşturma isteği."""
    name: str


class NotebookResponse(BaseModel):
    """Notebook yanıt şeması."""
    id: str
    name: str
    created_at: datetime
    updated_at: datetime
    source_count: int = 0
    note_count: int = 0


class NotebookListResponse(BaseModel):
    """Notebook listesi yanıt şeması."""
    notebooks: list[NotebookResponse]
    total: int


# --- Endpoint'ler ---

@router.post("", response_model=NotebookResponse, status_code=201)
async def create_notebook(
    data: NotebookCreate,
    db: AsyncSession = Depends(get_db),
):
    """Yeni notebook oluştur ve Qdrant collection'ını hazırla."""
    notebook = Notebook(name=data.name)
    db.add(notebook)
    await db.commit()
    await db.refresh(notebook)

    # Qdrant collection oluştur
    try:
        ensure_collection(notebook.collection_name)
    except Exception as e:
        logger.error(f"Qdrant collection oluşturma hatası: {e}")
        # DB kaydını geri al
        await db.delete(notebook)
        await db.commit()
        raise HTTPException(status_code=500, detail="Vektör veritabanı hatası")

    logger.info(f"Notebook oluşturuldu: {notebook.id} - {notebook.name}")
    return NotebookResponse(
        id=notebook.id,
        name=notebook.name,
        created_at=notebook.created_at,
        updated_at=notebook.updated_at,
    )


@router.get("", response_model=NotebookListResponse)
async def list_notebooks(db: AsyncSession = Depends(get_db)):
    """Tüm notebook'ları listele."""
    result = await db.execute(select(Notebook).order_by(Notebook.updated_at.desc()))
    notebooks = result.scalars().all()

    items = []
    for nb in notebooks:
        items.append(NotebookResponse(
            id=nb.id,
            name=nb.name,
            created_at=nb.created_at,
            updated_at=nb.updated_at,
            source_count=len(nb.sources) if nb.sources else 0,
            note_count=len(nb.notes) if nb.notes else 0,
        ))

    return NotebookListResponse(notebooks=items, total=len(items))


@router.get("/{notebook_id}", response_model=NotebookResponse)
async def get_notebook(
    notebook_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Notebook detayını getir."""
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    return NotebookResponse(
        id=notebook.id,
        name=notebook.name,
        created_at=notebook.created_at,
        updated_at=notebook.updated_at,
        source_count=len(notebook.sources) if notebook.sources else 0,
        note_count=len(notebook.notes) if notebook.notes else 0,
    )


@router.delete("/{notebook_id}", status_code=204)
async def delete_notebook(
    notebook_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Notebook'u sil — ilişkili Qdrant collection'ı ve dosyalar da silinir.
    Cascade ile tüm source, note ve chat kayıtları da silinir.
    """
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    collection_name = notebook.collection_name

    # DB'den sil (cascade ile source, note, chat da silinir)
    await db.delete(notebook)
    await db.commit()

    # Qdrant collection'ını sil
    try:
        delete_collection(collection_name)
    except Exception as e:
        logger.error(f"Qdrant collection silme hatası: {e}")

    # Dosyaları sil
    doc_processor.delete_notebook_files(notebook_id)

    logger.info(f"Notebook silindi: {notebook_id}")
