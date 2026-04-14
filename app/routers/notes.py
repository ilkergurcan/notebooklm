"""
Not Yönetimi API — not oluşturma, düzenleme, silme, birleştirme ve RAG'a dahil etme.
AI üretimi veya manuel notlar desteklenir.
"""

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.notebook import Notebook
from app.models.note import Note
from app.services.vector_store import upsert_chunks, delete_source_from_collection, ensure_collection
from app.services.embedding_service import get_embeddings_batch, get_bm25_sparse_batch
from app.utils.text_splitter import RecursiveCharacterTextSplitter, TextChunk
from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Not chunk'lama için splitter
note_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
)


# --- Pydantic Şemaları ---

class NoteCreate(BaseModel):
    """Not oluşturma isteği."""
    title: str
    content: str
    is_ai_generated: bool = False
    included_in_rag: bool = False


class NoteUpdate(BaseModel):
    """Not güncelleme isteği."""
    title: str | None = None
    content: str | None = None
    included_in_rag: bool | None = None


class NoteMergeRequest(BaseModel):
    """Not birleştirme isteği."""
    note_ids: list[str]
    new_title: str


class NoteResponse(BaseModel):
    """Not yanıt şeması."""
    id: str
    notebook_id: str
    title: str
    content: str
    is_ai_generated: bool
    included_in_rag: bool
    created_at: datetime
    updated_at: datetime


class NoteListResponse(BaseModel):
    """Not listesi yanıt şeması."""
    notes: list[NoteResponse]
    total: int


# --- Yardımcı fonksiyonlar ---

async def _index_note_in_rag(note: Note, notebook: Notebook) -> None:
    """Notu chunk'layıp Qdrant'a yaz (RAG kapsamına al)."""
    chunks = note_splitter.split_text_with_metadata(
        note.content,
        base_metadata={
            "source_id": f"note_{note.id}",
            "source_name": f"Not: {note.title}",
            "content_type": "note",
        },
    )
    if chunks:
        ensure_collection(notebook.collection_name)
        upsert_chunks(
            collection_name=notebook.collection_name,
            chunks=chunks,
            doc_path=f"note:{note.id}",
            source_id=f"note_{note.id}",
            filename=f"Not: {note.title}",
        )
    logger.info(f"Not RAG'a eklendi: {note.title} ({len(chunks)} chunk)")


async def _remove_note_from_rag(note: Note, notebook: Notebook) -> None:
    """Notu Qdrant'tan sil (RAG kapsamından çıkar)."""
    try:
        delete_source_from_collection(notebook.collection_name, f"note_{note.id}")
        logger.info(f"Not RAG'dan kaldırıldı: {note.title}")
    except Exception as e:
        logger.error(f"Not RAG'dan kaldırma hatası: {e}")


# --- Endpoint'ler ---

@router.post("/{notebook_id}/notes", response_model=NoteResponse, status_code=201)
async def create_note(
    notebook_id: str,
    data: NoteCreate,
    db: AsyncSession = Depends(get_db),
):
    """Yeni not oluştur. included_in_rag=True ise Qdrant'a da yaz."""
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    note = Note(
        notebook_id=notebook_id,
        title=data.title,
        content=data.content,
        is_ai_generated=data.is_ai_generated,
        included_in_rag=data.included_in_rag,
    )
    db.add(note)
    await db.commit()
    await db.refresh(note)

    # RAG'a dahil et
    if note.included_in_rag:
        try:
            await _index_note_in_rag(note, notebook)
        except Exception as e:
            logger.error(f"Not RAG indeksleme hatası: {e}")

    return NoteResponse(
        id=note.id,
        notebook_id=note.notebook_id,
        title=note.title,
        content=note.content,
        is_ai_generated=note.is_ai_generated,
        included_in_rag=note.included_in_rag,
        created_at=note.created_at,
        updated_at=note.updated_at,
    )


@router.get("/{notebook_id}/notes", response_model=NoteListResponse)
async def list_notes(
    notebook_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Notebook'a ait tüm notları listele."""
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    result = await db.execute(
        select(Note)
        .where(Note.notebook_id == notebook_id)
        .order_by(Note.updated_at.desc())
    )
    notes = result.scalars().all()

    items = [
        NoteResponse(
            id=n.id,
            notebook_id=n.notebook_id,
            title=n.title,
            content=n.content,
            is_ai_generated=n.is_ai_generated,
            included_in_rag=n.included_in_rag,
            created_at=n.created_at,
            updated_at=n.updated_at,
        )
        for n in notes
    ]

    return NoteListResponse(notes=items, total=len(items))


@router.put("/{notebook_id}/notes/{note_id}", response_model=NoteResponse)
async def update_note(
    notebook_id: str,
    note_id: str,
    data: NoteUpdate,
    db: AsyncSession = Depends(get_db),
):
    """Notu güncelle. RAG durumu değişirse Qdrant'ı da güncelle."""
    result = await db.execute(
        select(Note).where(Note.id == note_id, Note.notebook_id == notebook_id)
    )
    note = result.scalar_one_or_none()
    if not note:
        raise HTTPException(status_code=404, detail="Not bulunamadı")

    notebook = await db.get(Notebook, notebook_id)

    # Alanları güncelle
    if data.title is not None:
        note.title = data.title
    if data.content is not None:
        note.content = data.content

    # RAG durumu değişimi kontrolü
    rag_changed = data.included_in_rag is not None and data.included_in_rag != note.included_in_rag
    content_changed = data.content is not None

    if data.included_in_rag is not None:
        note.included_in_rag = data.included_in_rag

    await db.commit()
    await db.refresh(note)

    # RAG güncelleme
    if note.included_in_rag and (rag_changed or content_changed):
        try:
            await _remove_note_from_rag(note, notebook)
            await _index_note_in_rag(note, notebook)
        except Exception as e:
            logger.error(f"Not RAG güncelleme hatası: {e}")
    elif rag_changed and not note.included_in_rag:
        await _remove_note_from_rag(note, notebook)

    return NoteResponse(
        id=note.id,
        notebook_id=note.notebook_id,
        title=note.title,
        content=note.content,
        is_ai_generated=note.is_ai_generated,
        included_in_rag=note.included_in_rag,
        created_at=note.created_at,
        updated_at=note.updated_at,
    )


@router.delete("/{notebook_id}/notes/{note_id}", status_code=204)
async def delete_note(
    notebook_id: str,
    note_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Notu sil — RAG'a dahilse Qdrant'tan da kaldır."""
    result = await db.execute(
        select(Note).where(Note.id == note_id, Note.notebook_id == notebook_id)
    )
    note = result.scalar_one_or_none()
    if not note:
        raise HTTPException(status_code=404, detail="Not bulunamadı")

    notebook = await db.get(Notebook, notebook_id)

    # RAG'dan kaldır
    if note.included_in_rag:
        await _remove_note_from_rag(note, notebook)

    await db.delete(note)
    await db.commit()
    logger.info(f"Not silindi: {note.title}")


@router.post("/{notebook_id}/notes/merge", response_model=NoteResponse, status_code=201)
async def merge_notes(
    notebook_id: str,
    data: NoteMergeRequest,
    db: AsyncSession = Depends(get_db),
):
    """Birden fazla notu tek bir notta birleştir."""
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    if len(data.note_ids) < 2:
        raise HTTPException(status_code=400, detail="Birleştirme için en az 2 not gerekli.")

    # Notları getir
    result = await db.execute(
        select(Note).where(Note.id.in_(data.note_ids), Note.notebook_id == notebook_id)
    )
    notes = result.scalars().all()

    if len(notes) != len(data.note_ids):
        raise HTTPException(status_code=404, detail="Bazı notlar bulunamadı.")

    # İçerikleri birleştir
    merged_content = "\n\n---\n\n".join(
        f"## {note.title}\n\n{note.content}" for note in notes
    )

    # Yeni not oluştur
    merged_note = Note(
        notebook_id=notebook_id,
        title=data.new_title,
        content=merged_content,
        is_ai_generated=False,
        included_in_rag=False,
    )
    db.add(merged_note)
    await db.commit()
    await db.refresh(merged_note)

    logger.info(f"Notlar birleştirildi: {len(notes)} not → {merged_note.title}")

    return NoteResponse(
        id=merged_note.id,
        notebook_id=merged_note.notebook_id,
        title=merged_note.title,
        content=merged_note.content,
        is_ai_generated=merged_note.is_ai_generated,
        included_in_rag=merged_note.included_in_rag,
        created_at=merged_note.created_at,
        updated_at=merged_note.updated_at,
    )
