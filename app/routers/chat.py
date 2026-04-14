"""
Sohbet API — RAG tabanlı soru-cevap ve sohbet geçmişi.
Bağlamsal sohbet: önceki mesajlar dahil edilir, hybrid search ile chunk getirilir.
"""

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.notebook import Notebook
from app.models.source import Source
from app.models.chat import ChatMessage
from app.config import settings
from app.services.rag_engine import rag_engine

logger = logging.getLogger(__name__)
router = APIRouter()


# --- Pydantic Şemaları ---

class ChatRequest(BaseModel):
    """Sohbet isteği."""
    message: str
    source_ids: list[str] | None = None  # Opsiyonel: belirli kaynakları filtrele


class CitationItem(BaseModel):
    """Tek bir referans."""
    ref_num: int
    source_id: str
    source_name: str
    page_number: int | None = None
    text_preview: str


class ChatResponse(BaseModel):
    """Sohbet yanıtı."""
    message_id: str
    answer: str
    citations: list[CitationItem]
    suggested_questions: list[str]


class ChatMessageResponse(BaseModel):
    """Sohbet mesajı (geçmiş için)."""
    id: str
    role: str
    content: str
    citations: list | None = None
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    """Sohbet geçmişi."""
    messages: list[ChatMessageResponse]
    total: int


# --- Endpoint'ler ---

@router.post("/{notebook_id}/chat", response_model=ChatResponse)
async def chat(
    notebook_id: str,
    data: ChatRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    RAG tabanlı sohbet — kullanıcı sorusu gelir, hybrid search + LLM ile yanıt üretilir.
    Sohbet geçmişi bağlam olarak dahil edilir.
    """
    # Notebook kontrolü
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    # Aktif kaynak ID'lerini belirle
    source_ids = data.source_ids
    if source_ids is None:
        # Tüm aktif kaynakları kullan
        result = await db.execute(
            select(Source.id).where(
                Source.notebook_id == notebook_id,
                Source.is_enabled == True,
            )
        )
        source_ids = [row[0] for row in result.all()]

    if not source_ids:
        raise HTTPException(
            status_code=400,
            detail="Aktif kaynak bulunamadı. Lütfen önce kaynak yükleyin.",
        )

    # Sohbet geçmişini al
    history_result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.notebook_id == notebook_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(settings.chat_history_length)
    )
    history_messages = list(reversed(history_result.scalars().all()))
    chat_history = [
        {"role": msg.role, "content": msg.content}
        for msg in history_messages
    ]

    # Kullanıcı mesajını kaydet
    user_msg = ChatMessage(
        notebook_id=notebook_id,
        role="user",
        content=data.message,
    )
    db.add(user_msg)

    # RAG sorgusu çalıştır
    try:
        result = rag_engine.query(
            collection_name=notebook.collection_name,
            query_text=data.message,
            source_ids=source_ids,
            chat_history=chat_history if chat_history else None,
        )
    except Exception as e:
        logger.error(f"RAG sorgu hatası: {e}")
        raise HTTPException(status_code=500, detail="Yanıt üretilirken hata oluştu.")

    # Asistan yanıtını kaydet
    assistant_msg = ChatMessage(
        notebook_id=notebook_id,
        role="assistant",
        content=result["answer"],
        citations=result["citations"],
    )
    db.add(assistant_msg)
    await db.commit()
    await db.refresh(assistant_msg)

    return ChatResponse(
        message_id=assistant_msg.id,
        answer=result["answer"],
        citations=[CitationItem(**c) for c in result["citations"]],
        suggested_questions=result["suggested_questions"],
    )


@router.get("/{notebook_id}/chat/history", response_model=ChatHistoryResponse)
async def get_chat_history(
    notebook_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Notebook'a ait sohbet geçmişini getir."""
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.notebook_id == notebook_id)
        .order_by(ChatMessage.created_at.asc())
    )
    messages = result.scalars().all()

    items = [
        ChatMessageResponse(
            id=msg.id,
            role=msg.role,
            content=msg.content,
            citations=msg.citations,
            created_at=msg.created_at,
        )
        for msg in messages
    ]

    return ChatHistoryResponse(messages=items, total=len(items))
