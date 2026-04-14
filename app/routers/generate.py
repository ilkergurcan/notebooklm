"""
Otomatik İçerik Üretim API — Özet, FAQ, Brifing, Çalışma Rehberi, Zaman Çizelgesi, İçindekiler.
Tek tıkla kaynaklar üzerinden içerik üretir, sonuç not olarak kaydedilebilir.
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
from app.services.content_generator import content_generator

logger = logging.getLogger(__name__)
router = APIRouter()


# --- Pydantic Şemaları ---

class GenerateRequest(BaseModel):
    """İçerik üretim isteği."""
    source_ids: list[str] | None = None  # None ise tüm aktif kaynaklar


class GenerateResponse(BaseModel):
    """İçerik üretim yanıtı."""
    title: str
    content: str
    generation_type: str
    citations: list[dict]


# --- Endpoint ---

@router.post("/{notebook_id}/generate/{generation_type}", response_model=GenerateResponse)
async def generate_content(
    notebook_id: str,
    generation_type: str,
    data: GenerateRequest | None = None,
    db: AsyncSession = Depends(get_db),
):
    """
    Otomatik içerik üret.
    generation_type: summary | faq | briefing | study_guide | timeline | toc
    """
    # Notebook kontrolü
    notebook = await db.get(Notebook, notebook_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook bulunamadı")

    # Geçerli üretim tipi kontrolü
    valid_types = ["summary", "faq", "briefing", "study_guide", "timeline", "toc"]
    if generation_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Geçersiz üretim tipi. Geçerli: {', '.join(valid_types)}",
        )

    # Kaynak ID'lerini belirle
    source_ids = data.source_ids if data else None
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

    # İçerik üret
    try:
        result = content_generator.generate(
            collection_name=notebook.collection_name,
            generation_type=generation_type,
            source_ids=source_ids,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"İçerik üretim hatası: {e}")
        raise HTTPException(status_code=500, detail="İçerik üretilirken hata oluştu.")

    return GenerateResponse(
        title=result["title"],
        content=result["content"],
        generation_type=result["generation_type"],
        citations=result["citations"],
    )
