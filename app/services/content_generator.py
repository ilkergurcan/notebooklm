"""
Otomatik İçerik Üretim Servisi — Özet, FAQ, Brifing, Çalışma Rehberi, Zaman Çizelgesi, İçindekiler.
Tüm kaynakların chunk'larını alıp LLM'e göndererek içerik üretir.
"""

import logging

from app.services.vector_store import get_all_chunks_by_source
from app.services.llm_service import llm_service
from app.services.citation_service import build_context_with_citations
from app.utils.prompts import GENERATION_PROMPTS, GENERATION_TITLES

logger = logging.getLogger(__name__)


class ContentGenerator:
    """Otomatik içerik üretim servisi."""

    def __init__(self):
        self.llm = llm_service

    def generate(
        self,
        collection_name: str,
        generation_type: str,
        source_ids: list[str] | None = None,
    ) -> dict:
        """
        Belirtilen tipte otomatik içerik üret.
        generation_type: summary | faq | briefing | study_guide | timeline | toc
        Döndürür: {title, content, citations, generation_type}
        """
        if generation_type not in GENERATION_PROMPTS:
            raise ValueError(
                f"Geçersiz üretim tipi: {generation_type}. "
                f"Geçerli: {', '.join(GENERATION_PROMPTS.keys())}"
            )

        # Tüm chunk'ları getir
        chunks = get_all_chunks_by_source(
            collection_name=collection_name,
            source_ids=source_ids,
            limit=500,
        )

        if not chunks:
            return {
                "title": GENERATION_TITLES[generation_type],
                "content": "Kaynaklarda içerik bulunamadı. Lütfen önce kaynak yükleyin.",
                "citations": [],
                "generation_type": generation_type,
            }

        # Context oluştur
        context_str, citations = build_context_with_citations(chunks)

        # Prompt'u hazırla ve LLM'e gönder
        system_prompt = GENERATION_PROMPTS[generation_type].format(context=context_str)
        content = self.llm.generate_response(
            query=f"{GENERATION_TITLES[generation_type]} oluştur.",
            context=context_str,
            system_prompt=system_prompt,
        )

        return {
            "title": GENERATION_TITLES[generation_type],
            "content": content,
            "citations": citations,
            "generation_type": generation_type,
        }


# Singleton içerik üretici
content_generator = ContentGenerator()
