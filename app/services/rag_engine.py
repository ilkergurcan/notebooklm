"""
RAG Motoru — Hybrid retrieval + LLM generation + citation desteği.
Akış: Kullanıcı sorusu → hybrid_search → context oluştur → LLM → citations parse → yanıt
Grounding kuralı: LLM SADECE sağlanan chunk'lara dayanarak yanıt verir.
"""

import logging

from app.config import settings
from app.services.vector_store import hybrid_search
from app.services.llm_service import llm_service
from app.services.citation_service import build_context_with_citations, extract_used_citations
from app.utils.prompts import RAG_SYSTEM_PROMPT, CHAT_SYSTEM_PROMPT, SUGGESTED_QUESTIONS_PROMPT

logger = logging.getLogger(__name__)


class RAGEngine:
    """RAG pipeline — retrieve + generate + cite."""

    def __init__(self):
        self.llm = llm_service

    def query(
        self,
        collection_name: str,
        query_text: str,
        source_ids: list[str] | None = None,
        top_k: int | None = None,
        chat_history: list[dict] | None = None,
    ) -> dict:
        """
        RAG sorgusu çalıştır.
        Döndürür: {answer, citations, suggested_questions}
        """
        top_k = top_k or settings.retrieval_top_k

        # 1. Hybrid search — Qdrant'tan ilgili chunk'ları getir
        search_results = hybrid_search(
            collection_name=collection_name,
            query_text=query_text,
            top_k=top_k,
            source_ids=source_ids,
        )

        if not search_results:
            return {
                "answer": "Bu konuda kaynaklarınızda bilgi bulamadım.",
                "citations": [],
                "suggested_questions": [],
            }

        # 2. Context string + citation listesi oluştur
        context_str, citations = build_context_with_citations(search_results)

        # 3. LLM'e gönder — sohbet geçmişi varsa dahil et
        if chat_history:
            answer = self._generate_with_history(
                query_text, context_str, chat_history
            )
        else:
            system_prompt = RAG_SYSTEM_PROMPT.format(context=context_str)
            answer = self.llm.generate_response(
                query=query_text,
                context=context_str,
                system_prompt=system_prompt,
            )

        # 4. Kullanılan referansları çıkar
        used_citations = extract_used_citations(answer, citations)

        # 5. Takip soruları üret
        suggested_questions = self._generate_suggestions(query_text, answer)

        return {
            "answer": answer,
            "citations": used_citations,
            "suggested_questions": suggested_questions,
        }

    def _generate_with_history(
        self,
        query: str,
        context: str,
        chat_history: list[dict],
    ) -> str:
        """Sohbet geçmişi dahil LLM yanıtı üret."""
        system_prompt = CHAT_SYSTEM_PROMPT.format(context=context)

        messages = [{"role": "system", "content": system_prompt}]

        # Son N mesajı ekle
        for msg in chat_history[-settings.chat_history_length:]:
            messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        # Yeni kullanıcı sorusunu ekle
        messages.append({"role": "user", "content": query})

        return self.llm.generate_with_messages(messages)

    def _generate_suggestions(self, query: str, answer: str) -> list[str]:
        """Yanıta dayalı 3 takip sorusu öner."""
        try:
            prompt = SUGGESTED_QUESTIONS_PROMPT.format(query=query, answer=answer)
            result = self.llm.generate_response(
                query=prompt,
                context="",
                system_prompt="Kullanıcının sorabileceği takip sorularını üret.",
            )
            # Satırlara böl ve temizle
            questions = [
                q.strip().lstrip("0123456789.-) ").strip()
                for q in result.strip().split("\n")
                if q.strip() and len(q.strip()) > 5
            ]
            return questions[:3]
        except Exception as e:
            logger.warning(f"Takip sorusu üretimi başarısız: {e}")
            return []


# Singleton RAG motoru
rag_engine = RAGEngine()
