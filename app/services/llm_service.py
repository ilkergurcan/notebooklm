"""
LLM Servisi — Self-hosted Qwen 3.1 modeli ile metin üretimi.
OpenAI-uyumlu /v1/chat/completions endpoint üzerinden çalışır.
SDK bağımlılığı YOKTUR — sade requests.post kullanılır.
Dış servise bağlantı YOKTUR — tüm çağrılar iç ağa yapılır.
"""

import json
import logging

import requests

from app.config import settings

logger = logging.getLogger(__name__)


class LLMService:
    """Self-hosted Qwen 3.1 LLM servisi."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ):
        base_url = base_url or settings.llm_base_url
        self.url = f"{base_url}/v1/chat/completions"
        self.model = model or settings.llm_model

    def generate_response(
        self,
        query: str,
        context: str,
        system_prompt: str | None = None,
    ) -> str:
        """
        Qwen 3.1'e sorgu gönder ve yanıt al.
        context: RAG ile getirilen chunk'lar.
        system_prompt: Özel system prompt (None ise varsayılan kullanılır).
        """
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
                {"role": "user", "content": f"Metin: {context}. Soru: {query}. Cevap:"},
            ],
            "chat_template_kwargs": {
                "enable_thinking": settings.llm_enable_thinking,
                "temperature": settings.llm_temperature,
            },
        }

        try:
            response = requests.post(self.url, json=data, timeout=120)
            response.raise_for_status()
            result = json.loads(response.text)
            return result["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as e:
            logger.error(f"LLM HTTP hatası: {e.response.status_code} - {e.response.text}")
            raise
        except requests.exceptions.ConnectionError as e:
            logger.error(f"LLM bağlantı hatası: {e}")
            raise
        except Exception as e:
            logger.error(f"LLM yanıt hatası: {e}")
            raise

    def generate_with_messages(
        self,
        messages: list[dict],
    ) -> str:
        """
        Tam mesaj listesi ile LLM'e istek gönder.
        Sohbet geçmişi dahil edildiğinde kullanılır.
        """
        data = {
            "model": self.model,
            "messages": messages,
            "chat_template_kwargs": {
                "enable_thinking": settings.llm_enable_thinking,
                "temperature": settings.llm_temperature,
            },
        }

        try:
            response = requests.post(self.url, json=data, timeout=120)
            response.raise_for_status()
            result = json.loads(response.text)
            return result["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error(f"LLM yanıt hatası: {e}")
            raise


# Singleton LLM servisi — uygulama genelinde kullanılır
llm_service = LLMService()
