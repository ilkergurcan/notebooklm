"""
Alıntı/Referans (Citation) Servisi — LLM yanıtlarındaki referansları parse eder.
[1], [2] formatındaki referansları çıkarır ve kaynak bilgilerini eşleştirir.
"""

import re
import logging

logger = logging.getLogger(__name__)


def build_context_with_citations(search_results: list[dict]) -> tuple[str, list[dict]]:
    """
    Arama sonuçlarını numaralandırılmış context string'e çevir.
    Döndürür: (context_str, citations_list)

    context_str: LLM'e gönderilecek formatlı metin
    citations_list: Referans bilgileri [{ref_num, source_name, page_number, text}]
    """
    if not search_results:
        return "", []

    context_parts = []
    citations = []

    for i, result in enumerate(search_results, start=1):
        source_name = result.get("source_name", "Bilinmeyen Kaynak")
        page_number = result.get("page_number")
        text = result.get("text", "")

        # Sayfa bilgisi varsa ekle
        page_info = f", sayfa {page_number}" if page_number else ""
        context_parts.append(f"[{i}] {source_name}{page_info}: {text}")

        citations.append({
            "ref_num": i,
            "source_id": result.get("source_id", ""),
            "source_name": source_name,
            "page_number": page_number,
            "chunk_idx": result.get("chunk_idx", 0),
            "text_preview": text[:200] + "..." if len(text) > 200 else text,
        })

    context_str = "\n\n".join(context_parts)
    return context_str, citations


def extract_used_citations(response_text: str, available_citations: list[dict]) -> list[dict]:
    """
    LLM yanıtından kullanılan referans numaralarını çıkar.
    Sadece yanıtta geçen referansları döndürür.
    """
    # [1], [2] vb. referans numaralarını bul
    ref_pattern = re.compile(r"\[(\d+)\]")
    used_refs = set(int(m) for m in ref_pattern.findall(response_text))

    # Kullanılan referansları filtrele
    used_citations = [
        c for c in available_citations if c["ref_num"] in used_refs
    ]

    return used_citations
