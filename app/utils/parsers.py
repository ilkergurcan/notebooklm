"""
Dosya parser'ları — PDF, DOCX, PPTX, TXT, Markdown, CSV, HTML formatlarını destekler.
Her parser düz metin + metadata döndürür. Tüm işlem lokal yapılır.
"""

import csv
import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def parse_pdf(file_path: str) -> list[dict]:
    """
    PDF dosyasını sayfa sayfa parse et.
    Her sayfa ayrı bir metin bloğu olarak döner.
    """
    import pdfplumber

    pages = []
    try:
        with pdfplumber.open(file_path) as pdf:
            total_pages = len(pdf.pages)
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append({
                        "text": text,
                        "metadata": {
                            "page_number": i + 1,
                            "total_pages": total_pages,
                            "content_type": "pdf",
                        },
                    })
    except Exception as e:
        logger.error(f"PDF parse hatası ({file_path}): {e}")
        raise
    return pages


def parse_docx(file_path: str) -> list[dict]:
    """DOCX dosyasını paragraf paragraf parse et."""
    from docx import Document

    pages = []
    try:
        doc = Document(file_path)
        full_text = "\n".join(para.text for para in doc.paragraphs if para.text.strip())
        if full_text.strip():
            pages.append({
                "text": full_text,
                "metadata": {"content_type": "docx"},
            })
    except Exception as e:
        logger.error(f"DOCX parse hatası ({file_path}): {e}")
        raise
    return pages


def parse_pptx(file_path: str) -> list[dict]:
    """PPTX dosyasını slayt slayt parse et."""
    from pptx import Presentation

    pages = []
    try:
        prs = Presentation(file_path)
        total_slides = len(prs.slides)
        for i, slide in enumerate(prs.slides):
            texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    texts.append(shape.text)
            slide_text = "\n".join(texts)
            if slide_text.strip():
                pages.append({
                    "text": slide_text,
                    "metadata": {
                        "page_number": i + 1,
                        "total_pages": total_slides,
                        "content_type": "pptx",
                    },
                })
    except Exception as e:
        logger.error(f"PPTX parse hatası ({file_path}): {e}")
        raise
    return pages


def parse_txt(file_path: str) -> list[dict]:
    """Düz metin dosyasını oku."""
    try:
        text = Path(file_path).read_text(encoding="utf-8")
        if text.strip():
            return [{"text": text, "metadata": {"content_type": "txt"}}]
    except UnicodeDecodeError:
        # UTF-8 başarısızsa latin-1 dene
        text = Path(file_path).read_text(encoding="latin-1")
        if text.strip():
            return [{"text": text, "metadata": {"content_type": "txt"}}]
    except Exception as e:
        logger.error(f"TXT parse hatası ({file_path}): {e}")
        raise
    return []


def parse_markdown(file_path: str) -> list[dict]:
    """Markdown dosyasını düz metin olarak oku."""
    try:
        text = Path(file_path).read_text(encoding="utf-8")
        if text.strip():
            return [{"text": text, "metadata": {"content_type": "markdown"}}]
    except Exception as e:
        logger.error(f"Markdown parse hatası ({file_path}): {e}")
        raise
    return []


def parse_csv(file_path: str) -> list[dict]:
    """CSV dosyasını satır satır metne çevir."""
    try:
        text_parts = []
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = next(reader, None)
            if headers:
                for row in reader:
                    # Her satırı "başlık: değer" formatına çevir
                    row_text = ", ".join(
                        f"{h}: {v}" for h, v in zip(headers, row) if v.strip()
                    )
                    if row_text:
                        text_parts.append(row_text)
        full_text = "\n".join(text_parts)
        if full_text.strip():
            return [{"text": full_text, "metadata": {"content_type": "csv"}}]
    except Exception as e:
        logger.error(f"CSV parse hatası ({file_path}): {e}")
        raise
    return []


def parse_html(file_path: str) -> list[dict]:
    """HTML dosyasından metin çıkar (tag'ları temizle)."""
    from bs4 import BeautifulSoup

    try:
        html_content = Path(file_path).read_text(encoding="utf-8")
        soup = BeautifulSoup(html_content, "html.parser")

        # Script ve style etiketlerini kaldır
        for tag in soup(["script", "style"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        if text.strip():
            return [{"text": text, "metadata": {"content_type": "html"}}]
    except Exception as e:
        logger.error(f"HTML parse hatası ({file_path}): {e}")
        raise
    return []


# Desteklenen dosya türleri ve parser eşleştirmesi
PARSER_MAP = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".pptx": parse_pptx,
    ".txt": parse_txt,
    ".md": parse_markdown,
    ".csv": parse_csv,
    ".html": parse_html,
    ".htm": parse_html,
}

SUPPORTED_EXTENSIONS = set(PARSER_MAP.keys())


def parse_file(file_path: str) -> list[dict]:
    """
    Dosya uzantısına göre uygun parser'ı seç ve çalıştır.
    Desteklenmeyen format için ValueError fırlatır.
    """
    ext = Path(file_path).suffix.lower()
    parser = PARSER_MAP.get(ext)
    if parser is None:
        raise ValueError(f"Desteklenmeyen dosya formatı: {ext}")
    return parser(file_path)
