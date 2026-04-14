"""
Doküman İşleme Servisi — dosya yükleme, parse etme ve chunk'lara bölme.
Parse edilen chunk'lar embedding'e gönderilip Qdrant'a yazılır.
LangChain KULLANILMAZ — kendi text splitter implementasyonumuz kullanılır.
"""

import logging
import os
import shutil
import uuid
from pathlib import Path

from app.config import settings
from app.utils.parsers import parse_file, SUPPORTED_EXTENSIONS
from app.utils.text_splitter import RecursiveCharacterTextSplitter, TextChunk

logger = logging.getLogger(__name__)

# Upload dizini
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Text splitter — uygulama genelinde singleton
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
)


class DocumentProcessor:
    """Doküman işleme pipeline'ı: dosya kaydet → parse et → chunk'la."""

    def __init__(self):
        self.splitter = text_splitter

    async def save_uploaded_file(
        self, file_content: bytes, filename: str, notebook_id: str
    ) -> str:
        """
        Yüklenen dosyayı diske kaydet.
        Döndürür: kaydedilen dosyanın tam yolu.
        """
        # Dosya uzantısı kontrolü
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Desteklenmeyen dosya formatı: {ext}. "
                f"Desteklenen: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        # Dosya boyutu kontrolü
        file_size_mb = len(file_content) / (1024 * 1024)
        if file_size_mb > settings.max_file_size_mb:
            raise ValueError(
                f"Dosya boyutu ({file_size_mb:.1f} MB) maksimum sınırı aşıyor "
                f"({settings.max_file_size_mb} MB)."
            )

        # Notebook'a özel dizin oluştur
        notebook_dir = UPLOAD_DIR / notebook_id
        notebook_dir.mkdir(parents=True, exist_ok=True)

        # Benzersiz dosya adı (çakışma önleme)
        unique_name = f"{uuid.uuid4().hex[:8]}_{filename}"
        file_path = notebook_dir / unique_name

        # Dosyayı yaz
        file_path.write_bytes(file_content)
        logger.info(f"Dosya kaydedildi: {file_path} ({file_size_mb:.2f} MB)")

        return str(file_path)

    def process_file(self, file_path: str, source_id: str, filename: str) -> list[TextChunk]:
        """
        Dosyayı parse et ve chunk'lara böl.
        Döndürür: TextChunk listesi (metin + metadata).
        """
        logger.info(f"Dosya işleniyor: {filename}")

        # Dosyayı parse et — sayfa/bölüm bazlı metin blokları
        parsed_blocks = parse_file(file_path)

        if not parsed_blocks:
            logger.warning(f"Dosyadan metin çıkarılamadı: {filename}")
            return []

        # Tüm blokları birleştir ve chunk'la
        all_chunks: list[TextChunk] = []
        chunk_idx = 0

        for block in parsed_blocks:
            text = block["text"]
            block_meta = block.get("metadata", {})

            # Her bloğu chunk'lara böl
            chunks = self.splitter.split_text(text)
            for chunk_text in chunks:
                all_chunks.append(TextChunk(
                    text=chunk_text,
                    metadata={
                        "source_id": source_id,
                        "source_name": filename,
                        "chunk_index": chunk_idx,
                        "page_number": block_meta.get("page_number"),
                        "content_type": block_meta.get("content_type", ""),
                    },
                ))
                chunk_idx += 1

        logger.info(f"Dosya chunk'landı: {filename} → {len(all_chunks)} chunk")
        return all_chunks

    def delete_file(self, file_path: str) -> None:
        """Dosyayı diskten sil."""
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"Dosya silindi: {file_path}")
        except Exception as e:
            logger.error(f"Dosya silme hatası ({file_path}): {e}")

    def delete_notebook_files(self, notebook_id: str) -> None:
        """Notebook'a ait tüm dosyaları sil."""
        notebook_dir = UPLOAD_DIR / notebook_id
        if notebook_dir.exists():
            shutil.rmtree(notebook_dir)
            logger.info(f"Notebook dosyaları silindi: {notebook_dir}")
