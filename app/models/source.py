"""
Source (Kaynak) DB modeli — notebook'a yüklenen dokümanlar.
Her kaynak bir dosyaya ve Qdrant'taki chunk'lara karşılık gelir.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime, Integer, Boolean, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.database import Base


class Source(Base):
    """Kaynak tablosu — yüklenen dokümanlar."""

    __tablename__ = "sources"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    notebook_id: Mapped[str] = mapped_column(String(36), ForeignKey("notebooks.id"), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)  # pdf, docx, pptx, txt, md, csv, html
    file_size: Mapped[int] = mapped_column(Integer, default=0)  # byte cinsinden
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)  # toplam chunk sayısı
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True)  # RAG'a dahil mi?
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))

    # İlişki
    notebook = relationship("Notebook", back_populates="sources")
