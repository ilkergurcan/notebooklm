"""
Notebook DB modeli — her notebook izole bir çalışma alanıdır.
Kendi Qdrant collection'ı, kaynakları, notları ve sohbet geçmişi vardır.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.database import Base


class Notebook(Base):
    """Notebook tablosu — izole çalışma alanı."""

    __tablename__ = "notebooks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    # İlişkiler
    sources = relationship("Source", back_populates="notebook", cascade="all, delete-orphan")
    notes = relationship("Note", back_populates="notebook", cascade="all, delete-orphan")
    messages = relationship("ChatMessage", back_populates="notebook", cascade="all, delete-orphan")

    @property
    def collection_name(self) -> str:
        """Bu notebook'a ait Qdrant collection adı."""
        return f"notebook_{self.id.replace('-', '_')}"
