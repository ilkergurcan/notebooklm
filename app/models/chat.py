"""
ChatMessage DB modeli — notebook bazlı sohbet geçmişi.
Her mesaj kullanıcı veya asistan rolünde olabilir, referanslar JSON olarak saklanır.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime, Text, JSON, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.database import Base


class ChatMessage(Base):
    """Sohbet mesajı tablosu."""

    __tablename__ = "chat_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    notebook_id: Mapped[str] = mapped_column(String(36), ForeignKey("notebooks.id"), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # "user" veya "assistant"
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # Referans listesi
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))

    # İlişki
    notebook = relationship("Notebook", back_populates="messages")
