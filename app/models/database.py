"""
Veritabanı bağlantı yönetimi — SQLAlchemy async engine.
SQLite (dev) ve PostgreSQL (prod) destekler.
"""

from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase

from app.config import settings

# Async engine oluştur
engine = create_async_engine(settings.database_url, echo=False)

# Async session factory
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    """Tüm DB modellerinin temel sınıfı."""
    pass


async def init_db():
    """Veritabanı tablolarını oluştur (uygulama başlangıcında çağrılır)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> AsyncSession:
    """FastAPI dependency — her request için yeni bir DB session üretir."""
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()
