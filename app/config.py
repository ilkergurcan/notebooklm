"""
Uygulama konfigürasyonu — tüm ayarlar .env dosyasından okunur.
Hassas bilgiler (API key, URL) repo'ya commit'lenmez.
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Uygulama ayarları — .env dosyasından otomatik yüklenir."""

    # LLM — Self-hosted Qwen 3.1
    llm_base_url: str = Field(default="http://localhost:8000", description="Qwen 3.1 LLM endpoint")
    llm_model: str = Field(default="default", description="LLM model adı")
    llm_temperature: float = Field(default=0.1, description="LLM sıcaklık parametresi")
    llm_max_tokens: int = Field(default=4096, description="Maksimum token sayısı")
    llm_enable_thinking: bool = Field(default=False, description="Thinking modu (kapalı)")

    # Embedding — Self-hosted Qwen3-Embedding
    embedding_url: str = Field(default="http://localhost:8001/v1/embeddings", description="Embedding endpoint")
    embedding_api_key: str = Field(default="", description="Embedding API bearer token")
    embedding_model: str = Field(default="qwen3-embedding", description="Embedding model adı")
    embedding_dimension: int = Field(default=4096, description="Dense vektör boyutu")

    # Qdrant — İç ağ
    qdrant_url: str = Field(default="http://localhost", description="Qdrant sunucu URL")
    qdrant_port: int = Field(default=6333, description="Qdrant port")
    qdrant_api_key: str = Field(default="", description="Qdrant API key")

    # Uygulama
    database_url: str = Field(default="sqlite+aiosqlite:///./data/app.db", description="Veritabanı bağlantı URL")
    max_sources_per_notebook: int = Field(default=50, description="Notebook başına maks kaynak")
    max_file_size_mb: int = Field(default=50, description="Maks dosya boyutu (MB)")
    chat_history_length: int = Field(default=10, description="Sohbet geçmişi uzunluğu")
    retrieval_top_k: int = Field(default=5, description="Hybrid search top-k")
    chunk_size: int = Field(default=1000, description="Chunk boyutu (karakter)")
    chunk_overlap: int = Field(default=200, description="Chunk örtüşme (karakter)")
    batch_size: int = Field(default=100, description="Embedding batch boyutu")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


# Singleton ayar nesnesi — uygulama genelinde kullanılır
settings = Settings()
