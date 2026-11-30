"""Application configuration via environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Server
    env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8050  # HTTP port (FastAPI, deprecated)
    grpc_port: int = 50050  # gRPC port
    debug: bool = False

    # OCR Engine
    ocr_engine: str = "tesseract"
    tesseract_lang: str = "por"

    # Processing
    max_image_size_mb: int = 10
    processing_timeout_seconds: int = 30
    tesseract_timeout_seconds: int = 15  # Max time per individual Tesseract call
    max_concurrent_requests: int = 10

    # PaddleOCR (layer 3)
    use_paddle_ocr: bool = False
    allow_cloud_vision: bool = False

    # Vision LLM (layer 4 — last resort)
    groq_api_key: str = ""  # or set GROQ_API_KEY env var (free, no credit card)
    gemini_api_key: str = ""  # or set GEMINI_API_KEY env var (requires billing)
    gemini_model: str = "gemini-2.0-flash"

    # Quality Thresholds
    min_quality_score: float = 0.3
    min_confidence_score: float = 0.7

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"  # json | console

    # Metrics
    enable_metrics: bool = True
    metrics_port: int = 9090


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
