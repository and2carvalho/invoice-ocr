"""FastAPI application entry point."""

import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router
from .config import get_settings
from .core.ocr_engine import create_ocr_engine


def configure_logging() -> None:
    """Configure structured logging."""
    settings = get_settings()

    # Set log level
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Configure structlog
    processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
    ]

    if settings.log_format == "json":
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Also configure standard logging
    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        stream=sys.stdout,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan handler."""
    logger = structlog.get_logger()
    settings = get_settings()

    # Startup
    logger.info(
        "Starting OCR service",
        env=settings.env,
        ocr_engine=settings.ocr_engine,
        port=settings.port,
    )

    # Pre-initialize OCR engine to load models
    logger.info("Initializing OCR engine (this may take a few seconds)...")
    try:
        ocr_engine = create_ocr_engine(
            engine_type=settings.ocr_engine,
            lang=settings.tesseract_lang,
        )
        if ocr_engine.is_available():
            logger.info("OCR engine initialized successfully", engine=settings.ocr_engine)
        else:
            logger.warning("OCR engine not available", engine=settings.ocr_engine)
    except Exception as e:
        logger.error("Failed to initialize OCR engine", error=str(e))

    yield

    # Shutdown
    logger.info("Shutting down OCR service")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    configure_logging()
    settings = get_settings()

    app = FastAPI(
        title="Invoice OCR Service",
        description="OCR service for Brazilian invoice (NF-e/NFC-e) access key extraction",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.debug else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routes
    app.include_router(router)

    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
