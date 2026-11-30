"""gRPC server entry point for OCR service.

This module starts the gRPC server (50050) and an HTTP health check server (8050).
"""

import logging
import signal
import sys
import threading
import time
from concurrent import futures

import structlog
import uvicorn
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

import grpc

from .config import get_settings
from .core.ocr_engine import create_ocr_engine
from .grpc import ocr_pb2_grpc
from .grpc.servicer import OCRServiceServicer


def configure_logging() -> None:
    """Configure structured logging."""
    settings = get_settings()

    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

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

    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        stream=sys.stdout,
    )


def start_http_health_server(port: int) -> None:
    """Start HTTP server in a background thread for health checks."""
    from .main import create_app

    app = create_app()
    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.run()


def serve() -> None:
    """Start the gRPC server and HTTP health check."""
    configure_logging()
    logger = structlog.get_logger()
    settings = get_settings()

    grpc_port = settings.grpc_port
    http_port = settings.port

    logger.info(
        "Starting OCR gRPC service",
        env=settings.env,
        grpc_port=grpc_port,
        http_port=http_port,
        ocr_engine=settings.ocr_engine,
    )

    # Pre-initialize OCR engine
    logger.info("Initializing OCR engine...")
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

    # Start HTTP health check server in background thread
    http_thread = threading.Thread(
        target=start_http_health_server,
        args=(http_port,),
        daemon=True,
    )
    http_thread.start()
    logger.info(f"HTTP health check started on port {http_port}")

    # Create gRPC server
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))

    # Add servicer
    servicer = OCRServiceServicer()
    ocr_pb2_grpc.add_OCRServiceServicer_to_server(servicer, server)

    # Standard gRPC health checking (grpc.health.v1) for grpc_health_probe / k8s probes
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    health_servicer.set("ocr.v1.OCRService", health_pb2.HealthCheckResponse.SERVING)

    # Start server
    server.add_insecure_port(f"[::]:{grpc_port}")
    server.start()

    logger.info(f"gRPC server started on port {grpc_port}")

    # Handle shutdown gracefully
    def handle_sigterm(*args: object) -> None:
        logger.info("Received shutdown signal, stopping...")
        done_event = server.stop(grace=30)
        done_event.wait()
        logger.info("Server stopped")
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_sigterm)
    signal.signal(signal.SIGINT, handle_sigterm)

    # Keep server running
    try:
        while True:
            time.sleep(86400)
    except KeyboardInterrupt:
        handle_sigterm()


if __name__ == "__main__":
    serve()
