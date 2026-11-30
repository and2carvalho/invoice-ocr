FROM python:3.11-slim-bookworm
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libzbar0 tesseract-ocr tesseract-ocr-por libglib2.0-0 libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser
ENV PYTHONUNBUFFERED=1 TESSERACT_LANG=por USE_PADDLE_OCR=false ALLOW_CLOUD_VISION=false
EXPOSE 50050 8050
HEALTHCHECK --interval=30s --timeout=10s CMD curl -fsS http://localhost:8050/health || exit 1
CMD ["python", "-m", "src.main_grpc"]
