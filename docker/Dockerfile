FROM python:3.11-slim-bookworm
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libzbar0 tesseract-ocr tesseract-ocr-por libglib2.0-0 libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .
# Bundle only the exact reviewed OCR model, when supplied by the maintainer.
COPY models/ /tmp/invoice-ocr-models/
RUN set -eu; if [ -f /tmp/invoice-ocr-models/nfe_digits.traineddata ]; then \
    echo "b81fc2e24f08da85a591283bf2da485de196858debb7f13a68526b3bed835017  /tmp/invoice-ocr-models/nfe_digits.traineddata" | sha256sum -c -; \
    install -m 0644 /tmp/invoice-ocr-models/nfe_digits.traineddata /usr/share/tesseract-ocr/5/tessdata/nfe.traineddata; \
    fi; rm -rf /tmp/invoice-ocr-models
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser
ENV PYTHONUNBUFFERED=1 USE_PADDLE_OCR=false ALLOW_CLOUD_VISION=false
EXPOSE 50050 8050
HEALTHCHECK --interval=30s --timeout=10s CMD curl -fsS http://localhost:8050/health || exit 1
CMD ["sh", "-c", "if [ -z \"$TESSERACT_LANG\" ]; then if [ -f /usr/share/tesseract-ocr/5/tessdata/nfe.traineddata ]; then export TESSERACT_LANG=por+nfe; else export TESSERACT_LANG=por; fi; fi; exec python -m src.main_grpc"]
