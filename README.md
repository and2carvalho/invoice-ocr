# Invoice OCR — Brazilian fiscal document access-key extraction

Local Python extraction of 44-digit NF-e/NFC-e access-key candidates. QR decoding first, adaptive Tesseract OCR and optional local PaddleOCR cross-engine recognition. Cloud vision is separate, disabled by default.

## Install and run

Python 3.11+ (Python 3.12 used in recent evaluation), uv, Tesseract with Portuguese language data and zbar.

macOS Apple Silicon:

```bash
brew install tesseract tesseract-lang zbar
export DYLD_LIBRARY_PATH="$(brew --prefix zbar)/lib"
uv sync --locked --extra dev --python 3.12
tesseract --list-langs
uv run --no-sync python scripts/generate_synthetic_invoices.py --count 12
uv run --no-sync invoice-ocr extract examples/synthetic-invoices/chunk_001/notas/demo_000.jpg --profile fast
```

On Debian/Ubuntu install native packages `tesseract-ocr tesseract-ocr-por libzbar0`. Install the optional accurate profile with `uv sync --locked --extra dev --extra paddle` on supported platforms. Model downloads may be required on first use. Smoke-test public synthetic images before real documents.

- Fast (default): QR + Portuguese Tesseract.
- Accurate: QR + Tesseract + PaddleOCR fallback and cross-engine comparison; use `--profile accurate` or `--paddle`. More compute, potentially minutes per difficult image. No latency guarantee.
- Cloud vision is not required. Only enable with explicit authorization, provider credentials and the vision extra. CLI requires `--allow-cloud-vision`.

The CLI outputs JSON including success (structurally valid candidate), access_key, method, checksum_valid, confidence, requires_review, accepted (success and no review), review_reason, processing_time_ms and Paddle diagnostics. Exit 0 indicates automatic acceptance, exit 2 indicates review or failure. Single-engine OCR and disagreements require review even if the checksum is valid. Acceptance is a heuristic, not proof of authenticity or fiscal authorization.

## Architecture

QR → adaptive Tesseract → optional PaddleOCR (mobile, ROI, server retry) → structural validation, issuer consistency and review. Reconstruct fragmented digit lines and compare independently extracted candidates. No private fine-tuned model is distributed or installed. Standard Portuguese Tesseract is the default.

## Local quality checks

```bash
uv run --no-sync ruff check src scripts tests
uv run --no-sync mypy src
uv run --no-sync pytest
uv run --no-sync python scripts/public_release_gate.py
uv run --no-sync python scripts/benchmark.py --ocr-only --tesseract-lang por --output /tmp/invoice-synthetic-fast.csv
```

The quality gate is manual/local; no paid CI runner is necessary. See the release checklist. Do not store real document results or logs in this repository or shared temporary locations.

## Evaluation

Maintainer-reported November 2026 development measurements (prior to the latest hardening changes; not independently re-executed):

| Configuration | Data | Exact key matches |
| --- | --- | ---: |
| Portuguese Tesseract, OCR-only | 12 generated images | 9/12 |
| QR + OCR hybrid (historical POR+NFE configuration) | 12 generated images | 11/12 |
| Portuguese Tesseract, OCR-only | 25 selected real images | 1/25 |
| Portuguese Tesseract + PaddleOCR fallback/B8, OCR-only | Same 25 real images | 14/25 |

The real pilot had 13 gains, no observed regressions, 4 wrong candidates versus 8, and median latency 22.2 s / mean 112.4 s on an 8 GB Mac. The later simulated conservative policy automatically accepted 2/25 (both correct); 23 required review. This is not a representative production accuracy or automation guarantee. The pilot combines fallback and B8 and does not isolate their incremental contributions. Historical prototype cross-engine measurements were 329/541 → 408/541 exact matches on a restricted dataset; not reproduced here. Private data and detailed results are excluded. Re-run after code changes.

## Service and agent use

```bash
docker compose -f docker/docker-compose.yml up --build
curl http://127.0.0.1:8050/health
```

Default container is the lightweight configuration. Optional PaddleOCR local installation is separate. The current gRPC adapter uses JSON message serialization, not standard protobuf wire encoding; see docs/INTEGRATION.md. Do not expose the unauthenticated development service directly to the internet.

See [agent skill](skills/brazilian-invoice-ocr/SKILL.md). Marketplace packaging and approval are not established. No open-source license is granted; commercial licensing and distribution authorization must be confirmed. See PRIVACY.md, MODEL_CARD.md and SECURITY.md.
