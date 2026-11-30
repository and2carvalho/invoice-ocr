# Invoice OCR — Brazilian fiscal document access-key extraction

A Python engineering case study and reusable extraction engine for Brazilian NF-e and NFC-e images. It extracts the 44-digit access key using QR decoding first, adaptive Tesseract OCR, optional PaddleOCR cross-engine recognition, and an explicitly opt-in cloud vision fallback.

## Quick start

Python 3.11+; install Tesseract (Portuguese language data) and zbar. On macOS: `brew install tesseract tesseract-lang zbar`. On Debian/Ubuntu: `sudo apt-get install tesseract-ocr tesseract-ocr-por libzbar0`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python scripts/generate_synthetic_invoices.py --count 12
invoice-ocr extract examples/synthetic-invoices/chunk_001/notas/demo_000.jpg
python scripts/benchmark.py --csv-dir examples/synthetic-invoices
python -m pytest
python scripts/public_release_gate.py
```

The CLI outputs JSON: success, access_key, method, checksum_valid, confidence, requires_review and processing_time_ms. Exit 0 means a valid result; exit 2 means review/failure. Validation checks structure and Modulo 11, not fiscal authorization or authenticity. Never submit demo keys to a government service.

## Architecture

```mermaid
flowchart TD
 I[Invoice image] --> Q[QR decode / rotation / preprocessing]
 Q -->|No valid key| T[Tesseract / adaptive OCR]
 T -->|Optional cross-engine or fallback| P[PaddleOCR]
 P -->|Explicit opt-in only| V[Cloud vision]
 Q --> C[Modulo 11 and issuer consistency]
 T --> C
 P --> C
 V --> C
 C --> R[Result or manual review]
```

- QR: pyzbar, rotations, adaptive preprocessing; optional QReader.
- OCR: OpenCV, regions of interest, multi-pass recognition and candidate scoring.
- PaddleOCR: install `pip install -e '.[paddle]'` (platform-dependent wheels), set USE_PADDLE_OCR=true for the service or use CLI --paddle.
- Cloud vision: install `pip install -e '.[vision]'`, configure provider credentials and explicitly set ALLOW_CLOUD_VISION=true. For CLI usage, explicitly pass --allow-cloud-vision; otherwise it overrides the environment and keeps cloud vision disabled. Images may leave your environment when enabled. See PRIVACY.md.
- Custom OCR: standard Portuguese Tesseract by default. The reviewed original fine-tuned model can be installed as the optional Tesseract language nfe; select TESSERACT_LANG=por+nfe. Docker automatically uses it if bundled.

## Reuse the original fine-tuned OCR model

The maintainer can reuse the original authorized `nfe_digits.traineddata` locally without retraining. See [model reuse and review](docs/MODEL_REUSE.md). The maintainer's local audit reported an exact integrity match, successful extraction of seven expected components, decoded dictionary checks, and no matching identifier patterns. The release gate permits only the exact reviewed binary at models/nfe_digits.traineddata; its presence and runtime performance still require verification. Local validation is free: run `make validate-local`. GitHub Actions is optional and manual only.

## Microservice

```bash
docker compose -f docker/docker-compose.yml up --build
curl http://127.0.0.1:8050/health
```

gRPC on port 50050 and HTTP on 8050. The current Python gRPC adapter uses JSON serialization for its message classes, not standard protobuf wire encoding. See docs/INTEGRATION.md for the Python client and limitations. Do not expose the unauthenticated development service directly to the internet.

## Engineering results and reproducibility

Historical prototype experiments on a restricted dataset (1,137 images in the cross-engine experiment) recorded a change from 60.81% to 75.42% exact-key accuracy, as documented in the original implementation. These are historical development measurements, not a production deployment claim or a result reproduced with this public distribution. The original dataset is not distributed. Only the exact reviewed historical model is eligible for inclusion; other models and training artifacts are blocked. The synthetic benchmark tests the same extraction architecture, but does not establish real-world accuracy. Run it locally to obtain actual metrics for this release.

## Agent integration

See [skills/brazilian-invoice-ocr/SKILL.md](skills/brazilian-invoice-ocr/SKILL.md). Agents can invoke the local CLI without sending images to another provider. Marketplace packaging and pricing are separate from this repository; no marketplace approval is claimed.

## Distribution

This is a technical portfolio distribution. No open-source license is granted at this time. Contact the maintainer for commercial licensing. See PRIVACY.md, MODEL_CARD.md and SECURITY.md.
