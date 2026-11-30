---
name: brazilian-invoice-ocr
description: Extract or structurally validate the 44-digit access key of Brazilian NF-e/NFC-e invoice images using the local invoice-ocr CLI.
---

# Brazilian invoice OCR

Use when a user asks to read a Brazilian invoice image or validate an access key. Do not claim this verifies fiscal authorization, authenticity or payment.

## Setup

Install invoice-ocr from the reviewed distribution and install native Tesseract (Portuguese) and zbar. See repository README. No API keys are required for the local path.

## Execute

1. Confirm the user has authorized access to the specific local image. Never scan unrelated files.
2. Run `invoice-ocr extract "<image-path>"` using a safely passed argument, not shell interpolation of untrusted text. Optionally use `--expected-cnpj` if the user has provided the expected issuer. Use `--profile fast` by default; use `--profile accurate` only when local PaddleOCR is installed and the user accepts potentially much longer processing.
3. Parse JSON from stdout. Return the result only to the authorized user. If accepted is false, success is false or requires_review is true, request human verification; do not guess missing digits.
4. For validation only, pass the key through stdin to `invoice-ocr validate` rather than putting it in shell history.
5. Do not send the image or key to cloud tools, open fiscal lookup URLs, persist it, or use it as training data unless the user explicitly authorizes that separate action. Never enable cloud vision by default.

This is a local agent skill integration, not a verified marketplace package.
