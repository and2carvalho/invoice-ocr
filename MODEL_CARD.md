# OCR model provenance

The original fine-tuned Tesseract model is eligible for inclusion only as the exact reviewed binary at `models/nfe_digits.traineddata`. Training used restricted research images and corresponding digit transcriptions. No original invoices, transcriptions or detailed benchmark rows are included. The upstream standard Portuguese Tesseract model remains the fallback. Optional PaddleOCR and QReader models retain their separate upstream licenses.

## Recorded local review

The maintainer supplied the output of `scripts/audit_model.py` on 2026-11-29. It reported the original integrity check passed and seven expected components were unpacked: LSTM weights, number/punctuation/word DAWGs, recoder, character set and version. All binary component pattern counts and decoded dictionary pattern counts were zero. The model SHA-256 is `b81fc2e24f08da85a591283bf2da485de196858debb7f13a68526b3bed835017`; size: 8,159,939 bytes.

The review detects explicit patterns, not all possible personal data or neural-network memorization. It is not a privacy certification. Distribution authorization must still be confirmed by the maintainer. The model binary has not been independently fetched or inspected by the assistant. No new training or public performance equivalence is claimed.

See [model reuse](docs/MODEL_REUSE.md). Report synthetic benchmark measurements separately from the historical research results.
