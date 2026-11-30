# Model policy

The distribution uses upstream Portuguese Tesseract and optional PaddleOCR/QReader dependencies under their respective licenses. No custom weights, original training samples, real invoices, transcriptions or per-document results are included.

The maintainer evaluated a historical private fine-tuned Tesseract artifact locally. On a paired 100-document development sample, Portuguese Tesseract returned 10 exact keys versus 9 for the combined language; the latter also produced more incorrect candidates and higher latency. The private artifact is not eligible for distribution. This result does not establish that all versions or future specialized models are ineffective.

A prior pattern audit of that artifact was not a privacy certification. Retain historical research only in the authorized private environment. The release gate rejects all traineddata files and model binaries. See docs/MODEL_REUSE.md.
