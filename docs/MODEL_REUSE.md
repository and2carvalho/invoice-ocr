# Reuse the original trained model (no retraining)

The historical model is an 8,159,939-byte Tesseract traineddata container. Its SHA-256 is recorded in the audit script from the original Git LFS pointer. The original LFS binary is not included in the public candidate. Never copy the old Git directory, training files or datasets.

## Inspect locally

Use your existing local original model (not the LFS pointer), with the Tesseract training tools available:

```bash
python scripts/audit_model.py /path/to/nfe_digits.traineddata
```

This verifies exact file integrity, unpacks the container in a temporary directory, checks common numeric/identifier patterns, and attempts to decode any dictionary components. It reports only counts, not matches. A pass is not a guarantee against memorization or non-pattern personal data. Review any unexpected component or finding before redistribution. See Tesseract's combine_tessdata and dawg2wordlist manuals.

## Use locally

After review, locate your Tesseract language directory using `tesseract --list-langs`. Copy the original model as `nfe.traineddata` there (on a standard Homebrew installation, `$(brew --prefix)/share/tessdata`):

```bash
cp /path/to/nfe_digits.traineddata "$(brew --prefix)/share/tessdata/nfe.traineddata"
tesseract --list-langs
TESSERACT_LANG=por+nfe invoice-ocr extract examples/synthetic-invoices/chunk_001/notas/demo_000.jpg
python scripts/benchmark.py --csv-dir examples/synthetic-invoices --tesseract-lang por+nfe
```

Run the same benchmark with `--tesseract-lang por` for comparison. The model stays outside the repository during review. Distribution requires a reviewed exact artifact and an explicit change to the release gate; do not bypass the gate with git add -f.

## Free local validation

```bash
make validate-local
```

GitHub Actions is manual only and not a prerequisite. No paid hosted CI or new training is required.
