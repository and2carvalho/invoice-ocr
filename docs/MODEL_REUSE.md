# Original fine-tuned OCR model

The maintainer's local audit passed for the historical 8,159,939-byte Tesseract model, including inspection of the decoded word, number and punctuation dictionaries. The gate now permits only the original binary with the recorded SHA-256 at `models/nfe_digits.traineddata`. No other model, training dataset, Git LFS pointer or source repository history should be copied. The pattern inspection is not a proof against memorization.

## Add the exact model to this separate repository

With distribution authorization, from the root of the new repository:

```bash
python3 scripts/audit_model.py /path/to/original/nfe_digits.traineddata
cp /path/to/original/nfe_digits.traineddata models/nfe_digits.traineddata
git add models/nfe_digits.traineddata
python3 scripts/public_release_gate.py --staged
git commit -m "feat: include reviewed original OCR model"
python3 scripts/public_release_gate.py
git push origin main
```

The gate validates byte length and SHA-256 for the exact allowed path and rejects all other model binaries. The file is a normal Git blob, not Git LFS. Confirm no old LFS attributes are active for this path before committing.

## Install locally

Locate the language directory with `tesseract --list-langs`. On a standard Homebrew installation:

```bash
cp models/nfe_digits.traineddata "$(brew --prefix)/share/tessdata/nfe.traineddata"
tesseract --list-langs
TESSERACT_LANG=por+nfe make validate-local
python scripts/benchmark.py --csv-dir examples/synthetic-invoices --tesseract-lang por+nfe
```

Docker checks the exact digest at build time and automatically uses por+nfe if the reviewed file is included. Set TESSERACT_LANG explicitly if you need a different configuration. Without the optional model, the default is por.

GitHub Actions is optional and manual only. Local validation requires no hosted runner or new training. The historical performance is not a substitute for a fresh synthetic benchmark.
