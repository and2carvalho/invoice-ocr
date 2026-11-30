# Release checklist

- Run Ruff, strict Mypy, pytest and the release gate against the exact candidate commit. Generate and run synthetic smoke tests locally; no paid CI is required.
- Inspect all Git refs, tags, LFS objects, artifacts, logs, releases and secret/identifier patterns. The heuristic gate is not a certification.
- No historical invoice dataset, training samples, custom model binaries, governance context or detailed private benchmark files may enter this repository.
- Verify QR and both CLI profiles, review policy, error reporting and temporary cleanup. Validate real-data metrics privately with authorized data. Do not treat best-effort SIGALRM as a hard deadline.
- Review dependencies, license and intellectual-property authorization. Human approval before changing visibility or claiming marketplace readiness.
- Run `uv run --no-sync python scripts/public_release_gate.py --staged` before commit, then run it again on all reachable commits.
- Record exact versions, code SHA and limitations; report recovered candidates separately from accepted results.
