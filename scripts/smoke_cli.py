"""Validate CLI contract with a generated image; no private data."""
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    image = root / "examples/synthetic-invoices/chunk_001/notas/demo_000.jpg"
    result = subprocess.run(
        [sys.executable, "-m", "src.cli", "extract", str(image), "--profile", "fast"],
        cwd=root, capture_output=True, text=True, check=False,
    )
    assert result.returncode in (0, 2), "Unexpected CLI exit"
    payload = json.loads(result.stdout)
    assert payload["success"], "No valid synthetic candidate"
    assert payload["checksum_valid"]
    assert len(payload["access_key"]) == 44
    assert payload["accepted"] == (payload["success"] and not payload["requires_review"])
    assert (result.returncode == 0) == payload["accepted"]
    print("Synthetic CLI contract passed")


if __name__ == "__main__":
    main()
