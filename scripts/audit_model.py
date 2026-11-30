"""Inspect original Tesseract model locally without printing possible identifiers."""
import argparse
import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ORIGINAL_SHA256 = "b81fc2e24f08da85a591283bf2da485de196858debb7f13a68526b3bed835017"
ORIGINAL_SIZE = 8159939
PATTERNS = (
    re.compile(rb"(?<!\d)\d{11,}(?!\d)"),
    re.compile(rb"(?<!\d)(?:\d{4}[ .-]){10}\d{4}(?!\d)"),
    re.compile(rb"(?<!\d)\d{3}\.\d{3}\.\d{3}-\d{2}(?!\d)"),
    re.compile(rb"(?<!\d)\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}(?!\d)"),
    re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
)
KNOWN_COMPONENTS = {
    "lstm", "lstm-unicharset", "lstm-recoder", "lstm-word-dawg",
    "lstm-number-dawg", "lstm-punc-dawg", "version", "config",
    "unicharset", "unicharambigs", "word-dawg", "number-dawg", "punc-dawg",
    "freq-dawg", "bigram-dawg", "user-patterns", "params-model",
}


def matches(data: bytes) -> int:
    return sum(len(list(pattern.finditer(data))) for pattern in PATTERNS)


def run(*args: str) -> bool:
    return subprocess.run(args, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, check=False).returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    data = args.model.read_bytes()
    if len(data) != ORIGINAL_SIZE or hashlib.sha256(data).hexdigest() != ORIGINAL_SHA256:
        print("BLOCK: file differs from the original recorded model or is an LFS pointer.")
        return 1
    print("Original model integrity: PASS")
    if not shutil.which("combine_tessdata"):
        print("INCOMPLETE: combine_tessdata unavailable")
        return 2
    problems = 0
    with tempfile.TemporaryDirectory(prefix="ocr-model-review-") as tmp:
        folder = Path(tmp)
        prefix = folder / "nfe."
        if not run("combine_tessdata", "-u", str(args.model.resolve()), str(prefix)):
            print("BLOCK: unable to unpack model")
            return 2
        components = sorted(folder.glob("nfe.*"))
        suffixes = {p.name.removeprefix("nfe.") for p in components}
        if not {"lstm", "lstm-unicharset", "lstm-recoder"} <= suffixes:
            print("BLOCK: missing expected LSTM components")
            problems += 1
        for component in components:
            suffix = component.name.removeprefix("nfe.")
            count = matches(component.read_bytes())
            print(f"Component: {suffix}, bytes={component.stat().st_size}, pattern_hits={count}")
            problems += count
            if suffix not in KNOWN_COMPONENTS:
                print("REVIEW: unexpected component")
                problems += 1
            if suffix.endswith("-dawg"):
                charset = folder / ("nfe.lstm-unicharset" if suffix.startswith("lstm-") else "nfe.unicharset")
                decoded = folder / f"{suffix}.words"
                if not shutil.which("dawg2wordlist") or not charset.exists() or not run("dawg2wordlist", str(charset), str(component), str(decoded)) or not decoded.exists():
                    print("INCOMPLETE: dictionary could not be decoded")
                    problems += 1
                else:
                    count = matches(decoded.read_bytes())
                    print(f"Decoded dictionary pattern_hits={count}")
                    problems += count
    print("REVIEW REQUIRED" if problems else "PASS: no matching patterns in inspected components")
    print("Limit: this is not a test for neural-network memorization or a privacy certification.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
