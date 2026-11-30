"""Fail closed on obvious sensitive artifacts in all reachable Git commits.

Heuristic only; does not replace manual privacy review, external secret scanning,
LFS inspection or checking server-side hidden refs/artifacts. Never print values.
"""
import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import PurePosixPath

APPROVED_MODEL = "models/nfe_digits.traineddata"
APPROVED_MODEL_SHA256 = "b81fc2e24f08da85a591283bf2da485de196858debb7f13a68526b3bed835017"
APPROVED_MODEL_SIZE = 8159939


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="also audit the index before committing")
    args = parser.parse_args()
    prohibited = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".pdf", ".traineddata", ".csv", ".zip", ".pt", ".onnx", ".pb"}
    secret = re.compile(rb"(?:gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
    fiscal = re.compile(rb"(?<!\d)\d{11,}(?!\d)")
    grouped = re.compile(rb"(?<!\d)(?:\d{4}[ .-]){10}\d{4}(?!\d)")
    seen = set()
    findings = []
    commits = git("rev-list", "--all").splitlines()
    refs = list(commits)
    if args.staged:
        refs.append(git("write-tree").strip())
    checked_model_blobs = set()
    for commit in refs:
        for entry in git("ls-tree", "-rz", commit.decode()).split(b"\0"):
            if not entry:
                continue
            metadata, path = entry.split(b"\t", 1)
            mode, kind, sha = metadata.split()
            name = path.decode("utf-8", errors="replace")
            p = PurePosixPath(name)
            if name == APPROVED_MODEL and mode == b"100644" and kind == b"blob":
                if sha not in checked_model_blobs:
                    checked_model_blobs.add(sha)
                    data = git("cat-file", "blob", sha.decode())
                    if len(data) != APPROVED_MODEL_SIZE or hashlib.sha256(data).hexdigest() != APPROVED_MODEL_SHA256:
                        findings.append((name, "model integrity mismatch; not the reviewed binary"))
                    else:
                        print("Approved model artifact: exact SHA-256 and size match")
                continue
            if mode in (b"120000", b"160000") or p.suffix.lower() in prohibited or p.parts[0] in {"csv", "training"} or (p.parts[0] == "models" and name != "models/README.md") or (p.name.startswith(".env") and p.name != ".env.example"):
                findings.append((name, "prohibited artifact or path"))
                continue
            if kind != b"blob" or sha in seen:
                continue
            seen.add(sha)
            data = git("cat-file", "blob", sha.decode())
            if b"\0" in data or data.startswith(b"version https://git-lfs.github.com/spec/v1"):
                findings.append((name, "binary or LFS pointer"))
                continue
            if secret.search(data):
                findings.append((name, "credential pattern"))
            if any(set(m.group()) != {48} for m in fiscal.finditer(data)) or grouped.search(data):
                findings.append((name, "long numeric literal or grouped fiscal-key pattern"))
    for name, reason in sorted(set(findings)):
        print(f"BLOCK {name}: {reason}")
    print(f"Checked {len(commits)} reachable commits, {len(seen)} unique text blobs, {len(checked_model_blobs)} model blobs. Findings: {len(set(findings))}.")
    return bool(findings)


if __name__ == "__main__":
    sys.exit(main())
