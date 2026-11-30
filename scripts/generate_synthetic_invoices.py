"""Generate deterministic, non-fiscal test images. No external data or services."""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

from src.extraction.validator import calculate_check_digit


def key_for(index: int, model: str = "65") -> str:
    # All-zero issuer is intentionally impossible as a real taxpayer identifier.
    base = "35" + "2501" + "0" * 14 + model + "001" + f"{index + 1:09d}" + "1" + "12345678"
    return base + str(calculate_check_digit(base))


def generate(output: Path, count: int, seed: int) -> None:
    rng = random.Random(seed)
    chunk = output / "chunk_001"
    images = chunk / "notas"
    images.mkdir(parents=True, exist_ok=True)
    with (chunk / "invoices_001.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["invoice_id", "access_key_44", "establishment_doc"], delimiter=";")
        writer.writeheader()
        for i in range(count):
            identifier = f"demo_{i:03d}"
            key = key_for(i, "55" if i % 2 else "65")
            canvas = np.full((700, 1000, 3), 255, dtype=np.uint8)
            cv2.putText(canvas, "SYNTHETIC DEMO - NOT A FISCAL DOCUMENT", (35, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            cv2.putText(canvas, "CHAVE DE ACESSO", (35, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
            cv2.putText(canvas, key[:22], (35, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
            cv2.putText(canvas, key[22:], (35, 245), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
            if i % 3 != 2:
                qr = cv2.QRCodeEncoder_create().encode(key)
                qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255,))
                qr = cv2.resize(qr, (300, 300), interpolation=cv2.INTER_NEAREST)
                canvas[310:610, 350:650] = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
            if i % 4 == 1:
                canvas = cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)
            elif i % 4 == 2:
                canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
            elif i % 4 == 3:
                h, w = canvas.shape[:2]
                transform = cv2.getRotationMatrix2D((w/2, h/2), rng.uniform(-5, 5), 0.9)
                canvas = cv2.warpAffine(canvas, transform, (w, h), borderValue=(255, 255, 255))
            if not cv2.imwrite(str(images / f"{identifier}.jpg"), canvas):
                raise OSError("Could not write synthetic image")
            writer.writerow({"invoice_id": identifier, "access_key_44": key, "establishment_doc": "0" * 14})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("examples/synthetic-invoices"))
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        parser.error("count must be between 1 and 1000")
    generate(args.output, args.count, args.seed)
