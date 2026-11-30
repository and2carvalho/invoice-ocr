"""Local invoice extraction; cloud vision is disabled unless explicitly requested."""
import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("image", type=Path)
    extract.add_argument("--expected-cnpj")
    extract.add_argument("--paddle", action="store_true")
    extract.add_argument("--allow-cloud-vision", action="store_true")
    validate = commands.add_parser("validate")
    validate.add_argument("key", nargs="?", help="Read from stdin when omitted")
    args = parser.parse_args()
    from .extraction.validator import validate_access_key

    if args.command == "validate":
        result = validate_access_key(args.key or sys.stdin.read().strip())
        print(json.dumps({"success": result.is_valid, "checksum_valid": result.checksum_valid,
                          "error": result.error}, ensure_ascii=False))
        return 0 if result.is_valid else 2

    os.environ["ALLOW_CLOUD_VISION"] = "true" if args.allow_cloud_vision else "false"
    import logging

    import cv2
    import pytesseract
    import structlog

    from .config import get_settings
    from .core.hybrid_extractor import HybridExtractor
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
    settings = get_settings()
    try:
        if args.image.stat().st_size > settings.max_image_size_mb * 1024 * 1024:
            raise ValueError("Image too large")
        image = cv2.imread(str(args.image))
        if image is None:
            raise ValueError("Unsupported or unreadable image")
        if args.expected_cnpj and (not args.expected_cnpj.isascii() or not args.expected_cnpj.isdigit() or len(args.expected_cnpj) > 14):
            raise ValueError("Invalid expected issuer format")
        extractor = HybridExtractor(
            ocr_function=lambda img, psm=6: pytesseract.image_to_string(
                img, lang=settings.tesseract_lang, config=f"--psm {psm or 6}",
                timeout=settings.tesseract_timeout_seconds),
            use_paddle=args.paddle,
        )
        result = extractor.process(image, expected_cnpj=args.expected_cnpj)
        print(json.dumps({"success": result.success, "access_key": result.access_key,
                          "method": result.method.value, "checksum_valid": result.checksum_valid,
                          "confidence": result.confidence, "requires_review": result.requires_review,
                          "processing_time_ms": result.processing_time_ms}))
        return 0 if result.success and not result.requires_review else 2
    except (OSError, ValueError) as exc:
        print(json.dumps({"success": False, "requires_review": True, "error": type(exc).__name__}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
