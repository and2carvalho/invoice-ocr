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
    extract.add_argument("--profile", choices=("fast", "accurate"), default="fast")
    extract.add_argument("--paddle", action="store_true", help="Alias for the accurate profile")
    extract.add_argument("--allow-cloud-vision", action="store_true")
    validate = commands.add_parser("validate")
    validate.add_argument("key", nargs="?", help="Read from stdin when omitted")
    args = parser.parse_args()
    from .extraction.validator import validate_access_key

    if args.command == "validate":
        validation = validate_access_key(args.key or sys.stdin.read().strip())
        print(json.dumps({"success": validation.is_valid, "checksum_valid": validation.checksum_valid,
                          "error": validation.error}, ensure_ascii=False))
        return 0 if validation.is_valid else 2

    os.environ["ALLOW_CLOUD_VISION"] = "true" if args.allow_cloud_vision else "false"
    import logging

    import cv2
    import numpy as np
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
        def recognize(img: np.ndarray, psm: int) -> str:
            return str(pytesseract.image_to_string(
                img, lang=settings.tesseract_lang, config=f"--psm {psm or 6}",
                timeout=settings.tesseract_timeout_seconds))

        accurate = args.paddle or args.profile == "accurate"
        extractor = HybridExtractor(
            ocr_function=recognize,
            use_paddle=accurate,
            cross_engine_threshold=1.0 if accurate else None,
        )
        result = extractor.process(image, expected_cnpj=args.expected_cnpj)
        print(json.dumps({"success": result.success, "access_key": result.access_key,
                          "method": result.method.value, "checksum_valid": result.checksum_valid,
                          "confidence": result.confidence, "requires_review": result.requires_review,
                          "processing_time_ms": result.processing_time_ms,
                          "accepted": result.success and not result.requires_review,
                          "review_reason": result.review_reason,
                          "paddle_attempted": result.paddle_attempted,
                          "paddle_error": result.paddle_error}))
        return 0 if result.success and not result.requires_review else 2
    except (OSError, ValueError) as exc:
        print(json.dumps({"success": False, "accepted": False, "requires_review": True, "error": type(exc).__name__}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
