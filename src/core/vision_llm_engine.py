"""
Vision LLM engine for access key extraction (layer 4).

Last-resort fallback when QR, Tesseract, and PaddleOCR all fail.
Supports multiple backends:
  - Groq (Llama 4 Scout) — free, no credit card required
  - Gemini Flash — free tier but requires billing setup

Uses vision capabilities to read the 44-digit access key from
challenging invoice images (blur, perspective, low contrast).
"""

import base64
import os
import re
import time

import cv2
import numpy as np
import structlog

from ..extraction.access_key import AccessKeyExtractor
from ..extraction.validator import validate_access_key

logger = structlog.get_logger()

EXTRACTION_PROMPT = """Analise esta imagem de uma nota fiscal brasileira (NF-e ou NFC-e).

Extraia APENAS a chave de acesso de 44 dígitos numéricos.

A chave de acesso geralmente aparece:
- Abaixo do texto "Consulte pela Chave de Acesso"
- Formatada em grupos de 4 dígitos: XXXX XXXX XXXX XXXX XXXX XXXX XXXX XXXX XXXX XXXX XXXX
- Também pode estar em uma única linha contínua de 44 dígitos

Responda APENAS com os 44 dígitos, sem espaços, sem texto adicional.
Se não conseguir identificar a chave, responda: NONE"""


class VisionLLMEngine:
    """
    Vision LLM-based access key extractor.

    Tries Groq (free) first, falls back to Gemini if configured.
    """

    def __init__(
        self,
        groq_api_key: str = "",
        gemini_api_key: str = "",
        groq_model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
        gemini_model: str = "gemini-2.0-flash",
    ):
        self._groq_client = None
        self._gemini_client = None
        self._available = None
        self._backend = None  # "groq" or "gemini"

        self._groq_api_key = groq_api_key
        self._gemini_api_key = gemini_api_key
        self.groq_model = groq_model
        self.gemini_model = gemini_model
        self.extractor = AccessKeyExtractor()

    def _resolve_groq_key(self) -> str:
        if self._groq_api_key:
            return self._groq_api_key
        return os.environ.get("GROQ_API_KEY") or ""

    def _resolve_gemini_key(self) -> str:
        if self._gemini_api_key:
            return self._gemini_api_key
        return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""

    @property
    def available(self) -> bool:
        """Check if any vision LLM backend is configured."""
        if self._available is not None:
            return self._available

        # Try Groq first (free, no credit card)
        if self._resolve_groq_key():
            try:
                import groq  # noqa: F401
                self._available = True
                self._backend = "groq"
                return True
            except ImportError:
                pass

        # Fall back to Gemini
        if self._resolve_gemini_key():
            try:
                import google.genai  # noqa: F401
                self._available = True
                self._backend = "gemini"
                return True
            except ImportError:
                pass

        self._available = False
        logger.info("Vision LLM not available: no GROQ_API_KEY or GEMINI_API_KEY configured")
        return False

    def extract(self, image: np.ndarray) -> dict:
        """Extract access key from image using vision LLM."""
        if not self.available:
            return self._empty_result(0, error="No vision LLM configured")

        if self._backend == "groq":
            return self._extract_groq(image)
        elif self._backend == "gemini":
            return self._extract_gemini(image)

        return self._empty_result(0, error="No backend available")

    def _extract_groq(self, image: np.ndarray) -> dict:
        """Extract using Groq (Llama 4 Scout)."""
        t0 = time.time()

        try:
            if self._groq_client is None:
                from groq import Groq
                self._groq_client = Groq(api_key=self._resolve_groq_key())
                logger.info("Groq client initialized", model=self.groq_model)

            # Encode image as base64 JPEG
            _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            image_b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")

            response = self._groq_client.chat.completions.create(
                model=self.groq_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_b64}",
                                },
                            },
                            {
                                "type": "text",
                                "text": EXTRACTION_PROMPT,
                            },
                        ],
                    }
                ],
                temperature=0.0,
                max_completion_tokens=100,
            )

            elapsed_ms = int((time.time() - t0) * 1000)
            text = response.choices[0].message.content.strip()

            return self._parse_response(text, elapsed_ms, "groq_llama4")

        except Exception as e:
            elapsed_ms = int((time.time() - t0) * 1000)
            logger.error("Groq extraction failed", error=str(e))
            return self._empty_result(elapsed_ms, error=str(e))

    def _extract_gemini(self, image: np.ndarray) -> dict:
        """Extract using Gemini Flash."""
        t0 = time.time()

        try:
            if self._gemini_client is None:
                from google import genai
                self._gemini_client = genai.Client(api_key=self._resolve_gemini_key())
                logger.info("Gemini client initialized", model=self.gemini_model)

            from google.genai import types

            _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            image_bytes = buffer.tobytes()

            response = self._gemini_client.models.generate_content(
                model=self.gemini_model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    EXTRACTION_PROMPT,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=100,
                ),
            )

            elapsed_ms = int((time.time() - t0) * 1000)
            text = response.text.strip()

            return self._parse_response(text, elapsed_ms, "gemini_flash")

        except Exception as e:
            elapsed_ms = int((time.time() - t0) * 1000)
            logger.error("Gemini extraction failed", error=str(e))
            return self._empty_result(elapsed_ms, error=str(e))

    def _parse_response(self, text: str, elapsed_ms: int, method: str) -> dict:
        """Parse LLM response and extract access key."""
        if text == "NONE" or not text:
            return self._empty_result(elapsed_ms)

        digits = re.sub(r"[^0-9]", "", text)

        if len(digits) < 44:
            logger.debug("Vision LLM returned insufficient digits",
                         digits_count=len(digits), raw=text[:100], method=method)
            return self._empty_result(elapsed_ms)

        key = digits[:44]
        validation = validate_access_key(key)

        return {
            "success": validation.is_valid,
            "key": key,
            "confidence": 0.95 if validation.is_valid else 0.5,
            "checksum_valid": validation.is_valid,
            "time_ms": elapsed_ms,
            "method": method,
            "uf": getattr(validation.components, "uf", None) if validation.components else None,
            "uf_name": getattr(validation.components, "uf_name", None) if validation.components else None,
            "model": getattr(validation.components, "model", None) if validation.components else None,
            "cnpj": getattr(validation.components, "cnpj", None) if validation.components else None,
        }

    def _empty_result(self, time_ms: int, error: str | None = None) -> dict:
        return {
            "success": False,
            "key": None,
            "confidence": 0.0,
            "checksum_valid": False,
            "time_ms": time_ms,
            "method": "vision_llm",
            "error": error,
        }
