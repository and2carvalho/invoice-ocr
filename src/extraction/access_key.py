"""Access key extraction from OCR text using multiple heuristics."""

import re
from dataclasses import dataclass, field
from typing import TypedDict

from .validator import UF_CODES, ValidationResult, validate_access_key

# OCR character substitution map (common OCR errors)
# Extended based on real invoice OCR analysis
OCR_CHAR_MAP = {
    # O-like characters → 0
    'O': '0',
    'o': '0',
    'D': '0',
    'Q': '0',
    'C': '0',  # Sometimes C looks like 0
    # 1-like characters → 1
    'I': '1',
    'l': '1',
    '|': '1',
    'i': '1',
    'J': '1',  # J can be misread as 1
    '!': '1',
    # 2-like characters → 2
    'Z': '2',
    'z': '2',
    # 4-like characters → 4
    'A': '4',
    'h': '4',  # lowercase h sometimes
    # 5-like characters → 5
    'S': '5',
    's': '5',
    # 6-like characters → 6
    'G': '6',
    'b': '6',
    # 7-like characters → 7
    'T': '7',
    'Y': '7',
    # 8-like characters → 8
    'B': '8',
    'R': '8',  # R can be misread as 8
    # 9-like characters → 9
    'g': '9',
    'q': '9',
    # Characters to remove
    ' ': '',
    '.': '',
    '-': '',
    '\n': '',
    '/': '',
    '\\': '',
}


def fix_ocr_errors(text: str) -> str:
    """
    Fix common OCR errors in numeric strings.

    Replaces commonly misread characters with their likely numeric equivalents.
    """
    result = []
    for char in text:
        if char.isdigit():
            result.append(char)
        elif char in OCR_CHAR_MAP:
            result.append(OCR_CHAR_MAP[char])
        # Skip other characters
    return ''.join(result)


def try_fix_checksum_errors(key: str) -> tuple[str | None, ValidationResult | None]:
    """
    Try to fix single-digit OCR errors that cause checksum failure.

    Only applies fix if the key looks structurally valid (valid UF code and model).
    This conservative approach prevents false positives from random number sequences.

    Returns tuple of (corrected_key, validation_result) or (None, None).
    """
    initial_validation = validate_access_key(key)
    if initial_validation.is_valid:
        return key, initial_validation

    # Only try to fix keys that look structurally valid
    # Must have a valid UF code (first 2 digits)
    uf = key[:2]
    if uf not in UF_CODES:
        return None, None

    # Must have a valid model (position 20-21 should be 55 or 65)
    model = key[20:22]
    if model not in ("55", "65"):
        return None, None

    # Conservative OCR confusions - only common high-confidence substitutions
    digit_alternatives = {
        '0': ['8', '6'],
        '1': ['7'],
        '5': ['6'],
        '6': ['0', '5'],
        '7': ['1'],
        '8': ['0'],
        '9': ['0'],
    }

    # Only try changing positions in the latter part of the key (less critical data)
    # Positions 25-42 are nNF (9 digits), tpEmis (1 digit), cNF (8 digits)
    for pos in range(25, 43):
        original_digit = key[pos]
        alternatives = digit_alternatives.get(original_digit, [])

        for alt in alternatives:
            test_key = key[:pos] + alt + key[pos + 1:]
            test_validation = validate_access_key(test_key)
            if test_validation.is_valid:
                return test_key, test_validation

    return None, None


@dataclass
class ExtractedKey:
    """Represents an extracted access key candidate."""

    value: str
    confidence: float
    checksum_valid: bool
    pattern_used: str
    context_score: float = 0.0
    raw_match: str = ""


@dataclass
class ExtractionResult:
    """Result of access key extraction."""

    success: bool
    key: str | None = None
    confidence: float = 0.0
    checksum_valid: bool = False
    candidates: list[ExtractedKey] = field(default_factory=list)
    partial_key: str | None = None
    invalid_positions: list[int] = field(default_factory=list)


class PartialKey(TypedDict, total=False):
    key: str
    invalid_positions: list[int]


class AccessKeyExtractor:
    """
    Extracts access keys from OCR text using multiple patterns and heuristics.

    The extractor tries multiple regex patterns to find potential 44-digit
    access keys, then validates them and calculates confidence scores.
    """

    # Common patterns for access key in Brazilian invoices
    # Ordered by specificity (most specific first)
    PATTERNS: list[tuple[str, str, float]] = [
        # Pattern with "CHAVE DE ACESSO" label followed by formatted key (allowing OCR errors)
        (
            r"CHAVE\s*(?:DE\s*)?ACESSO[:\s]*"
            r"([\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4}[\s\.]+[\dODIlSBGQCJRYoiszgbqhA|!]{4})",
            "chave_acesso_formatted",
            1.0,
        ),
        # CHAVE DE ACESSO followed by key on next line(s) - handles line breaks
        (
            r"CHAVE\s*(?:DE\s*)?ACESSO[:\s]*\n?([\dODIlSBGQ\s\.]{30,50})\n?([\dODIlSBGQ\s\.]{10,20})?",
            "chave_acesso_multiline",
            0.95,
        ),
        # "Consulte pela Chave de Acesso" pattern (more flexible)
        (
            r"[Cc]onsulte\s+pela\s+[Cc]have\s+de\s+[Aa]cesso.*?"
            r"([\dODIlSBGQCJRYoiszgbqhA|!][\dODIlSBGQ\s\.]{50,70})",
            "consulte_pela_chave",
            0.9,
        ),
        # Continuous 44 digits after "CHAVE" keyword (allowing OCR errors)
        (
            r"CHAVE\s*(?:DE\s*)?ACESSO[:\s]*([\dODIlSBGQCJRYoiszgbqhA|!]{44})",
            "chave_acesso_continuous",
            0.95,
        ),
        # Key with spaces every 4 digits (without label) - allowing OCR errors
        (
            r"([\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4})",
            "spaced_4digits",
            0.7,
        ),
        # Key with dots every 4 digits
        (
            r"([\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4}\.[\dODIlSBGQCJRYoiszgbqhA|!]{4})",
            "dotted_4digits",
            0.7,
        ),
        # Key split in two lines (common in receipts) - 20-24 digits + 20-24 digits
        (
            r"([\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4})\s*\n\s*([\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4}\s+[\dODIlSBGQCJRYoiszgbqhA|!]{4})",
            "split_two_lines",
            0.8,
        ),
        # Near DANFE or NFe/NFCe keywords (allowing OCR errors)
        (
            r"(?:DANFE|NFCe|NFC-e|NFe|NF-e).*?([\dODIlSBGQCJRYoiszgbqhA|!]{44})",
            "near_danfe",
            0.6,
        ),
        # Any 44 consecutive digits (fallback)
        (
            r"(\d{44})",
            "continuous_44",
            0.4,
        ),
        # Fallback: 44 chars that could be digits with OCR errors
        (
            r"([\dODIlSBGQCJRYoiszgbqhA|!]{44})",
            "continuous_44_ocr",
            0.3,
        ),
    ]

    # Context keywords that increase confidence
    CONTEXT_KEYWORDS = [
        "chave",
        "acesso",
        "consulte",
        "nfe",
        "nfce",
        "danfe",
        "fiscal",
        "nota",
        "documento",
        "auxiliar",
    ]

    def __init__(self) -> None:
        """Initialize the extractor with compiled patterns."""
        self._compiled_patterns = [
            (re.compile(pattern, re.IGNORECASE | re.DOTALL), name, strength)
            for pattern, name, strength in self.PATTERNS
        ]

    def extract(self, text: str) -> ExtractionResult:
        """
        Extract access keys from OCR text.

        Args:
            text: OCR extracted text

        Returns:
            ExtractionResult with the best candidate and alternatives
        """
        if not text or not text.strip():
            return ExtractionResult(success=False)

        candidates: list[ExtractedKey] = []
        seen_keys: set[str] = set()

        # Try each pattern
        for compiled_pattern, pattern_name, pattern_strength in self._compiled_patterns:
            matches = compiled_pattern.findall(text)

            for match in matches:
                # Handle tuple matches (from patterns with multiple groups)
                if isinstance(match, tuple):
                    # Concatenate all groups
                    match = ''.join(m for m in match if m)

                # Clean the match (remove spaces and dots)
                clean_key = self._clean_key(match)

                # Apply OCR error correction
                clean_key = fix_ocr_errors(clean_key)

                # Skip if not 44 digits
                if len(clean_key) != 44:
                    continue

                if not clean_key.isdigit():
                    continue

                # Skip duplicates
                if clean_key in seen_keys:
                    continue
                seen_keys.add(clean_key)

                # Validate the key
                validation = validate_access_key(clean_key)

                # Calculate context score
                raw_match_str = match if isinstance(match, str) else str(match)
                context_score = self._calculate_context_score(text, raw_match_str)

                # Calculate final confidence
                confidence = self._calculate_confidence(
                    checksum_valid=validation.is_valid,
                    pattern_strength=pattern_strength,
                    context_score=context_score,
                    components=validation.components,
                )

                candidates.append(
                    ExtractedKey(
                        value=clean_key,
                        confidence=confidence,
                        checksum_valid=validation.is_valid,
                        pattern_used=pattern_name,
                        context_score=context_score,
                        raw_match=raw_match_str[:60],
                    )
                )

        # Also try to find keys by joining consecutive lines
        candidates.extend(self._extract_from_joined_lines(text, seen_keys))

        # Try to fix checksum errors for invalid candidates
        fixed_candidates: list[ExtractedKey] = []
        for candidate in candidates:
            if not candidate.checksum_valid:
                fixed_key, fixed_validation = try_fix_checksum_errors(candidate.value)
                if fixed_key and fixed_validation and fixed_validation.is_valid:
                    if fixed_key not in seen_keys:
                        seen_keys.add(fixed_key)
                        fixed_candidates.append(
                            ExtractedKey(
                                value=fixed_key,
                                confidence=candidate.confidence * 0.9,  # Slight penalty
                                checksum_valid=True,
                                pattern_used=f"{candidate.pattern_used}_fixed",
                                context_score=candidate.context_score,
                                raw_match=f"fixed:{candidate.raw_match[:50]}",
                            )
                        )

        candidates.extend(fixed_candidates)

        # Sort by validity first, then confidence (descending)
        candidates.sort(key=lambda x: (not x.checksum_valid, -x.confidence))

        if not candidates:
            # Try to find partial key
            partial = self._find_partial_key(text)
            return ExtractionResult(
                success=False,
                partial_key=partial.get("key"),
                invalid_positions=partial.get("invalid_positions", []),
            )

        best = candidates[0]
        return ExtractionResult(
            success=best.checksum_valid and best.confidence >= 0.5,
            key=best.value if best.checksum_valid else None,
            confidence=best.confidence,
            checksum_valid=best.checksum_valid,
            candidates=candidates,
        )

    def _extract_from_joined_lines(
        self, text: str, seen_keys: set[str]
    ) -> list[ExtractedKey]:
        """
        Try to extract keys by joining consecutive lines.

        Some receipts have the key split across multiple lines.
        Extended to handle more split patterns (e.g., 34+10, 24+20).
        """
        candidates: list[ExtractedKey] = []
        lines = text.split('\n')

        for i, line in enumerate(lines):
            # Look for lines that start with digits and could be part of a key
            digits_in_line = fix_ocr_errors(self._clean_key(line))

            # Extended range: 10-40 digits to catch more split patterns
            if 10 <= len(digits_in_line) <= 40:
                combined = digits_in_line

                # Try joining with next 1-3 lines
                for j in range(1, min(4, len(lines) - i)):
                    next_line = lines[i + j]
                    next_digits = fix_ocr_errors(self._clean_key(next_line))

                    if next_digits:
                        combined += next_digits

                        if len(combined) >= 44:
                            # Take first 44 digits
                            key = combined[:44]

                            if key not in seen_keys and key.isdigit():
                                seen_keys.add(key)
                                validation = validate_access_key(key)

                                if validation.is_valid:
                                    candidates.append(
                                        ExtractedKey(
                                            value=key,
                                            confidence=0.7,
                                            checksum_valid=True,
                                            pattern_used="joined_lines",
                                            context_score=0.5,
                                            raw_match=f"{line[:30]}...+{next_line[:30]}...",
                                        )
                                    )
                                else:
                                    # Try to fix checksum errors
                                    fixed_key, fixed_validation = try_fix_checksum_errors(key)
                                    if fixed_key and fixed_validation and fixed_validation.is_valid:
                                        if fixed_key not in seen_keys:
                                            seen_keys.add(fixed_key)
                                            candidates.append(
                                                ExtractedKey(
                                                    value=fixed_key,
                                                    confidence=0.65,
                                                    checksum_valid=True,
                                                    pattern_used="joined_lines_fixed",
                                                    context_score=0.4,
                                                    raw_match=f"fixed:{line[:25]}+{next_line[:25]}",
                                                )
                                            )
                            break

        return candidates

    def _clean_key(self, raw: str) -> str:
        """Remove formatting characters from key."""
        return re.sub(r"[\s\.\-]", "", raw)

    def _calculate_context_score(self, text: str, match: str) -> float:
        """
        Calculate how much context supports this being a valid key.

        Looks for relevant keywords near the match.
        """
        # Get surrounding text (500 chars before the match)
        match_pos = text.find(match)
        if match_pos == -1:
            return 0.0

        start = max(0, match_pos - 500)
        context = text[start : match_pos + len(match)].lower()

        # Count keyword occurrences
        keyword_count = sum(1 for kw in self.CONTEXT_KEYWORDS if kw in context)

        # Normalize to 0-1 range (max 5 keywords = 1.0)
        return min(keyword_count / 5.0, 1.0)

    def _calculate_confidence(
        self,
        checksum_valid: bool,
        pattern_strength: float,
        context_score: float,
        components: object | None,
    ) -> float:
        """
        Calculate overall confidence score.

        Weights:
        - Checksum valid: 50% (most important)
        - Pattern strength: 20%
        - Context score: 20%
        - Component validation: 10%
        """
        score = 0.0

        # Checksum is the most important factor
        if checksum_valid:
            score += 0.5

        # Pattern strength
        score += pattern_strength * 0.2

        # Context clues
        score += context_score * 0.2

        # Component validation (valid UF, valid model)
        if components:
            component_score = 0.0
            if hasattr(components, "uf") and components.uf in UF_CODES:
                component_score += 0.5
            if hasattr(components, "model") and components.model in ("55", "65"):
                component_score += 0.5
            score += component_score * 0.1

        return min(score, 1.0)

    def _find_partial_key(self, text: str) -> PartialKey:
        """
        Try to find a partial key when no complete key is found.

        Useful for providing feedback about nearly-readable keys.
        """
        # Look for sequences that are close to 44 digits
        pattern = re.compile(r"(\d[\d\s\.\-\?]{40,50})", re.IGNORECASE)
        matches = pattern.findall(text)

        for match in matches:
            clean = re.sub(r"[\s\.\-]", "", match)

            # If close to 44 characters (allowing some ? or unreadable chars)
            if 40 <= len(clean) <= 48:
                # Find positions of non-digit characters
                invalid_positions = [i for i, c in enumerate(clean) if not c.isdigit()]

                # Pad or truncate to 44
                if len(clean) < 44:
                    clean = clean.ljust(44, "?")
                elif len(clean) > 44:
                    clean = clean[:44]

                return {
                    "key": clean,
                    "invalid_positions": invalid_positions,
                }

        return {}
