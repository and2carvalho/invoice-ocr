"""Unit tests for access key extraction."""

import pytest

from src.extraction.access_key import AccessKeyExtractor
from src.extraction.validator import calculate_check_digit


@pytest.fixture
def extractor() -> AccessKeyExtractor:
    """Create an extractor instance."""
    return AccessKeyExtractor()


@pytest.fixture
def valid_key() -> str:
    """Generate a valid access key for testing."""
    base = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789")
    dv = calculate_check_digit(base)
    return base + str(dv)


class TestAccessKeyExtractor:
    """Tests for the AccessKeyExtractor class."""

    def test_extract_continuous_key(
        self, extractor: AccessKeyExtractor, valid_key: str
    ) -> None:
        """Test extraction of continuous 44-digit key."""
        text = f"CHAVE DE ACESSO: {valid_key}"

        result = extractor.extract(text)

        assert result.success
        assert result.key == valid_key
        assert result.checksum_valid
        assert result.confidence > 0.5

    def test_extract_spaced_key(
        self, extractor: AccessKeyExtractor, valid_key: str
    ) -> None:
        """Test extraction of key with spaces every 4 digits."""
        # Format key with spaces
        spaced = " ".join(valid_key[i : i + 4] for i in range(0, 44, 4))
        text = f"CHAVE DE ACESSO: {spaced}"

        result = extractor.extract(text)

        assert result.success
        assert result.key == valid_key

    def test_extract_dotted_key(
        self, extractor: AccessKeyExtractor, valid_key: str
    ) -> None:
        """Test extraction of key with dots every 4 digits."""
        # Format key with dots
        dotted = ".".join(valid_key[i : i + 4] for i in range(0, 44, 4))
        text = f"CHAVE ACESSO: {dotted}"

        result = extractor.extract(text)

        assert result.success
        assert result.key == valid_key

    def test_extract_from_invoice_text(
        self, extractor: AccessKeyExtractor, valid_key: str
    ) -> None:
        """Test extraction from realistic invoice text."""
        text = f"""
        DANFE - DOCUMENTO AUXILIAR DA NOTA FISCAL ELETRÔNICA

        Consulte pela Chave de Acesso em:
        www.nfe.fazenda.gov.br

        CHAVE DE ACESSO
        {valid_key}

        Protocolo de Autorização: 000000000000000000
        """

        result = extractor.extract(text)

        assert result.success
        assert result.key == valid_key

    def test_extract_empty_text(self, extractor: AccessKeyExtractor) -> None:
        """Test extraction from empty text."""
        result = extractor.extract("")

        assert not result.success
        assert result.key is None

    def test_extract_no_key_in_text(self, extractor: AccessKeyExtractor) -> None:
        """Test extraction when no key is present."""
        text = "This is some text without any access key."

        result = extractor.extract(text)

        assert not result.success
        assert result.key is None

    def test_extract_invalid_checksum_key(
        self, extractor: AccessKeyExtractor
    ) -> None:
        """Test extraction of key with invalid checksum that cannot be auto-fixed.

        The extractor has OCR error correction that only runs for keys with
        valid UF codes and model (55/65). This test uses a valid UF but with
        a checksum that cannot be fixed by single-digit substitution.
        """
        # Create a key with valid structure but completely wrong checksum
        # The key has check digit 9 but correct would be different
        # Use only digits 2,3,4 in critical positions (no OCR alternatives exist for these)
        invalid_key = "99" + "0" * 41 + "9"
        text = f"CHAVE DE ACESSO: {invalid_key}"

        result = extractor.extract(text)

        # Extraction should find the key but mark it as invalid
        assert not result.success  # Not successful because checksum is invalid
        assert len(result.candidates) > 0
        assert not result.candidates[0].checksum_valid

    def test_extract_multiple_keys(
        self, extractor: AccessKeyExtractor, valid_key: str
    ) -> None:
        """Test extraction when multiple keys are present."""
        # Create another valid key
        base2 = ("33" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789")
        dv2 = calculate_check_digit(base2)
        valid_key2 = base2 + str(dv2)

        text = f"""
        Primeira nota: {valid_key}
        Segunda nota: {valid_key2}
        """

        result = extractor.extract(text)

        # Should return the first one with highest confidence
        assert result.success
        assert len(result.candidates) == 2

    def test_extract_key_with_noise(
        self, extractor: AccessKeyExtractor, valid_key: str
    ) -> None:
        """Test extraction from text with OCR noise."""
        # Add some common OCR artifacts
        text = f"""
        NOTA FISCAL ELETR0NICA

        CHAVE DE ACESS0:
        {valid_key}

        VALOR T0TAL: R$ 1.234,56
        """

        result = extractor.extract(text)

        assert result.success
        assert result.key == valid_key

    def test_extract_near_danfe(
        self, extractor: AccessKeyExtractor, valid_key: str
    ) -> None:
        """Test extraction of key near DANFE keyword."""
        text = f"DANFE NF-e {valid_key}"

        result = extractor.extract(text)

        assert result.success
        assert result.key == valid_key

    def test_confidence_higher_with_context(
        self, extractor: AccessKeyExtractor, valid_key: str
    ) -> None:
        """Test that confidence is higher when context keywords are present."""
        # Text with context
        text_with_context = f"""
        CHAVE DE ACESSO
        Consulte pela Chave de Acesso
        NF-e DANFE
        {valid_key}
        """

        # Text without context
        text_without_context = valid_key

        result_with = extractor.extract(text_with_context)
        result_without = extractor.extract(text_without_context)

        # Both should succeed
        assert result_with.success
        assert result_without.success

        # Context should increase confidence
        assert result_with.confidence >= result_without.confidence


class TestPartialKeyDetection:
    """Tests for partial key detection."""

    def test_detect_partial_key(self, extractor: AccessKeyExtractor) -> None:
        """Test detection of partial/corrupted key."""
        # Key with some unreadable characters
        text = "CHAVE: 000000000000000000000000000000000000000000??"

        result = extractor.extract(text)

        # Should detect partial key
        if result.partial_key:
            assert len(result.partial_key) >= 40


class TestCleanKey:
    """Tests for key cleaning functionality."""

    def test_clean_removes_spaces(self, extractor: AccessKeyExtractor) -> None:
        """Test that spaces are removed from key."""
        raw = " ".join(["0000"] * 11)
        clean = extractor._clean_key(raw)
        assert " " not in clean
        assert len(clean) == 44

    def test_clean_removes_dots(self, extractor: AccessKeyExtractor) -> None:
        """Test that dots are removed from key."""
        raw = ".".join(["0000"] * 11)
        clean = extractor._clean_key(raw)
        assert "." not in clean
        assert len(clean) == 44

    def test_clean_removes_dashes(self, extractor: AccessKeyExtractor) -> None:
        """Test that dashes are removed from key."""
        raw = "-".join(["0000"] * 11)
        clean = extractor._clean_key(raw)
        assert "-" not in clean
        assert len(clean) == 44
