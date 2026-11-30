"""Unit tests for access key validation."""

import pytest

from src.extraction.validator import (
    calculate_check_digit,
    extract_components,
    is_valid_access_key,
    validate_access_key,
)


class TestCalculateCheckDigit:
    """Tests for the module 11 check digit calculation."""

    def test_calculate_check_digit_basic(self) -> None:
        """Test basic check digit calculation."""
        # A known valid key minus the check digit
        base = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789")
        dv = calculate_check_digit(base)
        assert isinstance(dv, int)
        assert 0 <= dv <= 9

    def test_calculate_check_digit_all_zeros(self) -> None:
        """Test with all zeros (edge case)."""
        base = "0" * 43
        dv = calculate_check_digit(base)
        assert dv == 0  # Sum is 0, remainder is 0, so DV is 0

    def test_calculate_check_digit_invalid_length(self) -> None:
        """Test with invalid length."""
        with pytest.raises(ValueError, match="43 digits"):
            calculate_check_digit("123")

        with pytest.raises(ValueError, match="43 digits"):
            calculate_check_digit("0" * 44)


class TestExtractComponents:
    """Tests for component extraction from access key."""

    def test_extract_components_nfe(self) -> None:
        """Test extraction of NF-e components."""
        # Example key: SP, March 2025, model 55 (NF-e)
        key = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789") + "0"

        components = extract_components(key)

        assert components.uf == "35"
        assert components.uf_name == "SP"
        assert components.year_month == "2503"
        assert components.cnpj == "0" * 13 + "1"
        assert components.model == "55"
        assert components.model_name == "NF-e"
        assert components.series == "001"
        assert components.number == "000000123"
        assert components.emission_type == "1"
        assert components.code == "23456789"
        assert components.check_digit == 0

    def test_extract_components_nfce(self) -> None:
        """Test extraction of NFC-e components."""
        # Model 65 (NFC-e)
        key = ("35" + "2503" + "0" * 13 + "1" + "65" + "001" + "000000123" + "1" + "23456789") + "0"

        components = extract_components(key)

        assert components.model == "65"
        assert components.model_name == "NFC-e"

    def test_extract_components_unknown_uf(self) -> None:
        """Test with unknown UF code."""
        key = ("99" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789") + "0"

        components = extract_components(key)

        assert components.uf == "99"
        assert components.uf_name == "Desconhecido"


class TestValidateAccessKey:
    """Tests for full access key validation."""

    def test_validate_empty_key(self) -> None:
        """Test validation of empty key."""
        result = validate_access_key("")

        assert not result.is_valid
        assert not result.format_valid
        assert result.error == "Chave de acesso vazia"

    def test_validate_short_key(self) -> None:
        """Test validation of key with wrong length."""
        result = validate_access_key("000000000000000000000000000000")

        assert not result.is_valid
        assert not result.format_valid
        assert "44 dígitos" in result.error

    def test_validate_non_numeric_key(self) -> None:
        """Test validation of key with non-numeric characters."""
        key = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789") + "A"

        result = validate_access_key(key)

        assert not result.is_valid
        assert not result.format_valid
        assert "dígitos numéricos" in result.error

    def test_validate_invalid_uf(self) -> None:
        """Test validation of key with invalid UF code."""
        key = ("99" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789") + "0"

        result = validate_access_key(key)

        assert not result.is_valid
        assert result.format_valid  # Format is valid, but UF is not
        assert "UF inválido" in result.error

    def test_validate_invalid_checksum(self) -> None:
        """Test validation of key with wrong check digit."""
        # Key with intentionally wrong check digit (9 instead of correct)
        key = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456788") + "9"

        result = validate_access_key(key)

        assert not result.is_valid
        assert result.format_valid
        assert not result.checksum_valid
        assert result.dv_found == 9
        assert result.dv_expected != 9

    def test_validate_valid_key_structure(self) -> None:
        """Test that a properly structured key passes format validation."""
        # We'll construct a key and calculate its proper check digit
        base = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789")
        dv = calculate_check_digit(base)
        key = base + str(dv)

        result = validate_access_key(key)

        assert result.format_valid
        assert result.checksum_valid
        assert result.is_valid
        assert result.components is not None
        assert result.components.uf == "35"


class TestIsValidAccessKey:
    """Tests for the quick validation helper."""

    def test_is_valid_with_invalid_key(self) -> None:
        """Test quick validation with invalid key."""
        assert not is_valid_access_key("")
        assert not is_valid_access_key("123")
        assert not is_valid_access_key("A" * 44)

    def test_is_valid_with_wrong_checksum(self) -> None:
        """Test quick validation with wrong checksum."""
        key = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456788") + "9"
        assert not is_valid_access_key(key)


class TestValidKeyGeneration:
    """Tests that verify we can generate and validate keys correctly."""

    @pytest.mark.parametrize(
        "uf,year_month,cnpj,model",
        [
            ("35", "2503", ("0" * 13 + "1"), "55"),  # SP, NF-e
            ("33", "2501", ("0" * 13 + "1"), "65"),  # RJ, NFC-e
            ("31", "2412", ("0" * 13 + "1"), "55"),  # MG, NF-e
        ],
    )
    def test_generate_and_validate_key(
        self, uf: str, year_month: str, cnpj: str, model: str
    ) -> None:
        """Test generating a key and validating it."""
        # Construct a key base
        series = "001"
        number = "000000001"
        emission_type = "1"
        code = "12345678"

        base = f"{uf}{year_month}{cnpj}{model}{series}{number}{emission_type}{code}"
        assert len(base) == 43

        # Calculate check digit
        dv = calculate_check_digit(base)
        key = base + str(dv)

        # Validate
        result = validate_access_key(key)

        assert result.is_valid, f"Key should be valid: {key}, error: {result.error}"
        assert result.components.uf == uf
        assert result.components.model == model
