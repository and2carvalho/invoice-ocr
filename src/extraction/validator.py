"""Access key validation using module 11 algorithm."""

from dataclasses import dataclass

# Brazilian state codes (IBGE)
UF_CODES: dict[str, str] = {
    "11": "RO",
    "12": "AC",
    "13": "AM",
    "14": "RR",
    "15": "PA",
    "16": "AP",
    "17": "TO",
    "21": "MA",
    "22": "PI",
    "23": "CE",
    "24": "RN",
    "25": "PB",
    "26": "PE",
    "27": "AL",
    "28": "SE",
    "29": "BA",
    "31": "MG",
    "32": "ES",
    "33": "RJ",
    "35": "SP",
    "41": "PR",
    "42": "SC",
    "43": "RS",
    "50": "MS",
    "51": "MT",
    "52": "GO",
    "53": "DF",
}

# Invoice model codes
MODEL_CODES: dict[str, str] = {
    "55": "NF-e",
    "65": "NFC-e",
}


@dataclass
class AccessKeyComponents:
    """Components extracted from a 44-digit access key."""

    uf: str
    uf_name: str
    year_month: str
    cnpj: str
    model: str
    model_name: str
    series: str
    number: str
    emission_type: str
    code: str
    check_digit: int


@dataclass
class ValidationResult:
    """Result of access key validation."""

    is_valid: bool
    format_valid: bool
    checksum_valid: bool
    dv_expected: int | None = None
    dv_found: int | None = None
    components: AccessKeyComponents | None = None
    error: str | None = None


def calculate_check_digit(base: str) -> int:
    """
    Calculate the check digit using module 11 algorithm.

    The algorithm:
    1. Multiply each digit from right to left by weights 2,3,4,5,6,7,8,9 (repeating)
    2. Sum all products
    3. Divide by 11 and get the remainder
    4. If remainder < 2, DV = 0; otherwise DV = 11 - remainder

    Args:
        base: First 43 digits of the access key

    Returns:
        The calculated check digit (0-9)
    """
    if len(base) != 43:
        raise ValueError("Base must have exactly 43 digits")

    weights = [2, 3, 4, 5, 6, 7, 8, 9]
    total = 0

    for i, digit in enumerate(reversed(base)):
        total += int(digit) * weights[i % 8]

    remainder = total % 11
    return 0 if remainder < 2 else 11 - remainder


def extract_components(key: str) -> AccessKeyComponents:
    """
    Extract all components from a 44-digit access key.

    Access key structure (44 digits):
    - Positions 0-1 (2): UF code (IBGE state code)
    - Positions 2-5 (4): AAMM (year and month of emission)
    - Positions 6-19 (14): CNPJ of the issuer
    - Positions 20-21 (2): Model (55=NF-e, 65=NFC-e)
    - Positions 22-24 (3): Series
    - Positions 25-33 (9): Invoice number
    - Position 34 (1): Emission type
    - Positions 35-42 (8): Numeric code
    - Position 43 (1): Check digit (DV)

    Args:
        key: 44-digit access key string

    Returns:
        AccessKeyComponents with all extracted data
    """
    uf = key[0:2]
    year_month = key[2:6]
    cnpj = key[6:20]
    model = key[20:22]
    series = key[22:25]
    number = key[25:34]
    emission_type = key[34:35]
    code = key[35:43]
    check_digit = int(key[43])

    return AccessKeyComponents(
        uf=uf,
        uf_name=UF_CODES.get(uf, "Desconhecido"),
        year_month=year_month,
        cnpj=cnpj,
        model=model,
        model_name=MODEL_CODES.get(model, "Desconhecido"),
        series=series,
        number=number,
        emission_type=emission_type,
        code=code,
        check_digit=check_digit,
    )


def validate_access_key(key: str) -> ValidationResult:
    """
    Validate a Brazilian NF-e/NFC-e access key.

    Performs the following validations:
    1. Format: Must be exactly 44 numeric digits
    2. Checksum: Last digit must match module 11 calculation
    3. Components: UF and model codes should be valid

    Args:
        key: The access key string to validate

    Returns:
        ValidationResult with validation details
    """
    # Format validation
    if not key:
        return ValidationResult(
            is_valid=False,
            format_valid=False,
            checksum_valid=False,
            error="Chave de acesso vazia",
        )

    if len(key) != 44:
        return ValidationResult(
            is_valid=False,
            format_valid=False,
            checksum_valid=False,
            error=f"Chave deve ter 44 dígitos (encontrado: {len(key)})",
        )

    if not key.isdigit():
        return ValidationResult(
            is_valid=False,
            format_valid=False,
            checksum_valid=False,
            error="Chave deve conter apenas dígitos numéricos",
        )

    # Extract components
    components = extract_components(key)

    # Validate UF code
    if components.uf not in UF_CODES:
        return ValidationResult(
            is_valid=False,
            format_valid=True,
            checksum_valid=False,
            components=components,
            error=f"Código UF inválido: {components.uf}",
        )

    # Calculate expected check digit
    base = key[:43]
    dv_expected = calculate_check_digit(base)
    dv_found = components.check_digit

    checksum_valid = dv_expected == dv_found

    return ValidationResult(
        is_valid=checksum_valid,
        format_valid=True,
        checksum_valid=checksum_valid,
        dv_expected=dv_expected,
        dv_found=dv_found,
        components=components,
        error=None if checksum_valid else "Dígito verificador inválido",
    )


def is_valid_access_key(key: str) -> bool:
    """
    Quick check if an access key is valid.

    Args:
        key: The access key string to validate

    Returns:
        True if the key is valid, False otherwise
    """
    result = validate_access_key(key)
    return result.is_valid
