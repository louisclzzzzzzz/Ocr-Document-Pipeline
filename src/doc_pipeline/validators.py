from __future__ import annotations

import re
from datetime import date, datetime

from doc_pipeline.models import ValidationResult

# ---------------------------------------------------------------------------
# IBAN
# ---------------------------------------------------------------------------

_IBAN_LENGTHS: dict[str, int] = {
    "AL": 28, "AD": 24, "AT": 20, "AZ": 28, "BE": 16, "BH": 22,
    "BA": 20, "BR": 29, "BG": 22, "CR": 22, "HR": 21, "CY": 28,
    "CZ": 24, "DK": 18, "DO": 28, "EE": 20, "FO": 18, "FI": 18,
    "FR": 27, "GE": 22, "DE": 22, "GI": 23, "GR": 27, "GL": 18,
    "GT": 28, "HU": 28, "IS": 26, "IE": 22, "IL": 23, "IT": 27,
    "JO": 30, "KZ": 20, "KW": 30, "LV": 21, "LB": 28, "LI": 21,
    "LT": 20, "LU": 20, "MK": 19, "MT": 31, "MR": 27, "MU": 30,
    "MD": 24, "MC": 27, "ME": 22, "NL": 18, "NO": 15, "PK": 24,
    "PS": 29, "PL": 28, "PT": 25, "QA": 29, "RO": 24, "SM": 27,
    "SA": 24, "RS": 22, "SK": 24, "SI": 19, "ES": 24, "SE": 24,
    "CH": 21, "TN": 24, "TR": 26, "AE": 23, "GB": 22, "VG": 24,
}


def validate_iban(iban: str) -> ValidationResult:
    raw = iban.replace(" ", "").replace("-", "").upper()

    if len(raw) < 4:
        return ValidationResult(is_valid=False, score=0.0, errors=["IBAN trop court"])

    country = raw[:2]
    expected = _IBAN_LENGTHS.get(country)
    errors: list[str] = []

    if expected and len(raw) != expected:
        errors.append(
            f"Longueur IBAN incorrecte pour {country} : attendu {expected}, obtenu {len(raw)}"
        )

    rearranged = raw[4:] + raw[:4]
    numeric = ""
    for ch in rearranged:
        if ch.isdigit():
            numeric += ch
        elif ch.isalpha():
            numeric += str(ord(ch) - ord("A") + 10)
        else:
            errors.append(f"Caractère invalide dans IBAN : {ch!r}")
            return ValidationResult(is_valid=False, score=0.0, errors=errors)

    if int(numeric) % 97 != 1:
        errors.append("Checksum mod-97 invalide")
        return ValidationResult(is_valid=False, score=0.2, errors=errors)

    score = 1.0 if not errors else 0.7
    return ValidationResult(is_valid=len(errors) == 0, score=score, errors=errors)


# ---------------------------------------------------------------------------
# Dates françaises
# ---------------------------------------------------------------------------

_DATE_FORMATS = [
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
    "%d/%m/%y", "%d-%m-%y",
    "%Y-%m-%d",
    "%d %B %Y",  # "21 avril 2024" nécessite locale fr, utilisé en fallback
]


def parse_date_fr(date_str: str) -> date | None:
    cleaned = date_str.strip()
    # Normalise les séparateurs mixtes
    cleaned = re.sub(r"[\s]+", " ", cleaned)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def validate_date(date_str: str, *, future_ok: bool = True) -> ValidationResult:
    parsed = parse_date_fr(date_str)
    if parsed is None:
        return ValidationResult(
            is_valid=False, score=0.0,
            errors=[f"Format de date non reconnu : {date_str!r}"],
        )
    if not future_ok and parsed > date.today():
        return ValidationResult(
            is_valid=False, score=0.5,
            warnings=[f"Date dans le futur : {parsed}"],
        )
    return ValidationResult(is_valid=True, score=1.0)


# ---------------------------------------------------------------------------
# MRZ CNI française (2 × 36 caractères)
# ---------------------------------------------------------------------------

_MRZ_WEIGHTS = [7, 3, 1]


def _mrz_check(field: str, check_digit: str) -> bool:
    total = 0
    for i, ch in enumerate(field):
        if ch.isdigit():
            val = int(ch)
        elif ch.isalpha():
            val = ord(ch.upper()) - ord("A") + 10
        elif ch == "<":
            val = 0
        else:
            return False
        total += val * _MRZ_WEIGHTS[i % 3]
    try:
        return (total % 10) == int(check_digit)
    except ValueError:
        return False


def validate_mrz(mrz1: str, mrz2: str) -> ValidationResult:
    errors: list[str] = []
    if len(mrz1) != 36 or len(mrz2) != 36:
        return ValidationResult(
            is_valid=False, score=0.0,
            errors=[f"Longueur MRZ : {len(mrz1)}/{len(mrz2)} (attendu 36/36)"],
        )

    # Ligne 2 : positions fixes pour CNI française
    birth_date, birth_check = mrz2[0:6], mrz2[6]
    if not _mrz_check(birth_date, birth_check):
        errors.append("Checksum date de naissance MRZ invalide")

    expiry_date, expiry_check = mrz2[8:14], mrz2[14]
    if not _mrz_check(expiry_date, expiry_check):
        errors.append("Checksum date d'expiration MRZ invalide")

    score = 1.0 - (len(errors) * 0.4)
    return ValidationResult(is_valid=len(errors) == 0, score=max(score, 0.0), errors=errors)


# ---------------------------------------------------------------------------
# Adresse française
# ---------------------------------------------------------------------------

_CP_RE = re.compile(r"\b(0[1-9]\d{3}|[1-8]\d{4}|9[0-5]\d{3}|97[1-6]\d{2})\b")


def validate_address(address: str) -> ValidationResult:
    match = _CP_RE.search(address)
    if not match:
        return ValidationResult(
            is_valid=False, score=0.3,
            errors=["Code postal à 5 chiffres absent ou invalide"],
        )
    # Heuristique : présence d'au moins 2 tokens alphanumériques après le CP
    after_cp = address[match.end():].strip()
    if not after_cp or len(after_cp.split()) < 1:
        return ValidationResult(
            is_valid=True, score=0.7,
            warnings=["Ville non détectée après le code postal"],
        )
    return ValidationResult(is_valid=True, score=1.0)


# ---------------------------------------------------------------------------
# Utilitaire masquage RGPD pour les logs
# ---------------------------------------------------------------------------

def mask_iban(iban: str) -> str:
    clean = iban.replace(" ", "")
    if len(clean) < 8:
        return "****"
    return clean[:4] + "****" + clean[-4:]


def mask_cni_number(number: str) -> str:
    if len(number) < 4:
        return "****"
    return number[:2] + "****" + number[-2:]
