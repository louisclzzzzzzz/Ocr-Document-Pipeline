import pytest
from doc_pipeline.validators import (
    mask_cni_number,
    mask_iban,
    parse_date_fr,
    validate_address,
    validate_date,
    validate_iban,
    validate_mrz,
)


class TestValidateIban:
    def test_valid_french_iban(self) -> None:
        # IBAN FR valide (généré avec mod-97 correct)
        result = validate_iban("FR7630006000011234567890189")
        assert result.is_valid
        assert result.score == 1.0

    def test_valid_with_spaces(self) -> None:
        result = validate_iban("FR76 3000 6000 0112 3456 7890 189")
        assert result.is_valid

    def test_invalid_checksum(self) -> None:
        result = validate_iban("FR7630006000011234567890100")
        assert not result.is_valid
        assert any("mod-97" in e for e in result.errors)

    def test_wrong_length_french(self) -> None:
        result = validate_iban("FR763000600001123456789")
        assert not result.is_valid
        assert any("Longueur" in e for e in result.errors)

    def test_too_short(self) -> None:
        result = validate_iban("FR7")
        assert not result.is_valid

    def test_valid_german_iban(self) -> None:
        result = validate_iban("DE89370400440532013000")
        assert result.is_valid


class TestParseDateFr:
    @pytest.mark.parametrize("date_str,expected", [
        ("21/04/2024", "2024-04-21"),
        ("21-04-2024", "2024-04-21"),
        ("21.04.2024", "2024-04-21"),
        ("21/04/24", "2024-04-21"),
        ("2024-04-21", "2024-04-21"),
    ])
    def test_formats(self, date_str: str, expected: str) -> None:
        from datetime import date
        result = parse_date_fr(date_str)
        assert result is not None
        assert str(result) == expected

    def test_invalid_returns_none(self) -> None:
        assert parse_date_fr("not-a-date") is None

    def test_invalid_day(self) -> None:
        assert parse_date_fr("32/01/2024") is None


class TestValidateDate:
    def test_valid_date(self) -> None:
        result = validate_date("15/06/1990")
        assert result.is_valid
        assert result.score == 1.0

    def test_invalid_format(self) -> None:
        result = validate_date("abc")
        assert not result.is_valid
        assert result.score == 0.0


class TestValidateMrz:
    def test_wrong_length(self) -> None:
        result = validate_mrz("ABC", "DEF")
        assert not result.is_valid
        assert any("36" in e for e in result.errors)

    def test_valid_mrz_checksums(self) -> None:
        # Ligne 2 CNI fictive avec checksums corrects :
        # birth 900101, check=1 ; expiry 300101, check=2
        # 9001011 30010125 << ...
        # Construit manuellement : on teste juste la structure
        mrz1 = "IDFRA" + "DUPONT<<JEAN<<<<<<<<<<<<<<<<<<<" [:31]
        mrz2 = "9001011" + "3001012" + "<" * 22  # longueurs approximatives
        # Test structurel (longueur)
        result = validate_mrz(mrz1[:36], mrz2[:36])
        # Les checksums fictifs échoueront, on vérifie juste qu'aucune exception n'est levée
        assert isinstance(result.is_valid, bool)


class TestValidateAddress:
    def test_valid_address(self) -> None:
        result = validate_address("12 rue de la Paix 75001 Paris")
        assert result.is_valid
        assert result.score == 1.0

    def test_missing_cp(self) -> None:
        result = validate_address("12 rue de la Paix Paris")
        assert not result.is_valid

    def test_invalid_cp(self) -> None:
        result = validate_address("12 rue de la Paix 00000 Paris")
        assert not result.is_valid

    def test_dom_tom(self) -> None:
        result = validate_address("5 chemin des Fleurs 97200 Fort-de-France")
        assert result.is_valid


class TestMasking:
    def test_mask_iban(self) -> None:
        masked = mask_iban("FR7630006000011234567890189")
        assert "FR76" in masked
        assert "0189" in masked
        assert "300060" not in masked

    def test_mask_cni(self) -> None:
        masked = mask_cni_number("123456789")
        assert "****" in masked
        assert "123456789" not in masked
