from unittest.mock import MagicMock

import pytest

from doc_pipeline.extractors.cni import CNIExtractor
from doc_pipeline.extractors.justif_domicile import JustifDomicileExtractor
from doc_pipeline.extractors.rib import RIBExtractor
from doc_pipeline.models import CNIData, JustifDomicileData, OCRBlock, OCRResult, RIBData


def _make_ocr(text: str) -> OCRResult:
    return OCRResult(
        blocks=[OCRBlock(
            text=text,
            bbox=[[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]],
            confidence=0.95,
        )],
        raw_text=text,
    )


def _mock_llm(return_value: object) -> MagicMock:
    llm = MagicMock()
    llm.extract_structured.return_value = return_value
    return llm


class TestCNIExtractor:
    def test_extract_returns_data_and_score(self) -> None:
        data = CNIData(
            nom="DUPONT",
            prenom="Jean",
            date_naissance="01/01/1990",
            date_expiration="01/01/2030",
            numero="123456789",
        )
        extractor = CNIExtractor(llm_client=_mock_llm(data))
        result, score = extractor.extract(_make_ocr("Carte Nationale d'Identité"))
        assert result.nom == "DUPONT"
        assert 0.0 <= score <= 1.0

    def test_validate_good_data(self) -> None:
        extractor = CNIExtractor(llm_client=MagicMock())
        data = CNIData(
            numero="XXXXXXXXX",
            date_naissance="01/01/1990",
            date_expiration="01/01/2030",
        )
        score = extractor.validate(data)
        assert score > 0.5

    def test_validate_empty_returns_zero(self) -> None:
        extractor = CNIExtractor(llm_client=MagicMock())
        score = extractor.validate(CNIData())
        assert score == 0.0


class TestRIBExtractor:
    def test_extract_valid_iban(self) -> None:
        data = RIBData(
            titulaire="Jean Dupont",
            iban="FR7630006000011234567890189",
            bic="BNPAFRPP",
            banque="BNP Paribas",
        )
        extractor = RIBExtractor(llm_client=_mock_llm(data))
        result, score = extractor.extract(_make_ocr("IBAN FR76..."))
        assert result.iban == "FR7630006000011234567890189"
        assert score > 0.8

    def test_validate_invalid_iban(self) -> None:
        extractor = RIBExtractor(llm_client=MagicMock())
        data = RIBData(iban="FR0000000000000000000000000", bic="BNPAFRPP", titulaire="Test")
        score = extractor.validate(data)
        # IBAN invalide → score dégradé
        assert score < 0.9

    def test_validate_good_bic(self) -> None:
        extractor = RIBExtractor(llm_client=MagicMock())
        data = RIBData(bic="BNPAFRPP", titulaire="Test")
        score = extractor.validate(data)
        assert score > 0.5


class TestJustifDomicileExtractor:
    def test_extract_basic(self) -> None:
        data = JustifDomicileData(
            nom="MARTIN",
            prenom="Marie",
            adresse_complete="5 allée des Roses 75015 Paris",
            code_postal="75015",
            ville="Paris",
            date_document="15/03/2024",
            fournisseur="EDF",
        )
        extractor = JustifDomicileExtractor(llm_client=_mock_llm(data))
        result, score = extractor.extract(_make_ocr("EDF Facture"))
        assert result.fournisseur == "EDF"
        assert score > 0.5

    def test_validate_bad_address(self) -> None:
        extractor = JustifDomicileExtractor(llm_client=MagicMock())
        data = JustifDomicileData(adresse_complete="Sans code postal")
        score = extractor.validate(data)
        assert score < 0.5
