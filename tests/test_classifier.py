import pytest

from doc_pipeline.classifier import DocumentClassifier, _score_keywords
from doc_pipeline.config import ClassificationConfig
from doc_pipeline.models import DocumentType, OCRBlock, OCRResult


def _make_ocr(text: str) -> OCRResult:
    return OCRResult(
        blocks=[OCRBlock(
            text=text,
            bbox=[[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]],
            confidence=0.95,
        )],
        raw_text=text,
    )


@pytest.fixture
def config() -> ClassificationConfig:
    return ClassificationConfig(
        keyword_threshold=0.6,
        keywords={
            "CNI": [
                "carte nationale d'identité",
                "nationalité française",
                "IDFRA",
                "date d'expiration",
            ],
            "RIB": ["IBAN", "BIC", "relevé d'identité bancaire", "titulaire du compte"],
            "JUSTIFICATIF_DOMICILE": ["facture", "EDF", "quittance de loyer", "avis d'imposition"],
        },
    )


@pytest.fixture
def classifier(config: ClassificationConfig) -> DocumentClassifier:
    return DocumentClassifier(config=config)


class TestScoreKeywords:
    def test_exact_match(self) -> None:
        scores = _score_keywords("IBAN BIC relevé d'identité bancaire", {"RIB": ["IBAN", "BIC", "relevé d'identité bancaire"]})
        assert scores["RIB"] == pytest.approx(1.0)

    def test_no_match(self) -> None:
        scores = _score_keywords("texte quelconque", {"CNI": ["carte nationale", "IDFRA"]})
        assert scores["CNI"] == 0.0

    def test_partial_match(self) -> None:
        scores = _score_keywords("IBAN présent", {"RIB": ["IBAN", "BIC"]})
        assert scores["RIB"] == pytest.approx(0.5)

    def test_case_insensitive(self) -> None:
        scores = _score_keywords("iban BIC", {"RIB": ["IBAN", "bic"]})
        assert scores["RIB"] == pytest.approx(1.0)


class TestDocumentClassifier:
    def test_classify_cni(self, classifier: DocumentClassifier) -> None:
        ocr = _make_ocr("Carte nationale d'identité\nNationalité française\nIdfra\nDate d'expiration: 01/01/2030")
        doc_type, score = classifier.classify(ocr)
        assert doc_type == DocumentType.CNI
        assert score > 0.0

    def test_classify_rib(self, classifier: DocumentClassifier) -> None:
        ocr = _make_ocr("Relevé d'identité bancaire\nIBAN: FR76...\nBIC: BNPAFRPP\nTitulaire du compte")
        doc_type, score = classifier.classify(ocr)
        assert doc_type == DocumentType.RIB
        assert score > 0.0

    def test_classify_justif(self, classifier: DocumentClassifier) -> None:
        ocr = _make_ocr("EDF\nFacture d'électricité\nQuittance de loyer")
        doc_type, score = classifier.classify(ocr)
        assert doc_type == DocumentType.JUSTIFICATIF_DOMICILE

    def test_unknown_on_empty(self, classifier: DocumentClassifier) -> None:
        ocr = _make_ocr("")
        doc_type, _ = classifier.classify(ocr)
        assert doc_type == DocumentType.UNKNOWN

    def test_ambiguous_without_llm_returns_unknown(self, config: ClassificationConfig) -> None:
        clf = DocumentClassifier(config=config, llm_client=None)
        # texte avec un seul mot-clé RIB (score faible = ambigu)
        ocr = _make_ocr("IBAN")
        doc_type, _ = clf.classify(ocr)
        # Avec 1 match sur 4 keywords (0.25 < 0.6) et pas de LLM → UNKNOWN
        assert doc_type == DocumentType.UNKNOWN
