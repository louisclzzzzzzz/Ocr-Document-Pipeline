from pathlib import Path
from unittest.mock import MagicMock

import pytest

from doc_pipeline.config import (
    ClassificationConfig,
    LLMConfig,
    OCRConfig,
    PDFConfig,
    PipelineConfig,
    Settings,
)
from doc_pipeline.models import (
    CNIData,
    ConfidenceBreakdown,
    DocumentType,
    JustifDomicileData,
    OCRBlock,
    OCRResult,
    PipelineResult,
    RIBData,
)
from doc_pipeline.ocr import MockOCREngine
from doc_pipeline.pipeline import DocumentPipeline


def _make_ocr(text: str, confidence: float = 0.95) -> OCRResult:
    return OCRResult(
        blocks=[OCRBlock(
            text=text,
            bbox=[[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]],
            confidence=confidence,
        )],
        raw_text=text,
    )


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm=LLMConfig(backend="ollama", model="llama3:8b"),
        ocr=OCRConfig(engine="paddleocr"),
        classification=ClassificationConfig(
            keyword_threshold=0.5,
            keywords={
                "CNI": ["carte nationale d'identité", "nationalité française", "IDFRA", "date d'expiration"],
                "RIB": ["IBAN", "BIC", "relevé d'identité bancaire", "titulaire du compte"],
                "JUSTIFICATIF_DOMICILE": ["facture", "EDF", "quittance de loyer"],
            },
        ),
        pipeline=PipelineConfig(confidence_threshold=0.85, temp_dir=tmp_path / "tmp"),
        pdf=PDFConfig(
            template_dir=Path("templates"),
            output_dir=tmp_path / "output",
        ),
    )


def _make_pipeline(tmp_path: Path, ocr_text: str, llm_return: object) -> DocumentPipeline:
    settings = _make_settings(tmp_path)
    ocr_engine = MockOCREngine(_make_ocr(ocr_text))
    llm = MagicMock()
    llm.extract_structured.return_value = llm_return

    pipeline = DocumentPipeline(settings=settings, ocr_engine=ocr_engine, llm_client=llm)
    return pipeline


class TestPipelineRIB:
    def test_process_rib(self, tmp_path: Path) -> None:
        rib_data = RIBData(
            titulaire="Jean Dupont",
            iban="FR7630006000011234567890189",
            bic="BNPAFRPP",
            banque="BNP Paribas",
        )
        text = "Relevé d'identité bancaire\nIBAN: FR76...\nBIC: BNPAFRPP\nTitulaire du compte: Jean Dupont"
        pipeline = _make_pipeline(tmp_path, text, rib_data)
        result = pipeline.process_ocr_result(_make_ocr(text))

        assert result.document_type == DocumentType.RIB
        assert isinstance(result.data, RIBData)
        assert result.data.iban == "FR7630006000011234567890189"
        assert 0.0 <= result.confidence_score <= 1.0

    def test_confidence_breakdown(self, tmp_path: Path) -> None:
        rib_data = RIBData(titulaire="Test", iban="FR7630006000011234567890189", bic="BNPAFRPP")
        text = "IBAN BIC relevé d'identité bancaire titulaire du compte"
        pipeline = _make_pipeline(tmp_path, text, rib_data)
        result = pipeline.process_ocr_result(_make_ocr(text))

        assert result.confidence.ocr_score >= 0.0
        assert result.confidence.validation_score >= 0.0
        assert result.confidence.llm_score >= 0.0


class TestPipelineCNI:
    def test_process_cni(self, tmp_path: Path) -> None:
        cni_data = CNIData(nom="DUPONT", prenom="Jean", numero="XX123456")
        text = "Carte nationale d'identité\nnationalité française\nIdfra\nDate d'expiration"
        pipeline = _make_pipeline(tmp_path, text, cni_data)
        result = pipeline.process_ocr_result(_make_ocr(text))

        assert result.document_type == DocumentType.CNI
        assert isinstance(result.data, CNIData)


class TestPipelineUnknown:
    def test_unknown_doc_no_extraction(self, tmp_path: Path) -> None:
        text = "texte sans aucun mot-clé reconnu"
        pipeline = _make_pipeline(tmp_path, text, MagicMock())
        # LLM classify retourne aussi UNKNOWN quand extract_structured est mocké
        llm = MagicMock()
        from doc_pipeline.classifier import _ClassificationResponse
        llm.extract_structured.return_value = _ClassificationResponse(
            document_type=DocumentType.UNKNOWN, reasoning="inconnu"
        )
        pipeline._classifier._llm = llm

        result = pipeline.process_ocr_result(_make_ocr(text))
        assert result.document_type == DocumentType.UNKNOWN
        assert result.data is None
        assert result.requires_review is True


class TestPipelineResult:
    def test_confidence_score_property(self) -> None:
        result = PipelineResult(
            document_type=DocumentType.RIB,
            confidence=ConfidenceBreakdown(
                ocr_score=0.9,
                validation_score=0.8,
                llm_score=0.7,
            ),
            requires_review=False,
        )
        expected = 0.4 * 0.9 + 0.4 * 0.8 + 0.2 * 0.7
        assert abs(result.confidence_score - expected) < 1e-9
