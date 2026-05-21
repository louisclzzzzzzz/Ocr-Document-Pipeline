from __future__ import annotations

import uuid
from pathlib import Path

from loguru import logger

from doc_pipeline.classifier import DocumentClassifier
from doc_pipeline.config import Settings, get_settings
from doc_pipeline.extractors.cni import CNIExtractor
from doc_pipeline.extractors.justif_domicile import JustifDomicileExtractor
from doc_pipeline.extractors.rib import RIBExtractor
from doc_pipeline.llm_client import LLMClient, build_llm_client
from doc_pipeline.models import (
    CNIData,
    ConfidenceBreakdown,
    DocumentType,
    JustifDomicileData,
    OCRResult,
    PipelineResult,
    RIBData,
)
from doc_pipeline.ocr import OCREngine, build_ocr_engine
from doc_pipeline.pdf_filler import fill_pdf_from_model


class DocumentPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        ocr_engine: OCREngine | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        s = self._settings

        self._ocr = ocr_engine or build_ocr_engine(
            engine=s.ocr.engine,
            lang=s.ocr.lang,
            use_gpu=s.ocr.use_gpu,
        )
        self._llm = llm_client or build_llm_client(
            backend=s.llm.backend,
            model=s.llm.model,
            base_url=s.llm.base_url,
            timeout=s.llm.timeout,
        )
        self._classifier = DocumentClassifier(
            config=s.classification,
            llm_client=self._llm,
        )
        self._cni_extractor = CNIExtractor(self._llm)
        self._rib_extractor = RIBExtractor(self._llm)
        self._justif_extractor = JustifDomicileExtractor(self._llm)

        s.pipeline.temp_dir.mkdir(parents=True, exist_ok=True)
        s.pdf.output_dir.mkdir(parents=True, exist_ok=True)

    def process(self, image_path: Path) -> PipelineResult:
        trace: list[str] = []
        warnings: list[str] = []
        s = self._settings

        # 1. OCR
        trace.append("ocr:start")
        ocr_result: OCRResult = self._ocr.process_file(image_path)
        trace.append(f"ocr:done blocks={len(ocr_result.blocks)} avg_conf={ocr_result.avg_confidence:.2f}")  # noqa: E501

        if not ocr_result.blocks:
            warnings.append("OCR n'a retourné aucun texte")

        # 2. Classification
        trace.append("classify:start")
        doc_type, classification_score = self._classifier.classify(ocr_result)
        trace.append(f"classify:done type={doc_type} score={classification_score:.2f}")

        if doc_type == DocumentType.UNKNOWN:
            warnings.append("Type de document non identifié")
            return PipelineResult(
                document_type=DocumentType.UNKNOWN,
                data=None,
                confidence=ConfidenceBreakdown(
                    ocr_score=ocr_result.avg_confidence,
                    validation_score=0.0,
                    llm_score=0.0,
                ),
                requires_review=True,
                warnings=warnings,
                execution_trace=trace,
            )

        # 3. Extraction
        trace.append("extract:start")
        data, validation_score = self._extract(doc_type, ocr_result, trace, warnings)

        # 4. Score de confiance
        confidence = ConfidenceBreakdown(
            ocr_score=ocr_result.avg_confidence,
            validation_score=validation_score,
            llm_score=classification_score,
        )
        trace.append(f"confidence:total={confidence.total:.2f}")

        # 5. Remplissage PDF
        pdf_path: Path | None = None
        if data is not None and doc_type != DocumentType.UNKNOWN:
            try:
                pdf_path = self._fill_pdf(doc_type, data, trace)
            except Exception as e:
                warnings.append(f"Remplissage PDF échoué : {e}")
                logger.warning(f"PDF fill error : {e}")

        requires_review = confidence.total < s.pipeline.confidence_threshold
        if requires_review:
            warnings.append(
                f"Score de confiance {confidence.total:.0%} < seuil {s.pipeline.confidence_threshold:.0%}"  # noqa: E501
            )

        return PipelineResult(
            document_type=doc_type,
            data=data,
            confidence=confidence,
            requires_review=requires_review,
            pdf_path=pdf_path,
            warnings=warnings,
            execution_trace=trace,
        )

    def process_ocr_result(self, ocr_result: OCRResult) -> PipelineResult:
        """Entrée directe depuis un OCRResult (utile pour les tests sans image)."""
        trace: list[str] = []
        warnings: list[str] = []
        s = self._settings

        doc_type, classification_score = self._classifier.classify(ocr_result)
        trace.append(f"classify:done type={doc_type} score={classification_score:.2f}")

        if doc_type == DocumentType.UNKNOWN:
            return PipelineResult(
                document_type=DocumentType.UNKNOWN,
                data=None,
                confidence=ConfidenceBreakdown(
                    ocr_score=ocr_result.avg_confidence,
                    validation_score=0.0,
                    llm_score=0.0,
                ),
                requires_review=True,
                warnings=["Type de document non identifié"],
                execution_trace=trace,
            )

        data, validation_score = self._extract(doc_type, ocr_result, trace, warnings)
        confidence = ConfidenceBreakdown(
            ocr_score=ocr_result.avg_confidence,
            validation_score=validation_score,
            llm_score=classification_score,
        )
        return PipelineResult(
            document_type=doc_type,
            data=data,
            confidence=confidence,
            requires_review=confidence.total < s.pipeline.confidence_threshold,
            warnings=warnings,
            execution_trace=trace,
        )

    def _extract(
        self,
        doc_type: DocumentType,
        ocr_result: OCRResult,
        trace: list[str],
        warnings: list[str],
    ) -> tuple[CNIData | RIBData | JustifDomicileData | None, float]:
        try:
            if doc_type == DocumentType.CNI:
                data, score = self._cni_extractor.extract(ocr_result)
            elif doc_type == DocumentType.RIB:
                data, score = self._rib_extractor.extract(ocr_result)
            elif doc_type == DocumentType.JUSTIFICATIF_DOMICILE:
                data, score = self._justif_extractor.extract(ocr_result)
            else:
                return None, 0.0
            trace.append(f"extract:done validation_score={score:.2f}")
            return data, score
        except Exception as e:
            warnings.append(f"Extraction échouée : {e}")
            logger.error(f"Extraction error for {doc_type}: {e}")
            trace.append(f"extract:error {e}")
            return None, 0.0

    def _fill_pdf(
        self,
        doc_type: DocumentType,
        data: CNIData | RIBData | JustifDomicileData,
        trace: list[str],
    ) -> Path:
        s = self._settings
        template = s.pdf.template_dir / "fiche_client.pdf"
        mapping_name = {
            DocumentType.CNI: "cni",
            DocumentType.RIB: "rib",
            DocumentType.JUSTIFICATIF_DOMICILE: "justif_domicile",
        }[doc_type]
        mapping = s.pdf.template_dir / "field_mappings" / f"{mapping_name}.yaml"
        output = s.pdf.output_dir / f"{doc_type.value.lower()}_{uuid.uuid4().hex[:8]}.pdf"

        fill_pdf_from_model(template, output, data, mapping)
        trace.append(f"pdf:generated {output.name}")
        return output
