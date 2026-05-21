from __future__ import annotations

from loguru import logger
from pydantic import BaseModel

from doc_pipeline.config import ClassificationConfig
from doc_pipeline.llm_client import LLMClient
from doc_pipeline.models import DocumentType, OCRResult


class _ClassificationResponse(BaseModel):
    document_type: DocumentType
    reasoning: str


_SYSTEM_PROMPT = """Tu es un classificateur de documents administratifs français.
Analyse le texte OCR fourni et détermine le type de document parmi :
- CNI : Carte Nationale d'Identité
- RIB : Relevé d'Identité Bancaire
- JUSTIFICATIF_DOMICILE : Facture, quittance, avis d'imposition, etc.
- UNKNOWN : Aucune correspondance claire

Réponds uniquement avec le type et une justification courte."""


def _score_keywords(text: str, keyword_lists: dict[str, list[str]]) -> dict[str, float]:
    """Score chaque type par fréquence de mots-clés matchés (normalisé 0-1)."""
    text_lower = text.lower()
    scores: dict[str, float] = {}

    for doc_type, keywords in keyword_lists.items():
        if not keywords:
            scores[doc_type] = 0.0
            continue
        matched = sum(1 for kw in keywords if kw.lower() in text_lower)
        scores[doc_type] = matched / len(keywords)

    return scores


class DocumentClassifier:
    def __init__(
        self,
        config: ClassificationConfig,
        llm_client: LLMClient | None = None,
    ) -> None:
        self._config = config
        self._llm = llm_client

    def classify(self, ocr_result: OCRResult) -> tuple[DocumentType, float]:
        """
        Retourne (DocumentType, score_confiance).
        Stratégie : keywords d'abord, LLM si score ambigu.
        """
        text = ocr_result.raw_text
        keyword_scores = _score_keywords(text, self._config.keywords)

        if keyword_scores:
            best_type = max(keyword_scores, key=lambda k: keyword_scores[k])
            best_score = keyword_scores[best_type]
            sorted_scores = sorted(keyword_scores.values(), reverse=True)
            second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0
        else:
            best_type = DocumentType.UNKNOWN
            best_score = 0.0
            second_score = 0.0

        margin = best_score - second_score
        is_ambiguous = best_score < self._config.keyword_threshold or margin < 0.05

        logger.debug(
            f"Classification keywords : {best_type} (score={best_score:.2f}, marge={margin:.2f})"
        )

        if is_ambiguous or best_score == 0.0:
            if self._llm is not None:
                logger.info("Score ambigu, fallback LLM pour classification")
                doc_type, llm_score = self._classify_with_llm(text)
                # Combine : 30% keywords + 70% LLM si LLM disponible
                combined = 0.3 * best_score + 0.7 * llm_score
                return doc_type, combined
            logger.warning("Score ambigu et pas de LLM configuré → UNKNOWN")
            return DocumentType.UNKNOWN, best_score

        return DocumentType(best_type), best_score

    def _classify_with_llm(self, text: str) -> tuple[DocumentType, float]:
        assert self._llm is not None
        # Tronque le texte pour éviter un prompt trop long
        truncated = text[:2000]
        prompt = f"Texte OCR du document :\n\n{truncated}"
        try:
            response = self._llm.extract_structured(
                prompt=prompt,
                response_model=_ClassificationResponse,
                system=_SYSTEM_PROMPT,
            )
            logger.debug(f"LLM classify → {response.document_type} ({response.reasoning[:80]})")
            return response.document_type, 0.85
        except Exception as e:
            logger.warning(f"LLM classification échouée : {e}")
            return DocumentType.UNKNOWN, 0.0
