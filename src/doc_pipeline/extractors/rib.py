from __future__ import annotations

from loguru import logger

from doc_pipeline.extractors.base import BaseExtractor
from doc_pipeline.llm_client import LLMClient
from doc_pipeline.models import OCRResult, RIBData
from doc_pipeline.validators import mask_iban, validate_iban


class RIBExtractor(BaseExtractor[RIBData]):
    def __init__(self, llm_client: LLMClient) -> None:
        super().__init__(llm_client, RIBData)

    def _build_prompt(self, ocr_result: OCRResult) -> str:
        return f"""Voici le texte OCR d'un Relevé d'Identité Bancaire (RIB) français :

{ocr_result.raw_text}

Extrais les informations suivantes :
- titulaire (nom complet du titulaire du compte)
- iban (IBAN complet, format FR76...)
- bic (code BIC/SWIFT de la banque)
- banque (nom de l'établissement bancaire)
- domiciliation (agence / adresse de domiciliation)"""

    def validate(self, data: RIBData) -> float:
        scores: list[float] = []

        if data.iban:
            logger.debug(f"IBAN : {mask_iban(data.iban)}")
            r = validate_iban(data.iban)
            scores.append(r.score)

        if data.bic:
            # BIC : 8 ou 11 caractères alphanumériques
            bic_clean = data.bic.replace(" ", "")
            scores.append(1.0 if len(bic_clean) in (8, 11) and bic_clean.isalnum() else 0.3)

        if data.titulaire:
            scores.append(1.0 if len(data.titulaire.strip()) >= 2 else 0.2)

        if not scores:
            return 0.0
        return sum(scores) / len(scores)
