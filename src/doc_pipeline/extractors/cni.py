from __future__ import annotations

from loguru import logger

from doc_pipeline.extractors.base import BaseExtractor
from doc_pipeline.llm_client import LLMClient
from doc_pipeline.models import CNIData, OCRResult
from doc_pipeline.validators import (
    mask_cni_number,
    validate_date,
    validate_mrz,
)


class CNIExtractor(BaseExtractor[CNIData]):
    def __init__(self, llm_client: LLMClient) -> None:
        super().__init__(llm_client, CNIData)

    def _build_prompt(self, ocr_result: OCRResult) -> str:
        return f"""Voici le texte OCR d'une Carte Nationale d'Identité française :

{ocr_result.raw_text}

Extrais les informations suivantes :
- nom (nom de famille en majuscules)
- prenom (prénom(s))
- date_naissance (format JJ/MM/AAAA)
- lieu_naissance (commune de naissance)
- numero (numéro de la CNI, souvent en bas)
- date_expiration (format JJ/MM/AAAA)
- sexe (M ou F)
- nationalite (ex: FRANÇAISE)
- mrz_ligne1 (première ligne MRZ de 36 caractères)
- mrz_ligne2 (deuxième ligne MRZ de 36 caractères)"""

    def validate(self, data: CNIData) -> float:
        scores: list[float] = []

        if data.numero:
            logger.debug(f"CNI numéro : {mask_cni_number(data.numero)}")
            scores.append(1.0 if len(data.numero.replace(" ", "")) >= 9 else 0.3)

        if data.date_naissance:
            r = validate_date(data.date_naissance, future_ok=False)
            scores.append(r.score)

        if data.date_expiration:
            r = validate_date(data.date_expiration)
            scores.append(r.score)

        if data.mrz_ligne1 and data.mrz_ligne2:
            r = validate_mrz(data.mrz_ligne1, data.mrz_ligne2)
            scores.append(r.score)

        if not scores:
            return 0.0
        return sum(scores) / len(scores)
