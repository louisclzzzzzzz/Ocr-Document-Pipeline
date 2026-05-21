from __future__ import annotations

from doc_pipeline.extractors.base import BaseExtractor
from doc_pipeline.llm_client import LLMClient
from doc_pipeline.models import JustifDomicileData, OCRResult
from doc_pipeline.validators import validate_address, validate_date


class JustifDomicileExtractor(BaseExtractor[JustifDomicileData]):
    def __init__(self, llm_client: LLMClient) -> None:
        super().__init__(llm_client, JustifDomicileData)

    def _build_prompt(self, ocr_result: OCRResult) -> str:
        return f"""Voici le texte OCR d'un justificatif de domicile français
(facture, quittance, avis) :

{ocr_result.raw_text}

Extrais les informations suivantes :
- nom (nom de famille du destinataire)
- prenom (prénom du destinataire)
- adresse_complete (adresse postale complète, sur une ligne)
- code_postal (code postal à 5 chiffres)
- ville (nom de la ville)
- date_document (date du document, format JJ/MM/AAAA)
- fournisseur (émetteur : EDF, Orange, SFR, Veolia, bailleur, etc.)"""

    def validate(self, data: JustifDomicileData) -> float:
        scores: list[float] = []

        if data.adresse_complete:
            r = validate_address(data.adresse_complete)
            scores.append(r.score)
        elif data.code_postal and data.ville:
            # Adresse reconstituée
            r = validate_address(f"{data.code_postal} {data.ville}")
            scores.append(r.score)

        if data.date_document:
            r = validate_date(data.date_document)
            scores.append(r.score)

        if data.fournisseur:
            scores.append(1.0 if len(data.fournisseur.strip()) >= 2 else 0.2)

        if not scores:
            return 0.0
        return sum(scores) / len(scores)
