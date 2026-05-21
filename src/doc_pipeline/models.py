from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field


class DocumentType(StrEnum):
    CNI = "CNI"
    RIB = "RIB"
    JUSTIFICATIF_DOMICILE = "JUSTIFICATIF_DOMICILE"
    UNKNOWN = "UNKNOWN"


class OCRBlock(BaseModel):
    text: str
    bbox: list[list[float]]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    confidence: float


class OCRResult(BaseModel):
    blocks: list[OCRBlock]
    raw_text: str

    @property
    def avg_confidence(self) -> float:
        if not self.blocks:
            return 0.0
        return sum(b.confidence for b in self.blocks) / len(self.blocks)


class CNIData(BaseModel):
    nom: str | None = None
    prenom: str | None = None
    date_naissance: str | None = None
    lieu_naissance: str | None = None
    numero: str | None = None
    date_expiration: str | None = None
    sexe: str | None = None
    nationalite: str | None = None
    mrz_ligne1: str | None = None
    mrz_ligne2: str | None = None


class RIBData(BaseModel):
    titulaire: str | None = None
    iban: str | None = None
    bic: str | None = None
    banque: str | None = None
    domiciliation: str | None = None


class JustifDomicileData(BaseModel):
    nom: str | None = None
    prenom: str | None = None
    adresse_complete: str | None = None
    code_postal: str | None = None
    ville: str | None = None
    date_document: str | None = None
    fournisseur: str | None = None


DocumentData = CNIData | RIBData | JustifDomicileData


class ValidationResult(BaseModel):
    is_valid: bool
    score: float = Field(ge=0.0, le=1.0)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ConfidenceBreakdown(BaseModel):
    ocr_score: float = Field(ge=0.0, le=1.0, description="40% du score final")
    validation_score: float = Field(ge=0.0, le=1.0, description="40% du score final")
    llm_score: float = Field(ge=0.0, le=1.0, description="20% du score final")

    @property
    def total(self) -> float:
        return 0.4 * self.ocr_score + 0.4 * self.validation_score + 0.2 * self.llm_score


class PipelineResult(BaseModel):
    document_type: DocumentType
    data: DocumentData | None = None
    confidence: ConfidenceBreakdown
    requires_review: bool
    pdf_path: Path | None = None
    warnings: list[str] = Field(default_factory=list)
    execution_trace: list[str] = Field(default_factory=list)

    @property
    def confidence_score(self) -> float:
        return self.confidence.total
