from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from pydantic import BaseModel

from doc_pipeline.llm_client import LLMClient
from doc_pipeline.models import OCRResult

T = TypeVar("T", bound=BaseModel)


_BASE_SYSTEM = """Tu es un assistant spécialisé dans l'extraction d'informations
de documents administratifs français.
Extrais les champs demandés depuis le texte OCR fourni.
Si un champ est absent ou illisible, laisse-le à null.
Ne devine pas : n'invente pas de données absentes du texte."""


class BaseExtractor(ABC, Generic[T]):
    def __init__(self, llm_client: LLMClient, response_model: type[T]) -> None:
        self._llm = llm_client
        self._response_model = response_model

    @abstractmethod
    def _build_prompt(self, ocr_result: OCRResult) -> str:
        ...

    @abstractmethod
    def validate(self, data: T) -> float:
        """Retourne un score de validation métier entre 0.0 et 1.0."""
        ...

    def extract(self, ocr_result: OCRResult) -> tuple[T, float]:
        """Retourne (données extraites, score de confiance LLM)."""
        prompt = self._build_prompt(ocr_result)
        data = self._llm.extract_structured(
            prompt=prompt,
            response_model=self._response_model,
            system=_BASE_SYSTEM,
        )
        validation_score = self.validate(data)
        return data, validation_score
