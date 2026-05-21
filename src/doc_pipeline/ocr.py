from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from doc_pipeline.models import OCRBlock, OCRResult
from doc_pipeline.preprocessing import (
    _IMAGE_SUFFIXES,
    _PDF_SUFFIXES,
    pdf_to_images,
    preprocess_array,
    resize_for_ocr,
)


class OCREngine(ABC):
    """Interface abstraite — permet de swapper PaddleOCR ↔ docTR ↔ mock."""

    @abstractmethod
    def run(self, image: np.ndarray) -> OCRResult:
        ...

    def process_file(self, image_path: Path, *, skip_preprocess: bool = False) -> OCRResult:
        suffix = image_path.suffix.lower()

        if suffix in _PDF_SUFFIXES:
            return self._process_pdf(image_path, skip_preprocess=skip_preprocess)

        if suffix not in _IMAGE_SUFFIXES and suffix != "":
            logger.warning(f"Extension inattendue {suffix!r}, tentative de lecture comme image")

        import cv2
        raw = cv2.imread(str(image_path))
        if raw is None:
            raise ValueError(
                f"Impossible de charger le fichier : {image_path}\n"
                f"Formats supportés : {sorted(_IMAGE_SUFFIXES)} + PDF"
            )
        # normalize=False : on garde le BGR 3-canaux pour l'OCR engine
        img = preprocess_array(raw, normalize=False) if not skip_preprocess else raw
        img = resize_for_ocr(img)
        return self.run(img)

    def _process_pdf(self, pdf_path: Path, *, skip_preprocess: bool = False) -> OCRResult:
        pages = pdf_to_images(pdf_path)
        if not pages:
            logger.warning(f"PDF vide ou illisible : {pdf_path}")
            return OCRResult(blocks=[], raw_text="")

        all_blocks: list[OCRBlock] = []
        all_texts: list[str] = []

        for i, raw_page in enumerate(pages):
            logger.debug(f"OCR page {i + 1}/{len(pages)}")
            # normalize=False : PaddleOCR 3.x gère son propre preprocessing (BGR requis)
            img = preprocess_array(raw_page, normalize=False) if not skip_preprocess else raw_page
            img = resize_for_ocr(img)
            page_result = self.run(img)
            all_blocks.extend(page_result.blocks)
            if page_result.raw_text:
                all_texts.append(page_result.raw_text)

        return OCRResult(blocks=all_blocks, raw_text="\n\n".join(all_texts))


class PaddleOCREngine(OCREngine):
    """
    Wrapper PaddleOCR 3.x (API paddlex).
    L'initialisation est lazy pour éviter le temps de chargement à l'import.
    """

    def __init__(self, lang: str = "fr", use_gpu: bool = False) -> None:
        self._lang = lang
        self._ocr: Any = None
        # Désactive le check réseau au démarrage (utile en environnement isolé)
        import os
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    def _get_ocr(self) -> Any:
        if self._ocr is None:
            logger.info("Initialisation PaddleOCR (premier appel)…")
            try:
                import warnings

                from paddleocr import PaddleOCR  # type: ignore[import]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._ocr = PaddleOCR(lang=self._lang)
            except ImportError as e:
                raise ImportError(
                    "paddleocr n'est pas installé. "
                    "Lancez : pip install paddleocr paddlepaddle"
                ) from e
        return self._ocr

    def run(self, image: np.ndarray) -> OCRResult:
        import warnings

        import cv2 as _cv2
        # PaddleOCR 3.x requiert une image 3-canaux BGR
        if image.ndim == 2:
            image = _cv2.cvtColor(image, _cv2.COLOR_GRAY2BGR)
        ocr = self._get_ocr()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_results = ocr.ocr(image)

        blocks: list[OCRBlock] = []
        texts: list[str] = []

        if not raw_results:
            logger.warning("PaddleOCR n'a retourné aucun résultat")
            return OCRResult(blocks=[], raw_text="")

        for page_result in raw_results:
            if page_result is None:
                continue

            # PaddleOCR 3.x : dict-like avec rec_texts / rec_scores / rec_polys
            rec_texts = page_result.get("rec_texts", [])
            rec_scores = page_result.get("rec_scores", [])
            rec_polys = page_result.get("rec_polys", [])

            for text, confidence, poly in zip(rec_texts, rec_scores, rec_polys, strict=False):
                bbox = [[float(pt[0]), float(pt[1])] for pt in poly]
                blocks.append(OCRBlock(text=text, bbox=bbox, confidence=float(confidence)))
                texts.append(text)

        raw_text = "\n".join(texts)
        avg = sum(b.confidence for b in blocks) / max(len(blocks), 1)
        logger.debug(f"OCR : {len(blocks)} blocs, confiance moy. {avg:.2f}")
        return OCRResult(blocks=blocks, raw_text=raw_text)


class MockOCREngine(OCREngine):
    """Engine de test — retourne un résultat fixe injecté à la construction."""

    def __init__(self, result: OCRResult) -> None:
        self._result = result

    def run(self, image: np.ndarray) -> OCRResult:
        return self._result


def build_ocr_engine(engine: str = "paddleocr", lang: str = "fr", use_gpu: bool = False) -> OCREngine:  # noqa: E501
    if engine == "paddleocr":
        return PaddleOCREngine(lang=lang, use_gpu=use_gpu)
    raise ValueError(f"Moteur OCR inconnu : {engine!r}. Valeurs acceptées : 'paddleocr'")
