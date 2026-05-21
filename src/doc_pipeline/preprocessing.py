from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from loguru import logger

_PDF_SUFFIXES = {".pdf"}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def _load_image(image_path: Path) -> np.ndarray:
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Impossible de charger l'image : {image_path}")
    return img


def pdf_to_images(pdf_path: Path, *, dpi: int = 200) -> list[np.ndarray]:
    """Convertit chaque page d'un PDF en np.ndarray BGR via PyMuPDF."""
    try:
        import fitz  # type: ignore[import]  # PyMuPDF
    except ImportError as e:
        raise ImportError(
            "pymupdf non installé. Lancez : pip install pymupdf"
        ) from e

    doc = fitz.open(str(pdf_path))
    scale = dpi / 72.0  # PDF points = 72 DPI
    mat = fitz.Matrix(scale, scale)
    images: list[np.ndarray] = []

    for page_num, page in enumerate(doc):
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        # RGB → BGR pour OpenCV
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        images.append(img_bgr)
        logger.debug(f"PDF page {page_num + 1}/{len(doc)} rendue à {dpi} DPI")

    doc.close()
    return images


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 points : haut-gauche, haut-droit, bas-droit, bas-gauche."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_warp(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = _order_points(pts)
    tl, tr, br, bl = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b))

    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (max_width, max_height))


def _detect_document_contour(gray: np.ndarray) -> np.ndarray | None:
    """Détecte le contour principal du document (quadrilatère le plus grand)."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 75, 200)

    # Dilate légèrement pour fermer les gaps sur les bords du document
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)

    return None


def _normalize(image: np.ndarray) -> np.ndarray:
    """Conversion en niveaux de gris adaptatif + dénoising."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Dénoising non-local means (préserve les bords du texte)
    denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)

    # Seuillage adaptatif : améliore le contraste texte/fond
    normalized = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )
    return normalized


def preprocess_array(image: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    """Redresse et normalise un np.ndarray BGR déjà chargé en mémoire."""
    h, w = image.shape[:2]
    logger.debug(f"Image chargée : {w}×{h}px")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contour = _detect_document_contour(gray)

    if contour is not None:
        area = cv2.contourArea(contour)
        coverage = area / (w * h)
        if coverage > 0.15:
            logger.debug(f"Contour document détecté (couverture {coverage:.1%}), redressement appliqué")  # noqa: E501
            image = _four_point_warp(image, contour)
        else:
            logger.debug(f"Contour détecté mais trop petit ({coverage:.1%}), ignoré")
    else:
        logger.debug("Aucun contour quadrilatéral détecté, pas de warp")

    if normalize:
        return _normalize(image)
    return image


def preprocess(image_path: Path, *, normalize: bool = True) -> np.ndarray:
    """
    Charge, redresse et normalise un fichier image (.jpg, .png, …).
    Pour les PDFs, utiliser `pdf_to_images` puis `preprocess_array` par page.
    """
    if image_path.suffix.lower() in _PDF_SUFFIXES:
        raise ValueError(
            f"preprocess() ne gère pas les PDFs directement. "
            f"Utiliser pdf_to_images({image_path.name!r}) puis preprocess_array()."
        )
    return preprocess_array(_load_image(image_path), normalize=normalize)


def resize_for_ocr(image: np.ndarray, *, min_height: int = 800) -> np.ndarray:
    """Agrandit si l'image est trop petite pour un OCR fiable."""
    h, w = image.shape[:2]
    if h < min_height:
        scale = min_height / h
        new_w, new_h = int(w * scale), min_height
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        logger.debug(f"Image redimensionnée : {w}×{h} → {new_w}×{new_h}")
    return image
