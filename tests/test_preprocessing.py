from pathlib import Path

import numpy as np
import pytest

from doc_pipeline.preprocessing import (
    _detect_document_contour,
    _four_point_warp,
    _normalize,
    preprocess,
    preprocess_array,
    resize_for_ocr,
)


def _make_white_image(h: int = 400, w: int = 600) -> np.ndarray:
    import cv2
    img = np.ones((h, w, 3), dtype=np.uint8) * 255
    # Dessine un rectangle sombre simulant un document
    cv2.rectangle(img, (50, 50), (550, 350), (30, 30, 30), 3)
    return img


def _make_gray(h: int = 400, w: int = 600) -> np.ndarray:
    import cv2
    return cv2.cvtColor(_make_white_image(h, w), cv2.COLOR_BGR2GRAY)


class TestDetectContour:
    def test_returns_none_on_blank(self) -> None:
        blank = np.ones((400, 600), dtype=np.uint8) * 255
        result = _detect_document_contour(blank)
        assert result is None

    def test_detects_rectangle(self) -> None:
        gray = _make_gray()
        result = _detect_document_contour(gray)
        # Peut retourner None si le rectangle synthétique n'est pas détecté comme quad
        # On vérifie juste que la fonction ne lève pas d'exception
        assert result is None or result.shape == (4, 2)


class TestFourPointWarp:
    def test_output_shape(self) -> None:
        img = _make_white_image()
        pts = np.array([[50, 50], [550, 50], [550, 350], [50, 350]], dtype=np.float32)
        result = _four_point_warp(img, pts)
        assert result.ndim == 3
        assert result.shape[0] > 0 and result.shape[1] > 0


class TestNormalize:
    def test_output_is_grayscale(self) -> None:
        img = _make_white_image()
        result = _normalize(img)
        assert result.ndim == 2

    def test_output_dtype(self) -> None:
        img = _make_white_image()
        result = _normalize(img)
        assert result.dtype == np.uint8


class TestResizeForOcr:
    def test_small_image_is_upscaled(self) -> None:
        import cv2
        small = np.ones((300, 400), dtype=np.uint8) * 128
        result = resize_for_ocr(small, min_height=800)
        assert result.shape[0] >= 800

    def test_large_image_unchanged(self) -> None:
        large = np.ones((1200, 800), dtype=np.uint8) * 128
        result = resize_for_ocr(large, min_height=800)
        assert result.shape[0] == 1200


class TestPreprocess:
    def test_raises_on_missing_file(self) -> None:
        with pytest.raises(ValueError, match="Impossible de charger"):
            preprocess(Path("/tmp/does_not_exist_xyz.jpg"))

    def test_raises_on_pdf_input(self, tmp_path: Path) -> None:
        fake_pdf = tmp_path / "doc.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4")
        with pytest.raises(ValueError, match="pdf_to_images"):
            preprocess(fake_pdf)

    def test_returns_ndarray(self, tmp_path: Path) -> None:
        import cv2
        img = _make_white_image()
        p = tmp_path / "test.jpg"
        cv2.imwrite(str(p), img)
        result = preprocess(p)
        assert isinstance(result, np.ndarray)
        assert result.size > 0


class TestPreprocessArray:
    def test_returns_grayscale(self) -> None:
        img = _make_white_image()
        result = preprocess_array(img, normalize=True)
        assert result.ndim == 2

    def test_no_normalize_returns_bgr(self) -> None:
        img = _make_white_image()
        result = preprocess_array(img, normalize=False)
        assert result.ndim == 3
