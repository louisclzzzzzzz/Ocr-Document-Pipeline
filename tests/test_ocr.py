from pathlib import Path

import numpy as np
import pytest

from doc_pipeline.models import OCRBlock, OCRResult
from doc_pipeline.ocr import MockOCREngine, PaddleOCREngine, build_ocr_engine


@pytest.fixture
def mock_result() -> OCRResult:
    return OCRResult(
        blocks=[
            OCRBlock(
                text="CARTE NATIONALE D'IDENTITÉ",
                bbox=[[10.0, 10.0], [200.0, 10.0], [200.0, 30.0], [10.0, 30.0]],
                confidence=0.98,
            ),
            OCRBlock(
                text="NOM: DUPONT",
                bbox=[[10.0, 40.0], [150.0, 40.0], [150.0, 60.0], [10.0, 60.0]],
                confidence=0.95,
            ),
        ],
        raw_text="CARTE NATIONALE D'IDENTITÉ\nNOM: DUPONT",
    )


class TestMockOCREngine:
    def test_run_returns_injected_result(self, mock_result: OCRResult) -> None:
        engine = MockOCREngine(mock_result)
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = engine.run(dummy_image)
        assert result is mock_result

    def test_avg_confidence(self, mock_result: OCRResult) -> None:
        assert abs(mock_result.avg_confidence - 0.965) < 0.001

    def test_raw_text(self, mock_result: OCRResult) -> None:
        assert "DUPONT" in mock_result.raw_text


class TestBuildOcrEngine:
    def test_builds_paddle_engine(self) -> None:
        engine = build_ocr_engine("paddleocr")
        assert isinstance(engine, PaddleOCREngine)

    def test_unknown_engine_raises(self) -> None:
        with pytest.raises(ValueError, match="inconnu"):
            build_ocr_engine("unknown_engine")


class TestProcessFile:
    def test_rejects_missing_image(self, tmp_path: Path) -> None:
        engine = MockOCREngine(OCRResult(blocks=[], raw_text=""))
        with pytest.raises(ValueError, match="Impossible de charger"):
            engine.process_file(tmp_path / "ghost.jpg")

    def test_rejects_pdf_without_pymupdf(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import builtins
        real_import = builtins.__import__

        def mock_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "fitz":
                raise ImportError("pymupdf not installed")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        fake_pdf = tmp_path / "doc.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4")
        engine = MockOCREngine(OCRResult(blocks=[], raw_text=""))
        with pytest.raises(ImportError, match="pymupdf"):
            engine.process_file(fake_pdf)


class TestOCRResult:
    def test_empty_avg_confidence(self) -> None:
        result = OCRResult(blocks=[], raw_text="")
        assert result.avg_confidence == 0.0

    def test_single_block(self) -> None:
        block = OCRBlock(
            text="test",
            bbox=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
            confidence=0.9,
        )
        result = OCRResult(blocks=[block], raw_text="test")
        assert result.avg_confidence == 0.9
