from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from doc_pipeline.models import (
    CNIData,
    ConfidenceBreakdown,
    DocumentType,
    PipelineResult,
)


@pytest.fixture
def client() -> TestClient:
    from doc_pipeline.api import app
    return TestClient(app)


@pytest.fixture
def mock_pipeline_result() -> PipelineResult:
    return PipelineResult(
        document_type=DocumentType.CNI,
        data=CNIData(nom="DUPONT", prenom="Jean", numero="XX123456"),
        confidence=ConfidenceBreakdown(ocr_score=0.9, validation_score=0.8, llm_score=0.85),
        requires_review=False,
        pdf_path=None,
        warnings=[],
        execution_trace=["ocr:done", "classify:done"],
    )


class TestHealthEndpoint:
    def test_health_ok(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


class TestProcessEndpoint:
    def test_process_returns_result(
        self, client: TestClient, mock_pipeline_result: PipelineResult
    ) -> None:
        with patch("doc_pipeline.api._get_pipeline") as mock_get:
            mock_pipeline = MagicMock()
            mock_pipeline.process.return_value = mock_pipeline_result
            mock_get.return_value = mock_pipeline

            fake_image = BytesIO(b"\xff\xd8\xff" + b"\x00" * 100)
            resp = client.post(
                "/process",
                files={"file": ("test.jpg", fake_image, "image/jpeg")},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["document_type"] == "CNI"
        assert body["confidence_score"] > 0
        assert body["requires_review"] is False
        assert "request_id" in body

    def test_process_file_too_large(self, client: TestClient) -> None:
        from doc_pipeline.api import _settings
        max_bytes = _settings.api.max_upload_size_mb * 1024 * 1024
        big_file = BytesIO(b"\x00" * (max_bytes + 1))
        resp = client.post(
            "/process",
            files={"file": ("big.jpg", big_file, "image/jpeg")},
        )
        assert resp.status_code == 413


class TestPdfEndpoint:
    def test_pdf_not_found(self, client: TestClient) -> None:
        resp = client.get("/pdf/nonexistent_file.pdf")
        assert resp.status_code == 404

    def test_pdf_invalid_extension_rejected(self, client: TestClient) -> None:
        resp = client.get("/pdf/malicious.exe")
        assert resp.status_code == 404
