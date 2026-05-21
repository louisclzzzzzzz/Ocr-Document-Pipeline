from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from loguru import logger
from pydantic import BaseModel

from doc_pipeline.config import get_settings
from doc_pipeline.models import DocumentType, PipelineResult
from doc_pipeline.pipeline import DocumentPipeline

app = FastAPI(title="Doc Pipeline API", version="0.1.0")

_pipeline: DocumentPipeline | None = None
_settings = get_settings()
_upload_dir = _settings.pipeline.temp_dir / "uploads"
_upload_dir.mkdir(parents=True, exist_ok=True)


def _get_pipeline() -> DocumentPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = DocumentPipeline()
    return _pipeline


class ProcessResponse(BaseModel):
    request_id: str
    document_type: DocumentType
    data: dict  # type: ignore[type-arg]
    confidence_score: float
    requires_review: bool
    pdf_url: str | None
    warnings: list[str]
    execution_trace: list[str]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "0.1.0"}


@app.post("/process", response_model=ProcessResponse)
async def process_document(file: UploadFile) -> ProcessResponse:
    max_bytes = _settings.api.max_upload_size_mb * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Fichier trop volumineux (max {_settings.api.max_upload_size_mb} MB)",
        )

    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    request_id = uuid.uuid4().hex
    upload_path = _upload_dir / f"{request_id}{suffix}"
    upload_path.write_bytes(content)
    logger.info(f"[{request_id}] Upload reçu : {file.filename} ({len(content)//1024} KB)")

    try:
        result: PipelineResult = _get_pipeline().process(upload_path)
    except Exception as e:
        logger.error(f"[{request_id}] Pipeline error : {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
    finally:
        upload_path.unlink(missing_ok=True)

    pdf_url = f"/pdf/{result.pdf_path.name}" if result.pdf_path else None

    return ProcessResponse(
        request_id=request_id,
        document_type=result.document_type,
        data=result.data.model_dump() if result.data else {},
        confidence_score=round(result.confidence_score, 4),
        requires_review=result.requires_review,
        pdf_url=pdf_url,
        warnings=result.warnings,
        execution_trace=result.execution_trace,
    )


@app.get("/pdf/{filename}")
def download_pdf(filename: str) -> FileResponse:
    pdf_path = _settings.pdf.output_dir / filename
    if not pdf_path.exists() or pdf_path.suffix != ".pdf":
        raise HTTPException(status_code=404, detail="PDF introuvable")
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=filename,
    )


def run() -> None:
    import uvicorn
    s = _settings.api
    uvicorn.run("doc_pipeline.api:app", host=s.host, port=s.port, reload=False)
