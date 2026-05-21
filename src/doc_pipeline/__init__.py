from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["DocumentPipeline", "DocumentType", "PipelineResult"]


def __getattr__(name: str) -> object:
    if name == "DocumentPipeline":
        from doc_pipeline.pipeline import DocumentPipeline
        return DocumentPipeline
    if name in ("DocumentType", "PipelineResult"):
        import doc_pipeline.models as _m
        return getattr(_m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

