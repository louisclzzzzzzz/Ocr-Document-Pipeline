from __future__ import annotations

import json
import sys
from pathlib import Path

from loguru import logger


def _setup_logging(level: str = "INFO") -> None:
    logger.remove()
    logger.add(sys.stderr, level=level, format="{time:HH:mm:ss} | {level:<7} | {message}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="doc-pipeline — traitement OCR de documents administratifs français"
    )
    sub = parser.add_subparsers(dest="command")

    # process
    p_proc = sub.add_parser("process", help="Traite un document image")
    p_proc.add_argument("image", type=Path, help="Chemin vers l'image")
    p_proc.add_argument("--backend", choices=["ollama", "openai", "anthropic"], default="ollama")
    p_proc.add_argument("--model", default=None)
    p_proc.add_argument("--json", action="store_true", dest="as_json", help="Sortie JSON")
    p_proc.add_argument("--verbose", "-v", action="store_true")

    # serve
    p_serve = sub.add_parser("serve", help="Lance l'API FastAPI")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "process":
        _setup_logging("DEBUG" if args.verbose else "INFO")
        _cmd_process(args)
    elif args.command == "serve":
        _setup_logging()
        _cmd_serve(args)
    else:
        parser.print_help()


def _cmd_process(args: object) -> None:
    from doc_pipeline.config import get_settings
    from doc_pipeline.llm_client import build_llm_client
    from doc_pipeline.pipeline import DocumentPipeline

    settings = get_settings()
    llm = build_llm_client(
        backend=args.backend,
        model=args.model or settings.llm.model,
        base_url=settings.llm.base_url,
    )
    pipeline = DocumentPipeline(settings=settings, llm_client=llm)
    result = pipeline.process(args.image)

    if args.as_json:
        print(json.dumps({
            "document_type": result.document_type.value,
            "confidence_score": round(result.confidence_score, 4),
            "requires_review": result.requires_review,
            "data": result.data.model_dump() if result.data else None,
            "pdf_path": str(result.pdf_path) if result.pdf_path else None,
            "warnings": result.warnings,
        }, ensure_ascii=False, indent=2))
    else:
        print(f"\n{'='*50}")
        print(f"  Type        : {result.document_type.value}")
        print(f"  Confiance   : {result.confidence_score:.0%}")
        print(f"  Révision    : {'⚠ OUI' if result.requires_review else '✓ NON'}")
        if result.data:
            print("  Données     :")
            for k, v in result.data.model_dump(exclude_none=True).items():
                print(f"    {k:20s}: {v}")
        if result.pdf_path:
            print(f"  PDF         : {result.pdf_path}")
        if result.warnings:
            print("  Warnings    :")
            for w in result.warnings:
                print(f"    ⚠ {w}")
        print(f"{'='*50}\n")


def _cmd_serve(args: object) -> None:
    import uvicorn
    uvicorn.run(
        "doc_pipeline.api:app",
        host=args.host,
        port=args.port,
        reload=False,
    )
