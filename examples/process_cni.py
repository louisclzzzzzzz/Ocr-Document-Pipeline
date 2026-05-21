"""Exemple : traitement d'une Carte Nationale d'Identité."""
from pathlib import Path

from doc_pipeline.config import get_settings
from doc_pipeline.llm_client import build_llm_client
from doc_pipeline.models import CNIData
from doc_pipeline.pipeline import DocumentPipeline

IMAGE = Path("tests/samples/cni_sample.jpg")  # remplacer par votre image


def main() -> None:
    settings = get_settings()
    llm = build_llm_client(backend="ollama", model="llama3:8b")
    pipeline = DocumentPipeline(settings=settings, llm_client=llm)

    result = pipeline.process(IMAGE)

    print(f"Type     : {result.document_type.value}")
    print(f"Confiance: {result.confidence_score:.0%}")
    print(f"Révision : {'Oui' if result.requires_review else 'Non'}")

    if isinstance(result.data, CNIData):
        print(f"\nNom      : {result.data.nom}")
        print(f"Prénom   : {result.data.prenom}")
        print(f"Né(e) le : {result.data.date_naissance}")
        print(f"N° CNI   : {'****' if result.data.numero else 'N/A'}")

    if result.pdf_path:
        print(f"\nFiche PDF: {result.pdf_path}")


if __name__ == "__main__":
    main()
