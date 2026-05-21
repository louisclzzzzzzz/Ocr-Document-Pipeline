"""Exemple : traitement d'un Relevé d'Identité Bancaire."""
from pathlib import Path

from doc_pipeline.config import get_settings
from doc_pipeline.llm_client import build_llm_client
from doc_pipeline.models import RIBData
from doc_pipeline.pipeline import DocumentPipeline
from doc_pipeline.validators import mask_iban

IMAGE = Path("tests/samples/rib_sample.jpg")  # remplacer par votre image


def main() -> None:
    settings = get_settings()
    llm = build_llm_client(backend="ollama", model="llama3:8b")
    pipeline = DocumentPipeline(settings=settings, llm_client=llm)

    result = pipeline.process(IMAGE)

    print(f"Type     : {result.document_type.value}")
    print(f"Confiance: {result.confidence_score:.0%}")
    print(f"Révision : {'Oui' if result.requires_review else 'Non'}")

    if isinstance(result.data, RIBData):
        print(f"\nTitulaire: {result.data.titulaire}")
        iban_display = mask_iban(result.data.iban) if result.data.iban else "N/A"
        print(f"IBAN     : {iban_display}")
        print(f"BIC      : {result.data.bic}")
        print(f"Banque   : {result.data.banque}")

    if result.pdf_path:
        print(f"\nFiche PDF: {result.pdf_path}")


if __name__ == "__main__":
    main()
