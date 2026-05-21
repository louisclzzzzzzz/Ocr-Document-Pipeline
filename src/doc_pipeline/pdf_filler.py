from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from loguru import logger
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject


def _load_mapping(mapping_path: Path) -> dict[str, str]:
    with open(mapping_path) as f:
        raw = yaml.safe_load(f)
    return {k: v for k, v in raw.items() if not k.startswith("#")}


def fill_pdf(
    template_path: Path,
    output_path: Path,
    field_values: dict[str, str],
    *,
    flatten: bool = False,
) -> Path:
    """
    Remplit un AcroForm PDF avec les valeurs fournies.

    field_values : {nom_champ_pdf: valeur}
    flatten      : si True, rend les champs non-éditables (aplatissement).
    """
    reader = PdfReader(str(template_path))
    writer = PdfWriter()
    writer.append(reader)

    filled_count = 0
    for page in writer.pages:
        if "/Annots" not in page:
            continue
        for annot in page["/Annots"]:  # type: ignore[index]
            obj = annot.get_object()
            field_name = obj.get("/T")
            if field_name and field_name in field_values:
                value = field_values[field_name]
                obj.update({
                    NameObject("/V"): NameObject(f"/{value}") if value.startswith("/") else
                    # Valeur texte classique
                    obj.__class__(value),
                })
                if flatten:
                    obj.update({NameObject("/Ff"): NameObject("1")})
                filled_count += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        writer.write(f)

    logger.info(f"PDF rempli : {filled_count} champ(s) → {output_path}")
    return output_path


def fill_pdf_from_model(
    template_path: Path,
    output_path: Path,
    model_data: Any,
    mapping_path: Path,
) -> Path:
    """
    Remplit un PDF en appliquant le mapping YAML entre champs Pydantic et champs PDF.
    """
    mapping = _load_mapping(mapping_path)
    model_dict = model_data.model_dump(exclude_none=True)

    field_values: dict[str, str] = {}
    for pydantic_field, pdf_field in mapping.items():
        value = model_dict.get(pydantic_field)
        if value is not None:
            field_values[pdf_field] = str(value)

    return fill_pdf(template_path, output_path, field_values)
