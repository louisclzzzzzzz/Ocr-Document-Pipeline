# doc-pipeline

> OCR pipeline for French administrative documents — runs fully local by default (GDPR-compliant), with optional cloud LLM backends.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://www.python.org/)
[![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR-orange)](https://github.com/PaddlePaddle/PaddleOCR)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Pydantic](https://img.shields.io/badge/Validation-Pydantic%20v2-E92063)](https://docs.pydantic.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-71%20unit%20tests-brightgreen)](tests/)

---

## What it does

Given an image of a French administrative document, the pipeline:

1. **Preprocesses** the image (OpenCV: contour detection, perspective warp, denoising)
2. **Runs OCR** (PaddleOCR) → text blocks with bounding boxes and confidence scores
3. **Classifies** the document type (keyword scoring, with LLM fallback)
4. **Extracts** structured fields via an LLM using [instructor](https://github.com/jxnl/instructor) → validated Pydantic models
5. **Validates** domain rules (IBAN mod-97, MRZ checksums, French date/address formats)
6. **Fills a PDF form** (AcroForm) with the extracted data
7. Returns a `PipelineResult` with a weighted confidence score and a `requires_review` flag

**Supported document types:** CNI (national ID card) · RIB (bank account statement) · Justificatif de domicile (proof of address)

---

## Key features

- **Privacy-first:** all processing runs locally with Ollama by default — no data leaves the machine
- **Weighted confidence score:** OCR (40%) + domain validation (40%) + classification (20%)
- **Three interfaces:** REST API (FastAPI), CLI (`doc-pipeline`), and Streamlit demo
- **Swappable LLM backend:** Ollama · OpenAI · Anthropic — one config line to switch
- **GDPR logging:** IBAN and ID numbers are masked in all log output

---

## Project structure

```
doc-pipeline/
├── src/doc_pipeline/       # Core package
│   ├── pipeline.py         # DocumentPipeline — main orchestrator
│   ├── preprocessing.py    # OpenCV image preprocessing
│   ├── ocr.py              # PaddleOCR engine + abstract interface
│   ├── classifier.py       # Keyword scoring + LLM fallback
│   ├── validators.py       # IBAN, MRZ, date, address validation
│   ├── llm_client.py       # Ollama / OpenAI / Anthropic via instructor
│   ├── pdf_filler.py       # AcroForm PDF filler (pypdf)
│   ├── models.py           # Pydantic schemas + enums
│   ├── config.py           # pydantic-settings + YAML config
│   ├── api.py              # FastAPI app
│   ├── cli.py              # CLI (argparse)
│   └── extractors/         # Per-document-type structured extractors
│       ├── cni.py
│       ├── rib.py
│       └── justif_domicile.py
├── templates/
│   ├── fiche_client.pdf    # AcroForm template
│   └── field_mappings/     # Pydantic field → PDF field mappings (YAML)
├── examples/               # Runnable usage examples per document type
├── scripts/
│   ├── generate_template.py
│   └── demo_streamlit.py
├── tests/                  # 71 unit tests
├── config.yaml             # Default configuration
├── pyproject.toml
└── .env.example
```

---

## Installation

**Prerequisites:** Python 3.11+ and [Ollama](https://ollama.com)

```bash
# Install Ollama (macOS)
brew install ollama
ollama serve &
ollama pull gemma4:latest
```

```bash
git clone https://github.com/YOUR_USERNAME/doc-pipeline.git
cd doc-pipeline

python -m venv .venv && source .venv/bin/activate

pip install -e ".[dev]"

# Apple Silicon (M-series): install PaddlePaddle CPU wheel explicitly
pip install paddlepaddle paddleocr

# Generate the PDF template
python scripts/generate_template.py
```

```bash
# Copy and edit environment variables (optional — overrides config.yaml)
cp .env.example .env
```

---

## Usage

### CLI

```bash
# Process a document
doc-pipeline process my_id_card.jpg

# JSON output
doc-pipeline process my_rib.jpg --json

# Cloud backend (requires OPENAI_API_KEY in .env)
doc-pipeline process proof_of_address.jpg --backend openai --model gpt-4o

# Verbose mode
doc-pipeline process doc.jpg -v

# Start the API server
doc-pipeline serve --port 8000
```

### REST API

```bash
# Start the server
doc-pipeline serve

# Process a document
curl -X POST http://localhost:8000/process -F "file=@my_id_card.jpg"

# Health check
curl http://localhost:8000/health

# Download the generated PDF
curl http://localhost:8000/pdf/cni_abc12345.pdf -o output.pdf
```

### Streamlit demo

```bash
streamlit run scripts/demo_streamlit.py
```

### Python

```python
from doc_pipeline import DocumentPipeline
from pathlib import Path

pipeline = DocumentPipeline()
result = pipeline.process(Path("my_id_card.jpg"))

print(result.document_type)     # DocumentType.CNI
print(result.confidence.total)  # 0.91
print(result.requires_review)   # False
print(result.data)              # CNIData(last_name=..., first_name=..., ...)
```

---

## Configuration

Edit `config.yaml` to change the LLM backend, OCR engine, confidence threshold, or logging:

```yaml
llm:
  backend: ollama        # ollama | openai | anthropic
  model: gemma4:latest
  temperature: 0

pipeline:
  confidence_threshold: 0.85   # below this → requires_review: true

logging:
  mask_sensitive: true         # GDPR: masks IBAN and ID numbers in logs
```

Environment variables override any `config.yaml` value:

```bash
DOC_PIPELINE__LLM__BACKEND=openai
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Tests

```bash
# Run all 71 unit tests
pytest

# With coverage report
pytest --cov=doc_pipeline --cov-report=html

# Integration tests (requires real images in tests/samples/)
pytest -k "sample"
```

---

## License

[MIT](LICENSE)
