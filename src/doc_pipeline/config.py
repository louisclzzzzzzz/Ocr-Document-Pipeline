from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_CONFIG_PATH = Path(__file__).parents[3] / "config.yaml"


def _load_yaml() -> dict[str, Any]:
    if _CONFIG_PATH.exists():
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f) or {}
    return {}


class LLMConfig(BaseModel):
    backend: str = "ollama"
    model: str = "llama3:8b"
    temperature: float = 0.0
    base_url: str = "http://localhost:11434"
    timeout: int = 60


class OCRConfig(BaseModel):
    engine: str = "paddleocr"
    lang: str = "fr"
    use_gpu: bool = False


class ClassificationConfig(BaseModel):
    keyword_threshold: float = 0.6
    keywords: dict[str, list[str]] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    confidence_threshold: float = 0.85
    temp_dir: Path = Path("/tmp/doc_pipeline")


class PDFConfig(BaseModel):
    template_dir: Path = Path("templates")
    output_dir: Path = Path("/tmp/doc_pipeline/output")


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    max_upload_size_mb: int = 10


class LoggingConfig(BaseModel):
    level: str = "INFO"
    mask_sensitive: bool = True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOC_PIPELINE__",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    llm: LLMConfig = Field(default_factory=LLMConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    pdf: PDFConfig = Field(default_factory=PDFConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls) -> Settings:
        raw = _load_yaml()
        return cls.model_validate(raw)


def get_settings() -> Settings:
    return Settings.from_yaml()
