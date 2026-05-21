from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypeVar

from loguru import logger
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(ABC):
    """Interface abstraite — Ollama, OpenAI, Anthropic."""

    @abstractmethod
    def extract_structured(
        self,
        prompt: str,
        response_model: type[T],
        *,
        system: str | None = None,
    ) -> T:
        ...

    @abstractmethod
    def classify(self, prompt: str) -> str:
        """Retourne une réponse texte brute (pour la classification zero-shot)."""
        ...


class OllamaClient(LLMClient):
    """
    Client Ollama via l'API OpenAI-compatible.
    Utilise `instructor` pour garantir la sortie structurée.
    """

    def __init__(
        self, model: str = "llama3:8b", base_url: str = "http://localhost:11434", timeout: int = 60
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._timeout = timeout
        self._client: Any = None
        self._instructor_client: Any = None

    def _get_clients(self) -> tuple[Any, Any]:
        if self._client is None:
            try:
                import instructor
                from openai import OpenAI
            except ImportError as e:
                raise ImportError("Installez : pip install instructor openai") from e

            self._client = OpenAI(
                base_url=f"{self._base_url}/v1",
                api_key="ollama",
                timeout=self._timeout,
            )
            self._instructor_client = instructor.from_openai(
                self._client,
                mode=instructor.Mode.JSON,
            )
        return self._client, self._instructor_client

    def extract_structured(self, prompt: str, response_model: type[T], *, system: str | None = None) -> T:  # noqa: E501
        _, iclient = self._get_clients()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        logger.debug(f"Ollama structured extraction → modèle {self._model}")
        return iclient.chat.completions.create(  # type: ignore[no-any-return]
            model=self._model,
            messages=messages,
            response_model=response_model,
            temperature=0,
        )

    def classify(self, prompt: str) -> str:
        client, _ = self._get_clients()
        logger.debug(f"Ollama classify → modèle {self._model}")
        response = client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content or ""


class OpenAIClient(LLMClient):
    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None) -> None:
        self._model = model
        self._api_key = api_key
        self._instructor_client: Any = None

    def _get_client(self) -> Any:
        if self._instructor_client is None:
            try:
                import instructor
                from openai import OpenAI
            except ImportError as e:
                raise ImportError("Installez : pip install instructor openai") from e
            self._instructor_client = instructor.from_openai(
                OpenAI(api_key=self._api_key),
                mode=instructor.Mode.TOOLS,
            )
        return self._instructor_client

    def extract_structured(self, prompt: str, response_model: type[T], *, system: str | None = None) -> T:  # noqa: E501
        client = self._get_client()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return client.chat.completions.create(  # type: ignore[no-any-return]
            model=self._model,
            messages=messages,
            response_model=response_model,
            temperature=0,
        )

    def classify(self, prompt: str) -> str:
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""


class AnthropicClient(LLMClient):
    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None) -> None:
        self._model = model
        self._api_key = api_key
        self._instructor_client: Any = None

    def _get_client(self) -> Any:
        if self._instructor_client is None:
            try:
                import anthropic
                import instructor
            except ImportError as e:
                raise ImportError("Installez : pip install instructor anthropic") from e
            self._instructor_client = instructor.from_anthropic(
                anthropic.Anthropic(api_key=self._api_key)
            )
        return self._instructor_client

    def extract_structured(self, prompt: str, response_model: type[T], *, system: str | None = None) -> T:  # noqa: E501
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
            "response_model": response_model,
        }
        if system:
            kwargs["system"] = system
        return client.messages.create(**kwargs)  # type: ignore[no-any-return]

    def classify(self, prompt: str) -> str:
        import anthropic
        client = anthropic.Anthropic(api_key=self._api_key)
        resp = client.messages.create(
            model=self._model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text if resp.content else ""


def build_llm_client(
    backend: str = "ollama",
    model: str | None = None,
    base_url: str = "http://localhost:11434",
    timeout: int = 60,
) -> LLMClient:
    if backend == "ollama":
        return OllamaClient(model=model or "llama3:8b", base_url=base_url, timeout=timeout)
    if backend == "openai":
        import os
        return OpenAIClient(model=model or "gpt-4o-mini", api_key=os.environ.get("OPENAI_API_KEY"))
    if backend == "anthropic":
        import os
        return AnthropicClient(model=model or "claude-sonnet-4-6", api_key=os.environ.get("ANTHROPIC_API_KEY"))  # noqa: E501
    raise ValueError(f"Backend LLM inconnu : {backend!r}. Valeurs acceptées : ollama | openai | anthropic")  # noqa: E501
