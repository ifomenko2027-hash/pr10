"""Реалізація контракту для OpenAI-сумісного Chat Completions API.

Лише цей модуль імпортує SDK openai. Решта застосунку бачить тільки
Request, Chunk, Result і ProviderError з providers.base.
"""

from typing import Iterator

from .base import Chunk, ProviderError, Request, Result


class OpenAICompatProvider:
    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - залежність встановлюється requirements
            raise ProviderError("unavailable", "Не встановлено пакет openai.", detail=str(exc)) from exc
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        # Вимикаємо приховані повтори SDK: усі спроби рахує шлюз.
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    @staticmethod
    def _map_error(exc: Exception) -> ProviderError:
        try:
            from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                                AuthenticationError, BadRequestError, InternalServerError,
                                RateLimitError)
        except ImportError:  # pragma: no cover
            return ProviderError("unknown", "Не вдалося звернутися до провайдера.", detail=repr(exc))

        if isinstance(exc, APITimeoutError):
            return ProviderError("timeout", "Провайдер не відповів вчасно.", retryable=True, detail=repr(exc))
        if isinstance(exc, RateLimitError):
            retry_after = None
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", {}) or {}
            try:
                raw = headers.get("retry-after") or headers.get("Retry-After")
                retry_after = float(raw) if raw is not None else None
            except (TypeError, ValueError):
                retry_after = None
            return ProviderError("rate_limit", "Провайдер тимчасово обмежив частоту запитів.",
                                 retryable=True, retry_after=retry_after, detail=repr(exc))
        if isinstance(exc, (APIConnectionError, InternalServerError)):
            return ProviderError("unavailable", "Провайдер тимчасово недоступний.", retryable=True, detail=repr(exc))
        if isinstance(exc, AuthenticationError):
            return ProviderError("auth", "Провайдер не прийняв облікові дані. Перевірте ключ доступу.",
                                 retryable=False, detail=repr(exc))
        if isinstance(exc, BadRequestError):
            return ProviderError("bad_request", "Провайдер відхилив запит.", retryable=False, detail=repr(exc))
        if isinstance(exc, APIStatusError):
            status = getattr(exc, "status_code", None)
            if status is not None and status >= 500:
                return ProviderError("unavailable", "Провайдер тимчасово недоступний.",
                                     retryable=True, detail=repr(exc))
            return ProviderError("bad_request", "Провайдер відхилив запит.",
                                 retryable=False, detail=repr(exc))
        return ProviderError("unknown", "Не вдалося створити чернетку через збій провайдера.",
                             retryable=False, detail=repr(exc))

    @staticmethod
    def _usage(usage) -> dict | None:
        if usage is None:
            return None
        if hasattr(usage, "model_dump"):
            return usage.model_dump()
        if isinstance(usage, dict):
            return usage
        return {key: getattr(usage, key) for key in
                ("prompt_tokens", "completion_tokens", "total_tokens") if hasattr(usage, key)} or None

    def complete(self, request: Request) -> Result:
        import time
        started = time.monotonic()
        try:
            response = self._client.chat.completions.create(
                model=request.model or self.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                timeout=self.timeout,
            )
            choice = response.choices[0]
            return Result(text=choice.message.content or "", provider=self.name,
                          model=getattr(response, "model", None) or request.model or self.model,
                          usage=self._usage(getattr(response, "usage", None)),
                          finish_reason=getattr(choice, "finish_reason", None),
                          elapsed=time.monotonic() - started)
        except Exception as exc:
            raise self._map_error(exc) from exc

    def stream(self, request: Request) -> Iterator[Chunk]:
        stream = None
        try:
            stream = self._client.chat.completions.create(
                model=request.model or self.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True,
                stream_options={"include_usage": True},
                timeout=self.timeout,
            )
            for event in stream:
                choices = getattr(event, "choices", None) or []
                text = ""
                finish_reason = None
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    text = getattr(delta, "content", None) or ""
                    finish_reason = getattr(choices[0], "finish_reason", None)
                usage = self._usage(getattr(event, "usage", None))
                if text or usage or finish_reason:
                    yield Chunk(text=text, usage=usage, finish_reason=finish_reason)
        except GeneratorExit:
            raise
        except Exception as exc:
            raise self._map_error(exc) from exc
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
