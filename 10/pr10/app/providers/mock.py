"""Детермінований підставний провайдер для розробки й відтворення збоїв."""

import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "120"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "25"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")
RETRY_AFTER = float(os.getenv("MOCK_RETRY_AFTER", "2"))
TIMEOUT_MS = int(os.getenv("MOCK_TIMEOUT_MS", "60000"))
MID_STREAM_AFTER = max(1, int(os.getenv("MOCK_MID_STREAM_AFTER", "3")))


def _wait(ms: int, cancel_event: threading.Event | None) -> None:
    """Очікування, яке можна перервати на вимогу скасування."""
    seconds = max(0, ms) / 1000
    if cancel_event is not None:
        if cancel_event.wait(seconds):
            raise ProviderError("cancelled", "Генерацію скасовано оператором.")
    elif seconds:
        time.sleep(seconds)


def _reply_for(request: Request) -> str:
    request_id = str(request.metadata.get("request_id", ""))
    sample_path = Path(__file__).resolve().parents[2] / "samples" / "requests.json"
    try:
        samples = json.loads(sample_path.read_text(encoding="utf-8"))
        for sample in samples:
            if sample.get("id") == request_id:
                return str(sample.get("reply_example") or "Чернетку підготовлено. Перевірте факти перед надсиланням.")
    except (OSError, ValueError, TypeError):
        pass
    # Резервний текст корисний і для ізольованих тестів без каталогу samples.
    last_user = next((m.get("content", "") for m in reversed(request.messages)
                      if m.get("role") == "user"), "")
    excerpt = str(last_user).strip().replace("\n", " ")[:100]
    return f"Добрий день! Дякуємо за звернення. {excerpt} Чернетку сформовано за наданими фактами."


def _failure_kind(request: Request) -> str | None:
    sequence = request.metadata.get("mock_failure_sequence")
    if isinstance(sequence, list):
        return str(sequence.pop(0)) if sequence else None
    forced = request.metadata.get("mock_failure_kind")
    if forced:
        return str(forced)
    rate = max(0.0, min(1.0, float(request.metadata.get("mock_failure_rate", FAILURE_RATE))))
    if rate and random.random() < rate:
        return str(request.metadata.get("mock_failure_kind_default", FAILURE_KIND))
    return None


class MockProvider:
    """Провайдер без мережі: повертає reply_example і відтворює збої."""

    name = "mock"
    model = "mock-1"

    def complete(self, request: Request) -> Result:
        started = time.monotonic()
        chunks = list(self.stream(request))
        text = "".join(chunk.text for chunk in chunks)
        usage = next((chunk.usage for chunk in reversed(chunks) if chunk.usage), None)
        return Result(text=text, provider=self.name, model=self.model, usage=usage,
                      finish_reason="stop", elapsed=time.monotonic() - started)

    def stream(self, request: Request) -> Iterator[Chunk]:
        cancel_event = request.metadata.get("_cancel_event")
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderError("cancelled", "Генерацію скасовано оператором.")

        failure = _failure_kind(request)
        if failure == "timeout":
            _wait(int(request.metadata.get("mock_timeout_ms", TIMEOUT_MS)), cancel_event)
            raise ProviderError("timeout", "Підставний провайдер не відповів вчасно.", retryable=True)
        if failure == "rate_limit":
            raise ProviderError("rate_limit", "Підставний провайдер тимчасово обмежив частоту.",
                                 retryable=True, retry_after=RETRY_AFTER)
        if failure == "unavailable":
            raise ProviderError("unavailable", "Підставний провайдер тимчасово недоступний.", retryable=True)
        if failure == "auth":
            raise ProviderError("auth", "Провайдер не прийняв облікові дані.", retryable=False)
        if failure == "bad_request":
            raise ProviderError("bad_request", "Провайдер відхилив запит.", retryable=False)

        _wait(int(request.metadata.get("mock_first_delay_ms", FIRST_DELAY_MS)), cancel_event)
        reply = _reply_for(request)
        # Фрагменти достатньо короткі, щоб інтерфейс показував поступове надходження.
        chunks = [reply[i:i + 22] for i in range(0, len(reply), 22)] or [""]
        for index, part in enumerate(chunks, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise ProviderError("cancelled", "Генерацію скасовано оператором.")
            yield Chunk(text=part)
            if failure == "mid_stream" and index >= MID_STREAM_AFTER:
                raise ProviderError("unavailable", "Потік обірвався під час передавання чернетки.",
                                     retryable=True)
            if index < len(chunks):
                _wait(int(request.metadata.get("mock_delay_ms", DELAY_MS)), cancel_event)

        approx_tokens = max(1, len(reply) // 4)
        yield Chunk(text="", usage={"prompt_tokens": 0, "completion_tokens": approx_tokens,
                                     "total_tokens": approx_tokens}, finish_reason="stop")
