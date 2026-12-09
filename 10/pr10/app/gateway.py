"""Шлюз із трьома таймаутами, контрольованими повторами й fallback."""

import os
import queue
import random
import threading
import time
from dataclasses import replace
from typing import Callable

from dotenv import load_dotenv

from .providers.base import Provider, ProviderError, Request, Result

load_dotenv()
PROVIDER = os.getenv("LLM_PROVIDER", "mock")
FALLBACK = os.getenv("LLM_FALLBACK", "none")
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = max(1, int(os.getenv("LLM_MAX_ATTEMPTS", "3")))
BACKOFF_BASE = max(0.0, float(os.getenv("LLM_BACKOFF_BASE", "0.5")))
BACKOFF_MAX = max(BACKOFF_BASE, float(os.getenv("LLM_BACKOFF_MAX", "8")))
MAX_CONCURRENT = max(1, int(os.getenv("LLM_MAX_CONCURRENT", "2")))
MODEL = os.getenv("LLM_MODEL", "") or None
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

# Semaphore належить шлюзу, а його дозвіл звільняє саме робочий потік
# провайдера. Після таймауту повільний SDK-потік не звільнить слот завчасно.
_semaphore = threading.BoundedSemaphore(MAX_CONCURRENT)


def settings() -> dict:
    return {"provider": PROVIDER, "fallback": FALLBACK, "model": MODEL,
            "timeout": TIMEOUT, "idle_timeout": IDLE_TIMEOUT,
            "total_timeout": TOTAL_TIMEOUT, "max_attempts": MAX_ATTEMPTS,
            "max_concurrent": MAX_CONCURRENT}


def make_provider(name: str) -> Provider:
    """Зібрати mock, основний OpenAI-сумісний або іншу модель fallback."""
    normalized = (name or "mock").strip()
    if normalized == "mock":
        from .providers.mock import MockProvider
        return MockProvider()
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    api_key = os.getenv("LLM_API_KEY", "")
    model = MODEL or "gpt-4o-mini"
    if normalized not in ("openai", ""):
        model = normalized
    if not api_key:
        raise ProviderError("auth", "Не задано ключ доступу до мовної моделі.", retryable=False)
    from .providers.openai_compat import OpenAICompatProvider
    return OpenAICompatProvider(base_url=base_url, api_key=api_key,
                                model=model, timeout=TIMEOUT)


def _call_stream(provider: Provider, request: Request, *, attempt: int,
                 fallback: bool, deadline: float, on_delta: Callable[[str], None],
                 on_status: Callable[[dict], None], is_cancelled: Callable[[], bool],
                 allow_partial_retry: bool = False) -> tuple[Result, bool]:
    """Читати синхронний iterator через worker queue, щоб контролювати idle-timeout.

    Повертає (Result, чи було хоча б один текстовий фрагмент). Робочий потік
    сам звільняє semaphore навіть тоді, коли клієнтський бік уже перервався.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ProviderError("timeout", "Вичерпано загальний час генерації.", retryable=True)
    if not _semaphore.acquire(timeout=remaining):
        raise ProviderError("timeout", "Чернетка очікувала вільний слот генерації довше за бюджет.", retryable=True)

    events: queue.Queue = queue.Queue(maxsize=8)
    stop = threading.Event()
    worker_request = replace(request, metadata={**request.metadata, "_cancel_event": stop})

    def put_event(item: tuple) -> None:
        while not stop.is_set():
            try:
                events.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def worker() -> None:
        iterator = None
        try:
            iterator = provider.stream(worker_request)
            for chunk in iterator:
                if stop.is_set():
                    break
                put_event(("chunk", chunk))
            put_event(("end", None))
        except ProviderError as exc:
            put_event(("error", exc))
        except BaseException as exc:  # гарантуємо кінцевий стан і для неочікуваних збоїв
            put_event(("error", ProviderError("unknown", "Неочікуваний збій провайдера.",
                                               retryable=False, detail=repr(exc))))
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            _semaphore.release()

    thread = threading.Thread(target=worker, name=f"llm-{provider.name}-{attempt}", daemon=True)
    try:
        thread.start()
    except Exception:
        _semaphore.release()
        raise

    started = time.monotonic()
    last_activity = started
    first_token: float | None = None
    text_parts: list[str] = []
    usage = None
    finish_reason = None
    try:
        while True:
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано оператором.")
            now = time.monotonic()
            total_left = deadline - now
            attempt_left = TIMEOUT - (now - started)
            idle_left = IDLE_TIMEOUT - (now - last_activity)
            left = min(total_left, attempt_left, idle_left)
            if left <= 0:
                if total_left <= 0:
                    message = "Вичерпано загальний бюджет часу генерації."
                elif attempt_left <= 0:
                    message = "Час однієї спроби генерації вичерпано."
                else:
                    message = "Потік провайдера не надсилав фрагментів довше за таймаут бездіяльності."
                raise ProviderError("timeout", message, retryable=True)
            try:
                kind, payload = events.get(timeout=min(max(0.01, left), 0.1))
            except queue.Empty:
                continue
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано оператором.")
            if kind == "chunk":
                chunk = payload
                if chunk.usage:
                    usage = chunk.usage
                if chunk.finish_reason:
                    finish_reason = chunk.finish_reason
                if chunk.text:
                    now = time.monotonic()
                    if first_token is None:
                        first_token = now - started
                        on_status({"status": "running", "attempt": attempt,
                                   "provider": provider.name, "fallback": fallback,
                                   "first_token": round(first_token, 3)})
                    last_activity = now
                    text_parts.append(chunk.text)
                    on_delta(chunk.text)
                continue
            if kind == "error":
                raise payload
            if kind == "end":
                if not text_parts:
                    raise ProviderError("bad_request", "Провайдер повернув порожню чернетку.", retryable=False)
                elapsed = time.monotonic() - started
                return (Result(text="".join(text_parts), provider=provider.name,
                               model=getattr(provider, "model", None) or request.model or "unknown",
                               usage=usage, finish_reason=finish_reason or "stop",
                               elapsed=elapsed, attempts=attempt, fallback=fallback,
                               first_token=first_token), bool(text_parts))
    finally:
        stop.set()


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    """Запустити генерацію з обмеженнями і повернути результат або ProviderError."""
    overall_started = time.monotonic()
    deadline = overall_started + max(0.05, TOTAL_TIMEOUT)
    primary_name = PROVIDER
    primary: Provider | None = None
    last_error = ProviderError("unknown", "Не вдалося створити чернетку.", retryable=False)
    total_attempts = 0
    first_token_overall = None
    partial = False

    try:
        primary = make_provider(primary_name)
    except ProviderError as exc:
        last_error = exc

    def run_one(provider: Provider, attempt: int, fallback: bool) -> Result:
        nonlocal partial, first_token_overall
        on_status({"status": "running", "attempt": attempt, "provider": provider.name,
                   "fallback": fallback, "detail": "генерація" if not fallback else "запасний варіант"})

        def collect_delta(text: str) -> None:
            nonlocal partial, first_token_overall
            partial = True
            if first_token_overall is None:
                first_token_overall = time.monotonic() - overall_started
            on_delta(text)

        result, _ = _call_stream(provider, request, attempt=attempt, fallback=fallback,
                                 deadline=deadline, on_delta=collect_delta, on_status=on_status,
                                 is_cancelled=is_cancelled)
        return result

    if primary is not None:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано оператором.")
            if time.monotonic() >= deadline:
                last_error = ProviderError("timeout", "Вичерпано загальний бюджет часу генерації.", retryable=True)
                break
            total_attempts += 1
            try:
                result = run_one(primary, attempt, False)
                return replace(result, attempts=total_attempts,
                               elapsed=time.monotonic() - overall_started,
                               first_token=first_token_overall)
            except ProviderError as exc:
                last_error = exc
                if exc.kind == "cancelled" or is_cancelled():
                    raise ProviderError("cancelled", "Генерацію скасовано оператором.")
                # Після першого фрагмента не повторюємо: оператор уже бачив
                # частину тексту, а непозначений restart міг би змішати версії.
                if partial or not exc.retryable or attempt >= MAX_ATTEMPTS:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                exponential = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (attempt - 1)))
                delay = exc.retry_after if exc.retry_after is not None else exponential * random.uniform(0.5, 1.5)
                if delay >= remaining:
                    last_error = ProviderError(exc.kind,
                        "Провайдер попросив зачекати довше, ніж дозволяє бюджет часу.",
                        retryable=exc.retryable, retry_after=exc.retry_after, detail=exc.detail)
                    break
                on_status({"status": "running", "attempt": attempt + 1,
                           "provider": primary.name, "fallback": False,
                           "retry_in": round(delay, 2), "detail": "повторна спроба"})
                # Очікування розбите на відрізки, щоб скасування не чекало всю паузу.
                end_pause = time.monotonic() + delay
                while time.monotonic() < end_pause:
                    if is_cancelled():
                        raise ProviderError("cancelled", "Генерацію скасовано оператором.")
                    time.sleep(min(0.05, end_pause - time.monotonic()))

    if is_cancelled():
        raise ProviderError("cancelled", "Генерацію скасовано оператором.")

    # Fallback безпечний лише до першого фрагмента: після нього не змішуємо
    # вже показаний текст з іншою генерацією.
    if not partial and FALLBACK not in ("", "none", "None") and FALLBACK != primary_name:
        try:
            fallback_provider = make_provider(FALLBACK)
            on_status({"status": "running", "attempt": total_attempts + 1,
                       "provider": fallback_provider.name, "fallback": True,
                       "detail": "основний провайдер не впорався; використовується запасний"})
            total_attempts += 1
            result = run_one(fallback_provider, total_attempts, True)
            return replace(result, attempts=total_attempts, fallback=True,
                           elapsed=time.monotonic() - overall_started,
                           first_token=first_token_overall)
        except ProviderError as exc:
            if exc.kind == "cancelled" or is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано оператором.")
            # Зберігаємо вид збою останнього фактично використаного провайдера,
            # але не розкриваємо його технічні detail на сторінку.
            last_error = exc

    if partial:
        raise ProviderError(last_error.kind,
            f"{last_error.message} Частина чернетки вже надійшла; перевірте її або замовте нову.",
            retryable=last_error.retryable, retry_after=last_error.retry_after,
            detail=last_error.detail)
    raise last_error
