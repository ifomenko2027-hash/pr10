"""Фонові задачі: чернетка генерується не в HTTP-запиті, а окремо.

`POST /api/drafts` повертається одразу з номером чернетки, а робота
триває у фоні: сторінка дізнається про стан через потік подій
(`GET /api/drafts/{id}/events`) або знімок (`GET /api/drafts/{id}`) і
може скасувати її (`POST /api/drafts/{id}/cancel`). Так чернетка не
прив'язана до одного HTTP-зʼєднання: сторінку можна перезавантажити,
а потім відкрити ту саму чернетку й побачити все, що встигло статися.

Модуль не знає, як влаштований шлюз і що саме генерується; він знає
лише `Draft`, події і те, що робота виконується не в потоці запиту.

Що тут дано готовим — реєстр чернеток і події. `emit` додає подію до
журналу чернетки й будить тих, хто чекає; `subscribe` віддає події
від указаного номера і далі в міру надходження, доки чернетка не
дійде до кінцевого статусу. Веб-рівень перетворює це на
server-sent events; реалізація фонової роботи до цього не торкається.

Заготовки — `start` і `cancel`. Рішення з розділу 2 практичної роботи:

* у чому виконувати: потік на чернетку, пул потоків, asyncio-задача?
  Що обмежує кількість одночасних робіт — це чи шлюз;
* порядок дій у фоновій роботі: яку подію й який статус виставити
  спершу, що робити з фрагментами, що — з результатом і з помилкою.
  Жоден виняток не має лишити чернетку в стані `running`;
* скасування — спільне: фонова робота сама перевіряє прапорець між
  фрагментами й спробами. Хто його ставить, де він живе, що
  відбувається з текстом, який уже надіслано, і чи може скасована
  чернетка потім стати `done`, якщо потік завершився пізніше;
* `cancel` для чернетки, яка вже завершена чи не існує, — помилка якого
  роду і з яким HTTP-статусом;
* що буває зі старими чернетками: реєстр у памʼяті росте з кожною.
  Скільки тримати і коли прибирати.

Події, які розуміє сторінка (інші вона показує як є):

    status     {"status": "running", "attempt": 1, "provider": "openai",
                "fallback": false, "detail": "…"}
    delta      {"text": "…"}                      приріст тексту
    done       {"text": "…", "provider": "…", "model": "…",
                "usage": {...}, "elapsed": {...}, "attempts": 2,
                "fallback": false, "warnings": ["…"]}
    error      {"kind": "timeout", "message": "…", "retryable": true}
    cancelled  {}

Поля — відправна точка; змінюючи їх, змініть і сторінку.
"""

import datetime
import threading
import uuid
import os
from dataclasses import dataclass, field
from typing import Iterator

from .providers.base import ProviderError

# Статуси, після яких подій більше не буде.
TERMINAL = {"done", "failed", "cancelled"}


@dataclass
class Draft:
    """Стан однієї чернетки — те, що зберігається в реєстрі і йде на
    сторінку як знімок.

    `status` — `queued`, `running`, `done`, `failed`, `cancelled`.
    `text` — накопичений текст. `attempts`, `provider`, `model`,
    `fallback` — звідки взявся результат. `error` — остаточна помилка,
    якщо є: `kind`, `message`, `retryable`. `elapsed` — секунди, наприклад
    `{"first_token": 0.8, "total": 4.1}`. `warnings` — зауваження до
    чернетки з `drafting.check`. `events` — журнал подій для потоку;
    у знімок на сторінку не входить.
    """

    draft_id: str
    request_id: str
    client: str
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)


_drafts: dict[str, Draft] = {}
_order: list[str] = []
_lock = threading.Lock()
_changed = threading.Condition(_lock)
_cancel_events: dict[str, threading.Event] = {}
MAX_DRAFTS = max(20, int(os.getenv("DRAFT_RETENTION_MAX", "200")))


class DraftNotFound(Exception):
    pass


class DraftConflict(Exception):
    pass


def _record_locked(draft: Draft, event: str, data: dict | None = None) -> None:
    draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
    draft.updated_at = _now()
    _changed.notify_all()


def _prune_locked() -> None:
    if len(_order) <= MAX_DRAFTS:
        return
    for draft_id in list(reversed(_order)):
        if len(_order) <= MAX_DRAFTS:
            break
        draft = _drafts.get(draft_id)
        if draft is not None and draft.status in TERMINAL:
            _drafts.pop(draft_id, None)
            _cancel_events.pop(draft_id, None)
            _order.remove(draft_id)


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def new_draft(request_id: str, client: str) -> Draft:
    """Створити чернетку зі статусом `queued` і зареєструвати її.
    Роботу не запускає — це справа `start`."""
    draft = Draft(draft_id=uuid.uuid4().hex[:8], request_id=request_id, client=client,
                  created_at=_now(), updated_at=_now())
    with _lock:
        _drafts[draft.draft_id] = draft
        _order.insert(0, draft.draft_id)
        _cancel_events[draft.draft_id] = threading.Event()
        _prune_locked()
    return draft


def get(draft_id: str) -> Draft | None:
    with _lock:
        return _drafts.get(draft_id)


def list_drafts(limit: int = 50) -> list[Draft]:
    """Чернетки, нові першими."""
    with _lock:
        return [_drafts[i] for i in _order[:limit]]


def emit(draft: Draft, event: str, data: dict | None = None) -> None:
    """Додати подію до журналу чернетки й розбудити підписників.

    Статус і текст чернетки ця функція не змінює — це робить фонова
    робота разом із подією, під тим самим замком, якщо їй потрібна
    узгодженість між знімком і потоком.
    """
    with _changed:
        draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
        draft.updated_at = _now()
        _changed.notify_all()


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    """Віддавати події чернетки, починаючи з номера `since + 1`.

    Спершу — ті, що вже є, потім — нові в міру надходження. Завершується,
    коли чернетка в кінцевому статусі й усі події віддано, або коли
    чернетки немає. Якщо подій немає довше за `heartbeat` секунд, віддає
    `None`: веб-рівень надсилає порожній коментар, щоб зʼєднання не
    закрив проксі і щоб помітити, що клієнт відключився.
    """
    while True:
        with _changed:
            draft = _drafts.get(draft_id)
            if draft is None:
                return
            pending = draft.events[since:]
            if not pending:
                if draft.status in TERMINAL:
                    return
                _changed.wait(timeout=heartbeat)
                pending = draft.events[since:]
        if not pending:
            yield None
            continue
        for event in pending:
            yield event
        since += len(pending)


def _finish_cancelled(draft: Draft) -> None:
    with _changed:
        if draft.status in TERMINAL:
            return
        draft.status = "cancelled"
        _record_locked(draft, "cancelled", {})


def _run(draft: Draft, sample: dict, cancel_event: threading.Event) -> None:
    # Імпорт усередині робочого потоку: реєстр jobs не залежить від деталей шлюзу.
    from . import drafting, gateway

    with _changed:
        if cancel_event.is_set():
            draft.status = "cancelled"
            _record_locked(draft, "cancelled", {})
            return
        draft.status = "running"
        _record_locked(draft, "status", {"status": "running", "detail": "підготовка запиту"})

    def status(data: dict) -> None:
        with _changed:
            if draft.status in TERMINAL or cancel_event.is_set():
                return
            draft.status = data.get("status", "running")
            if "attempt" in data:
                draft.attempts = max(draft.attempts, int(data["attempt"]))
            if data.get("provider"):
                draft.provider = str(data["provider"])
            if "fallback" in data:
                draft.fallback = bool(data["fallback"])
            _record_locked(draft, "status", data)

    def delta(part: str) -> None:
        if not part:
            return
        with _changed:
            if draft.status in TERMINAL or cancel_event.is_set():
                return
            draft.text += part
            _record_locked(draft, "delta", {"text": part})

    try:
        request = drafting.build_request(sample)
        result = gateway.generate(request, delta, status, cancel_event.is_set)
        with _changed:
            if cancel_event.is_set():
                draft.status = "cancelled"
                _record_locked(draft, "cancelled", {})
                return
            draft.status = "done"
            draft.text = result.text
            draft.attempts = result.attempts
            draft.provider = result.provider
            draft.model = result.model
            draft.fallback = result.fallback
            draft.usage = result.usage
            draft.elapsed = {"first_token": result.first_token, "total": result.elapsed}
            draft.warnings = drafting.check(result.text, sample)
            _record_locked(draft, "done", {
                "text": draft.text, "provider": draft.provider, "model": draft.model,
                "usage": draft.usage, "elapsed": draft.elapsed, "attempts": draft.attempts,
                "fallback": draft.fallback, "warnings": draft.warnings,
            })
    except ProviderError as exc:
        if exc.kind == "cancelled" or cancel_event.is_set():
            _finish_cancelled(draft)
            return
        with _changed:
            if draft.status in TERMINAL:
                return
            draft.status = "failed"
            draft.error = {"kind": exc.kind, "message": exc.message, "retryable": exc.retryable,
                           "request_id": draft.draft_id}
            _record_locked(draft, "error", draft.error)
    except BaseException as exc:
        # Жоден неочікуваний виняток не повинен лишити задачу в running.
        with _changed:
            if draft.status in TERMINAL:
                return
            if cancel_event.is_set():
                draft.status = "cancelled"
                _record_locked(draft, "cancelled", {})
            else:
                draft.status = "failed"
                draft.error = {"kind": "unknown", "message": "Внутрішній збій під час підготовки чернетки.",
                               "retryable": False, "request_id": draft.draft_id}
                _record_locked(draft, "error", draft.error)


def start(sample: dict, client: str) -> Draft:
    """Створити чернетку, запустити daemon-потік і негайно повернути стан."""
    if not sample:
        raise DraftNotFound("Звернення не знайдено.")
    draft = new_draft(str(sample.get("id", "")), client)
    with _lock:
        cancel_event = _cancel_events[draft.draft_id]
    worker = threading.Thread(target=_run, args=(draft, sample, cancel_event),
                              name=f"draft-{draft.draft_id}", daemon=True)
    try:
        worker.start()
    except Exception:
        with _changed:
            draft.status = "failed"
            draft.error = {"kind": "unknown", "message": "Не вдалося запустити фонову генерацію.",
                           "retryable": True, "request_id": draft.draft_id}
            _record_locked(draft, "error", draft.error)
        raise
    return draft


def cancel(draft_id: str) -> Draft:
    """Виставити спільний прапорець скасування; завершення робить worker."""
    with _changed:
        draft = _drafts.get(draft_id)
        if draft is None:
            raise DraftNotFound("Такої чернетки не існує.")
        if draft.status in TERMINAL:
            raise DraftConflict(f"Чернетка вже завершена зі статусом «{draft.status}».")
        cancel_event = _cancel_events.get(draft_id)
        if cancel_event is not None:
            cancel_event.set()
        _record_locked(draft, "status", {"status": draft.status, "detail": "отримано запит на скасування"})
        return draft
