"""FastAPI-вебрівень: єдиний формат помилок і SSE для фонових чернеток."""

import json
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import gateway, jobs, limits, samples

app = FastAPI(title="Помічник оператора — ПР10")
INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class DraftIn(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    client: str = Field(default="anonymous", min_length=1, max_length=128)


def _error(status: int, kind: str, message: str, *, retryable: bool = False,
           retry_after: float | None = None, request_id: str | None = None) -> JSONResponse:
    headers = {}
    if retry_after is not None:
        headers["Retry-After"] = str(max(1, int(retry_after + 0.999)))
    return JSONResponse(status_code=status, headers=headers, content={"error": {
        "kind": kind, "message": message, "retryable": retryable,
        "request_id": request_id or uuid.uuid4().hex[:12],
    }})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return _error(400, "bad_request", "Перевірте поля запиту: request_id і client.", retryable=False)


@app.exception_handler(limits.RateLimited)
async def rate_limit_handler(request: Request, exc: limits.RateLimited):
    return _error(429, "rate_limit", "Ліміт замовлень для цього клієнта вичерпано.",
                  retryable=True, retry_after=exc.retry_after)


@app.exception_handler(jobs.DraftNotFound)
async def not_found_handler(request: Request, exc: jobs.DraftNotFound):
    return _error(404, "not_found", str(exc) or "Звернення або чернетку не знайдено.")


@app.exception_handler(jobs.DraftConflict)
async def conflict_handler(request: Request, exc: jobs.DraftConflict):
    return _error(409, "conflict", str(exc) or "Цю дію вже неможливо виконати.")


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    # Внутрішній trace залишається в серверному журналі, клієнт бачить безпечне повідомлення.
    import logging
    logging.getLogger("pr10.api").exception("Необроблена помилка запиту", exc_info=exc)
    return _error(500, "internal", "Сталася внутрішня помилка. Спробуйте ще раз пізніше.", retryable=True)


def draft_to_dict(draft: jobs.Draft) -> dict:
    data = asdict(draft)
    data["events"] = len(draft.events)
    return data


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
def api_health() -> dict:
    return {"gateway": gateway.settings(), "limits": limits.settings()}


@app.get("/api/requests")
def api_requests() -> list[dict]:
    return [samples.public(sample) for sample in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
def api_create(payload: DraftIn) -> dict:
    sample = samples.get(payload.request_id)
    if sample is None:
        raise jobs.DraftNotFound("Звернення з таким ID не знайдено.")
    limits.acquire(payload.client)
    return draft_to_dict(jobs.start(sample, payload.client))


@app.get("/api/drafts")
def api_drafts() -> list[dict]:
    return [draft_to_dict(draft) for draft in jobs.list_drafts()]


@app.get("/api/drafts/{draft_id}")
def api_draft(draft_id: str) -> dict:
    draft = jobs.get(draft_id)
    if draft is None:
        raise jobs.DraftNotFound("Такої чернетки не існує.")
    return draft_to_dict(draft)


@app.get("/api/drafts/{draft_id}/events")
def api_events(draft_id: str, request: Request) -> StreamingResponse:
    if jobs.get(draft_id) is None:
        raise jobs.DraftNotFound("Такої чернетки не існує.")
    try:
        since = max(0, int(request.headers.get("last-event-id") or 0))
    except ValueError:
        since = 0

    def stream() -> Iterator[str]:
        for event in jobs.subscribe(draft_id, since):
            if event is None:
                yield ": ping\n\n"
                continue
            data = json.dumps(event["data"], ensure_ascii=False)
            yield f"id: {event['id']}\nevent: {event['event']}\ndata: {data}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/drafts/{draft_id}/cancel")
def api_cancel(draft_id: str) -> dict:
    return draft_to_dict(jobs.cancel(draft_id))
