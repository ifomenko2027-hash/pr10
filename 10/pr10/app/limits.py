"""Обмеження частоти на клієнта за алгоритмом ковзного вікна."""

import os
import threading
import time
from collections import defaultdict, deque

from dotenv import load_dotenv

load_dotenv()
PER_MINUTE = max(1, int(os.getenv("RATE_LIMIT_PER_MINUTE", "10")))
WINDOW_SECONDS = 60.0


class RateLimited(Exception):
    def __init__(self, retry_after: float) -> None:
        self.retry_after = max(1.0, retry_after)
        super().__init__(f"ліміт вичерпано, повторіть через {self.retry_after:.0f} с")


_lock = threading.Lock()
_requests: dict[str, deque[float]] = defaultdict(deque)


def settings() -> dict:
    return {"per_minute": PER_MINUTE, "algorithm": "sliding_window", "window_seconds": WINDOW_SECONDS}


def acquire(client: str) -> None:
    key = (client or "anonymous").strip()[:128] or "anonymous"
    now = time.monotonic()
    with _lock:
        bucket = _requests[key]
        while bucket and now - bucket[0] >= WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= PER_MINUTE:
            retry_after = WINDOW_SECONDS - (now - bucket[0])
            raise RateLimited(retry_after)
        bucket.append(now)
        # Прибираємо порожні клієнтські кошики, щоб реєстр не зростав без меж.
        if len(_requests) > 1000:
            stale = [name for name, q in _requests.items() if not q or now - q[-1] >= WINDOW_SECONDS]
            for name in stale:
                _requests.pop(name, None)
