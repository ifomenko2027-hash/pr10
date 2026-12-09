import time
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import gateway, jobs, limits, samples
from app.main import app
from app.providers.base import ProviderError, Request
from app.providers.mock import MockProvider


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.request = Request(
            messages=[{"role": "system", "content": "Відповідай українською."},
                      {"role": "user", "content": "Підготуй відповідь за фактами."}],
            model="mock-1", max_tokens=300, temperature=0,
            metadata={"request_id": "d01"},
        )
        self.deltas = []
        self.statuses = []

    def run_gateway(self, request=None):
        return gateway.generate(request or self.request, self.deltas.append,
                                self.statuses.append, lambda: False)

    def test_normal_mock_stream(self):
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 3), \
             patch("app.providers.mock.FIRST_DELAY_MS", 2), \
             patch("app.providers.mock.DELAY_MS", 1):
            result = self.run_gateway()
        self.assertGreater(len(result.text), 100)
        self.assertEqual(result.provider, "mock")
        self.assertFalse(result.fallback)
        self.assertTrue(self.deltas)
        self.assertIsNotNone(result.first_token)

    def test_temporary_failure_retried_then_success(self):
        self.request.metadata["mock_failure_sequence"] = ["unavailable"]
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "MAX_ATTEMPTS", 3), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 3), \
             patch.object(gateway, "BACKOFF_BASE", 0), \
             patch("app.providers.mock.FIRST_DELAY_MS", 1), \
             patch("app.providers.mock.DELAY_MS", 0):
            result = self.run_gateway()
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.provider, "mock")
        attempt_values = [s.get("attempt") for s in self.statuses if s.get("detail") == "генерація"]
        self.assertIn(1, attempt_values)
        self.assertIn(2, attempt_values)

    def test_auth_failure_not_retried(self):
        self.request.metadata["mock_failure_kind"] = "auth"
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "MAX_ATTEMPTS", 4), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 2):
            with self.assertRaises(ProviderError) as ctx:
                self.run_gateway()
        self.assertEqual(ctx.exception.kind, "auth")
        starts = [s for s in self.statuses if s.get("detail") == "генерація"]
        self.assertEqual(len(starts), 1)

    def test_midstream_failure_does_not_duplicate_or_retry(self):
        self.request.metadata["mock_failure_kind"] = "mid_stream"
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "MAX_ATTEMPTS", 3), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 3), \
             patch("app.providers.mock.FIRST_DELAY_MS", 1), \
             patch("app.providers.mock.DELAY_MS", 0):
            with self.assertRaises(ProviderError) as ctx:
                self.run_gateway()
        self.assertIn("Частина чернетки", ctx.exception.message)
        self.assertGreater(len("".join(self.deltas)), 0)
        starts = [s for s in self.statuses if s.get("detail") == "генерація"]
        self.assertEqual(len(starts), 1)

    def test_attempt_timeout_is_bounded(self):
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "MAX_ATTEMPTS", 2), \
             patch.object(gateway, "TIMEOUT", 0.04), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 0.5), \
             patch.object(gateway, "BACKOFF_BASE", 0), \
             patch("app.providers.mock.FIRST_DELAY_MS", 500):
            started = time.monotonic()
            with self.assertRaises(ProviderError) as ctx:
                self.run_gateway()
            elapsed = time.monotonic() - started
        self.assertEqual(ctx.exception.kind, "timeout")
        self.assertLess(elapsed, 0.3)

    def test_idle_timeout_keeps_partial_text_and_stops(self):
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "MAX_ATTEMPTS", 3), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 0.025), \
             patch.object(gateway, "TOTAL_TIMEOUT", 1), \
             patch("app.providers.mock.FIRST_DELAY_MS", 1), \
             patch("app.providers.mock.DELAY_MS", 100):
            with self.assertRaises(ProviderError) as ctx:
                self.run_gateway()
        self.assertEqual(ctx.exception.kind, "timeout")
        self.assertIn("Частина чернетки", ctx.exception.message)
        self.assertTrue(self.deltas)


    def test_retry_after_beyond_budget_is_not_waited(self):
        self.request.metadata["mock_failure_kind"] = "rate_limit"
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "MAX_ATTEMPTS", 4), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 0.05), \
             patch("app.providers.mock.RETRY_AFTER", 2):
            started = time.monotonic()
            with self.assertRaises(ProviderError) as ctx:
                self.run_gateway()
            elapsed = time.monotonic() - started
        self.assertEqual(ctx.exception.kind, "rate_limit")
        self.assertLess(elapsed, 0.2)

    def test_total_timeout_bounds_all_attempts(self):
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "MAX_ATTEMPTS", 4), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 0.04), \
             patch("app.providers.mock.FIRST_DELAY_MS", 500):
            started = time.monotonic()
            with self.assertRaises(ProviderError) as ctx:
                self.run_gateway()
            elapsed = time.monotonic() - started
        self.assertEqual(ctx.exception.kind, "timeout")
        self.assertLess(elapsed, 0.2)


    def test_rate_limit_retry_after_inside_budget_allows_retry(self):
        self.request.metadata["mock_failure_sequence"] = ["rate_limit"]
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "MAX_ATTEMPTS", 2), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 2), \
             patch("app.providers.mock.RETRY_AFTER", 0.01), \
             patch("app.providers.mock.FIRST_DELAY_MS", 1), \
             patch("app.providers.mock.DELAY_MS", 0):
            result = self.run_gateway()
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.provider, "mock")

    def test_permanent_transient_failure_stops_at_max_attempts(self):
        self.request.metadata["mock_failure_kind"] = "unavailable"
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "MAX_ATTEMPTS", 3), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 2), \
             patch.object(gateway, "BACKOFF_BASE", 0):
            with self.assertRaises(ProviderError) as ctx:
                self.run_gateway()
        self.assertEqual(ctx.exception.kind, "unavailable")
        starts = [s for s in self.statuses if s.get("detail") == "генерація"]
        self.assertEqual(len(starts), 3)

    def test_global_concurrency_semaphore_caps_provider_calls(self):
        active = 0
        peak = 0
        guard = threading.Lock()

        class TrackingProvider:
            name = "tracking"
            model = "tracking-1"
            def stream(self, request):
                nonlocal active, peak
                with guard:
                    active += 1
                    peak = max(peak, active)
                try:
                    time.sleep(0.035)
                    from app.providers.base import Chunk
                    yield Chunk("тест")
                    yield Chunk("", usage={"total_tokens": 1}, finish_reason="stop")
                finally:
                    with guard:
                        active -= 1

        original_semaphore = gateway._semaphore
        gateway._semaphore = threading.BoundedSemaphore(2)
        outcomes = []
        def task():
            try:
                result = gateway.generate(self.request, lambda _: None, lambda _: None, lambda: False)
                outcomes.append(result.text)
            except Exception as exc:  # test reports any task failure
                outcomes.append(repr(exc))
        try:
            with patch.object(gateway, "PROVIDER", "tracking"), \
                 patch.object(gateway, "FALLBACK", "none"), \
                 patch.object(gateway, "TIMEOUT", 1), \
                 patch.object(gateway, "IDLE_TIMEOUT", 1), \
                 patch.object(gateway, "TOTAL_TIMEOUT", 3), \
                 patch.object(gateway, "make_provider", return_value=TrackingProvider()):
                threads = [threading.Thread(target=task) for _ in range(5)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=4)
        finally:
            gateway._semaphore = original_semaphore
        self.assertEqual(len(outcomes), 5)
        self.assertTrue(all(value == "тест" for value in outcomes), outcomes)
        self.assertLessEqual(peak, 2)
        self.assertGreaterEqual(peak, 2)

    def test_fallback_is_marked(self):
        class BrokenProvider:
            name = "primary"
            model = "primary-model"
            def stream(self, request):
                raise ProviderError("unavailable", "Основний недоступний", retryable=True)
                yield  # pragma: no cover
        with patch.object(gateway, "PROVIDER", "openai"), \
             patch.object(gateway, "FALLBACK", "mock"), \
             patch.object(gateway, "MAX_ATTEMPTS", 1), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 3), \
             patch("app.providers.mock.FIRST_DELAY_MS", 1), \
             patch("app.providers.mock.DELAY_MS", 0), \
             patch.object(gateway, "make_provider", side_effect=[BrokenProvider(), MockProvider()]):
            result = self.run_gateway()
        self.assertTrue(result.fallback)
        self.assertEqual(result.provider, "mock")
        self.assertEqual(result.attempts, 2)


class BackgroundJobTests(unittest.TestCase):
    def test_cancel_during_generation(self):
        sample = samples.get("d01")
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 3), \
             patch("app.providers.mock.FIRST_DELAY_MS", 300):
            draft = jobs.start(sample, "cancel-test")
            jobs.cancel(draft.draft_id)
            deadline = time.monotonic() + 2
            while draft.status not in jobs.TERMINAL and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(draft.status, "cancelled")
        self.assertEqual(draft.text, "")
        with self.assertRaises(jobs.DraftConflict):
            jobs.cancel(draft.draft_id)


    def test_unexpected_worker_exception_becomes_failed(self):
        sample = samples.get("d02")
        with patch("app.drafting.build_request", side_effect=RuntimeError("test-only secret")):
            draft = jobs.start(sample, "unexpected-test")
            deadline = time.monotonic() + 2
            while draft.status not in jobs.TERMINAL and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(draft.status, "failed")
        self.assertEqual(draft.error["kind"], "unknown")
        self.assertNotIn("test-only secret", draft.error["message"])

    def test_completed_draft_cannot_be_cancelled(self):
        sample = samples.get("d01")
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 3), \
             patch("app.providers.mock.FIRST_DELAY_MS", 1), \
             patch("app.providers.mock.DELAY_MS", 0):
            draft = jobs.start(sample, "completed-test")
            deadline = time.monotonic() + 3
            while draft.status not in jobs.TERMINAL and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(draft.status, "done")
        with self.assertRaises(jobs.DraftConflict):
            jobs.cancel(draft.draft_id)



class LimitsTests(unittest.TestCase):
    def test_sliding_window_returns_retry_after(self):
        old_limit = limits.PER_MINUTE
        try:
            limits.PER_MINUTE = 2
            limits._requests.clear()
            limits.acquire("sliding-test")
            limits.acquire("sliding-test")
            with self.assertRaises(limits.RateLimited) as ctx:
                limits.acquire("sliding-test")
            self.assertGreater(ctx.exception.retry_after, 0)
        finally:
            limits.PER_MINUTE = old_limit
            limits._requests.clear()


class ApiTests(unittest.TestCase):
    def test_health_and_samples(self):
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/api/health").status_code, 200)
        response = client.get("/api/requests")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()), 8)
        self.assertNotIn("reply_example", response.text)

    def test_unknown_request_has_controlled_error(self):
        client = TestClient(app)
        response = client.post("/api/drafts", json={"request_id": "does-not-exist", "client": "api-test"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["kind"], "not_found")


    def test_rate_limit_is_http_429_with_retry_after(self):
        client = TestClient(app)
        old_limit = limits.PER_MINUTE
        try:
            limits.PER_MINUTE = 1
            limits._requests.clear()
            first = client.post("/api/drafts", json={"request_id": "d01", "client": "http-rate-test"})
            second = client.post("/api/drafts", json={"request_id": "d01", "client": "http-rate-test"})
            self.assertEqual(first.status_code, 202)
            self.assertEqual(second.status_code, 429)
            self.assertIn("Retry-After", second.headers)
            self.assertEqual(second.json()["error"]["kind"], "rate_limit")
        finally:
            limits.PER_MINUTE = old_limit
            limits._requests.clear()


    def test_five_draft_burst_is_accepted_under_default_client_limit(self):
        client = TestClient(app)
        old_limit = limits.PER_MINUTE
        try:
            limits.PER_MINUTE = 10
            limits._requests.clear()
            with patch.object(gateway, "PROVIDER", "mock"), \
                 patch.object(gateway, "FALLBACK", "none"), \
                 patch.object(gateway, "TIMEOUT", 1), \
                 patch.object(gateway, "IDLE_TIMEOUT", 1), \
                 patch.object(gateway, "TOTAL_TIMEOUT", 3), \
                 patch("app.providers.mock.FIRST_DELAY_MS", 1), \
                 patch("app.providers.mock.DELAY_MS", 0):
                responses = [client.post("/api/drafts", json={"request_id": "d01", "client": "burst-test"})
                             for _ in range(5)]
                self.assertTrue(all(response.status_code == 202 for response in responses))
                ids = [response.json()["draft_id"] for response in responses]
                deadline = time.monotonic() + 4
                while any(jobs.get(draft_id).status not in jobs.TERMINAL for draft_id in ids) and time.monotonic() < deadline:
                    time.sleep(0.01)
            self.assertTrue(all(jobs.get(draft_id).status == "done" for draft_id in ids))
        finally:
            limits.PER_MINUTE = old_limit
            limits._requests.clear()

    def test_event_stream_replays_a_finished_draft(self):
        client = TestClient(app)
        with patch.object(gateway, "PROVIDER", "mock"), \
             patch.object(gateway, "FALLBACK", "none"), \
             patch.object(gateway, "TIMEOUT", 1), \
             patch.object(gateway, "IDLE_TIMEOUT", 1), \
             patch.object(gateway, "TOTAL_TIMEOUT", 3), \
             patch("app.providers.mock.FIRST_DELAY_MS", 1), \
             patch("app.providers.mock.DELAY_MS", 0):
            created = client.post("/api/drafts", json={"request_id": "d01", "client": "sse-test"})
            self.assertEqual(created.status_code, 202)
            draft_id = created.json()["draft_id"]
            deadline = time.monotonic() + 3
            while jobs.get(draft_id).status not in jobs.TERMINAL and time.monotonic() < deadline:
                time.sleep(0.01)
            replay = client.get(f"/api/drafts/{draft_id}/events")
        self.assertEqual(replay.status_code, 200)
        self.assertIn("event: delta", replay.text)
        self.assertIn("event: done", replay.text)



if __name__ == "__main__":
    unittest.main(verbosity=2)
