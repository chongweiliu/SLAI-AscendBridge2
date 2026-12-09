import io
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from email.utils import formatdate
from threading import Event
from unittest.mock import call, patch
from urllib.error import HTTPError
from urllib.request import Request

from scripts import gitcode_http


class GitCodeRateLimiterTests(unittest.TestCase):
    def setUp(self):
        self.elapsed = 0.0
        self.wall_time = 1_700_000_000
        self.api_request = Request("https://api.gitcode.com/api/v5/repos")
        self.search_request = Request("https://web-api.gitcode.com/api/v1/search/nauth/query")
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        mocks.enter_context(patch.object(gitcode_http, "monotonic", side_effect=lambda: self.elapsed))
        mocks.enter_context(patch.object(gitcode_http, "time", side_effect=lambda: self.wall_time + self.elapsed))
        self.sleep = mocks.enter_context(patch.object(gitcode_http, "sleep", side_effect=self.advance))
        self.urlopen = mocks.enter_context(patch.object(gitcode_http.urllib.request, "urlopen"))

    def advance(self, seconds):
        self.elapsed += seconds

    def error(self, code, retry_after=None):
        headers = {} if retry_after is None else {"Retry-After": retry_after}
        error = HTTPError(self.api_request.full_url, code, "test status", headers, io.BytesIO(b"error body"))
        self.addCleanup(error.close)
        return error

    def test_request_interval_is_independent_per_hostname(self):
        limiter = gitcode_http.GitCodeRateLimiter(0.5)
        limiter.open(self.api_request)
        limiter.open(self.search_request)
        self.sleep.assert_not_called()
        limiter.open(Request("https://API.GITCODE.COM:443/another/path"))
        self.sleep.assert_called_once_with(0.5)
        limiter.open(self.search_request)
        self.sleep.assert_called_once_with(0.5)

    def test_honors_retry_after_seconds_and_http_date(self):
        for value, delay in (("60", 60.0), (formatdate(self.wall_time + 17, usegmt=True), 17.0)):
            with self.subTest(retry_after=value):
                self.elapsed = 0.0
                self.sleep.reset_mock()
                first = self.error(429, value)
                response = object()
                self.urlopen.side_effect = [first, response]
                limiter = gitcode_http.GitCodeRateLimiter(0)
                self.assertIs(limiter.open(self.api_request, timeout=7), response)
                self.sleep.assert_called_once_with(delay)
                self.assertTrue(first.fp.closed)

    def test_long_cooldown_defers_host_until_remaining_wait_is_bounded(self):
        far_date = formatdate(self.wall_time + 120, usegmt=True)
        original = self.error(429, far_date)
        self.urlopen.side_effect = [original, "search", "api"]
        limiter = gitcode_http.GitCodeRateLimiter(0)
        with self.assertRaises(HTTPError) as raised:
            limiter.open(self.api_request)
        self.assertIs(raised.exception, original)

        queued = Request(self.api_request.full_url + "?access_token=test-placeholder")
        queued.add_unredirected_header("Authorization", "Bearer test-placeholder")
        with ThreadPoolExecutor(max_workers=1) as executor, self.assertRaises(HTTPError) as raised:
            executor.submit(limiter.open, queued).result(timeout=5)
        deferred = raised.exception
        self.assertEqual(deferred.code, 429)
        self.assertIn("deferred", str(deferred))
        self.assertEqual(deferred.url, "https://api.gitcode.com")
        self.assertEqual(deferred.headers["Retry-After"], "120")
        self.assertTrue(deferred.fp.closed)
        self.urlopen.assert_called_once()
        self.sleep.assert_not_called()

        self.assertEqual(limiter.open(self.search_request), "search")
        self.advance(59)
        with self.assertRaises(HTTPError):
            limiter.open(self.api_request)
        self.sleep.assert_not_called()
        self.advance(1)
        self.assertEqual(limiter.open(self.api_request), "api")
        self.sleep.assert_called_once_with(60.0)
        self.assertEqual(self.elapsed, 120)

    def test_unrepresentable_retry_after_also_defers_without_retrying(self):
        original = self.error(429, "9" * 400)
        self.urlopen.side_effect = original
        limiter = gitcode_http.GitCodeRateLimiter(0)
        with self.assertRaises(HTTPError) as raised:
            limiter.open(self.api_request)
        self.assertIs(raised.exception, original)
        with self.assertRaisesRegex(HTTPError, "deferred"):
            limiter.open(self.api_request)
        self.urlopen.assert_called_once()
        self.sleep.assert_not_called()

    def test_invalid_retry_after_uses_bounded_exponential_backoff(self):
        errors = [self.error(429, "invalid") for _ in range(8)]
        self.urlopen.side_effect = errors
        limiter = gitcode_http.GitCodeRateLimiter(0, max_attempts=8)
        with self.assertRaises(HTTPError) as raised:
            limiter.open(self.api_request)
        self.assertIs(raised.exception, errors[-1])
        self.assertEqual(self.sleep.call_args_list, [call(delay) for delay in (1, 2, 4, 8, 16, 30, 30)])
        self.assertTrue(all(error.fp.closed for error in errors[:-1]))
        self.assertFalse(errors[-1].fp.closed)

    def test_cooldown_is_shared_by_threads_without_blocking_other_hosts(self):
        self.urlopen.side_effect = [self.error(429, "12"), "search", "api"]
        limiter = gitcode_http.GitCodeRateLimiter(0, max_attempts=1)
        with self.assertRaises(HTTPError):
            limiter.open(self.api_request)

        sleeping = Event()
        resume = Event()

        def wait_for_test(seconds):
            sleeping.set()
            if not resume.wait(timeout=5):
                raise TimeoutError("test did not release the sleeping worker")
            self.advance(seconds)

        self.sleep.side_effect = wait_for_test
        with ThreadPoolExecutor(max_workers=2) as executor:
            waiting = executor.submit(limiter.open, self.api_request)
            try:
                self.assertTrue(sleeping.wait(timeout=5))
                search = executor.submit(limiter.open, self.search_request)
                self.assertEqual(search.result(timeout=5), "search")
                self.assertEqual(self.elapsed, 0.0)
            finally:
                resume.set()
            self.assertEqual(waiting.result(timeout=5), "api")
        self.sleep.assert_called_once_with(12.0)

    def test_preserves_headers_and_never_retries_non_get_or_non_429(self):
        self.api_request.add_unredirected_header("Authorization", "Bearer test-placeholder")
        self.urlopen.side_effect = [self.error(429, "0"), self.error(404)]
        limiter = gitcode_http.GitCodeRateLimiter(0)
        with self.assertRaises(HTTPError) as raised:
            limiter.open(self.api_request, timeout=7)
        self.assertEqual(raised.exception.code, 404)
        self.assertEqual(
            self.urlopen.call_args_list,
            [call(self.api_request, timeout=7), call(self.api_request, timeout=7)],
        )
        self.assertEqual(self.api_request.unredirected_hdrs["Authorization"], "Bearer test-placeholder")

        self.urlopen.reset_mock()
        error = self.error(429, "12")
        self.urlopen.side_effect = error
        post = Request(self.api_request.full_url, method="POST")
        with self.assertRaises(HTTPError) as raised:
            limiter.open(post, timeout=7)
        self.assertIs(raised.exception, error)
        self.urlopen.assert_called_once_with(post, timeout=7)
        self.sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
