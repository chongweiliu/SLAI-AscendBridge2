import base64
import hashlib
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock

from scripts.gitcode_blob_scan import BlobScanner


def blob(raw: bytes, algorithm: str = "sha1") -> tuple[str, dict]:
    sha = hashlib.new(algorithm, f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    return sha, {"sha": sha, "encoding": "base64", "size": len(raw), "content": base64.b64encode(raw).decode("ascii")}


class BlobScannerTests(unittest.TestCase):
    def test_verified_ascii_wide_text_and_sha256(self):
        text = "\nFoo foo\nStraße\n"
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"):
            with self.subTest(encoding=encoding), BlobScanner(None, ["  foo ", "STRASSE", "absent"]) as scanner:
                sha, payload = blob(text.encode(encoding), "sha256")
                api = Mock(return_value=payload)
                result = scanner.scan(api, sha)
                api.assert_called_once_with(f"git/blobs/{sha}")
                self.assertEqual(result["foo"]["count"], 2)
                self.assertEqual(result["foo"]["snippets"][0]["line"], 2)
                self.assertIn("Foo foo", result["foo"]["snippets"][0]["content"])
                self.assertEqual(result["STRASSE"]["count"], 1)
                self.assertEqual(result["STRASSE"]["snippets"][0]["line"], 3)
                self.assertEqual(result["absent"], {"count": 0, "snippets": []})

    def test_binary_scans_wide_literals_without_fabricated_line_numbers(self):
        sha, payload = blob(b"\xff\xff\xfe\n" + "ExampleOp".encode("utf-32-be") + b"\xff")
        with BlobScanner(None, ["exampleop"]) as scanner:
            result = scanner.scan(lambda _: payload, sha)["exampleop"]
        self.assertEqual(result["count"], 1)
        self.assertIsNone(result["snippets"][0]["line"])
        self.assertEqual(result["snippets"][0]["byte_offset"], 4)

    def test_accepts_raw_bytes_only_with_verified_git_hash(self):
        raw = b"immutable source"
        sha, _ = blob(raw, "sha256")
        with BlobScanner(None, ["source"]) as scanner:
            with self.assertRaisesRegex(ValueError, "Git object hash"):
                scanner.scan(lambda _: raw[:-1], sha)
            self.assertEqual(scanner.scan(lambda _: raw, sha)["source"]["count"], 1)

    def test_rejects_incomplete_or_wrong_object_then_allows_retry(self):
        sha, payload = blob(b"real")
        invalid = [
            None,
            {**payload, "truncated": True},
            {**payload, "sha": "0" * 40},
            {**payload, "content": "#invalid!"},
            {**payload, "size": 40},
            {**payload, "size": False},
            {**payload, "encoding": "utf-8"},
            {**payload, "content": base64.b64encode(b"fake").decode("ascii")},
        ]
        with BlobScanner(None, ["real"]) as scanner:
            for invalid_payload in invalid:
                with self.subTest(payload=invalid_payload), self.assertRaises(ValueError):
                    scanner.scan(lambda _: invalid_payload, sha)
            self.assertEqual(scanner.scan(lambda _: payload, sha)["real"]["count"], 1)
            self.assertEqual(scanner.stats()["blob_fetches"], len(invalid) + 1)

    def test_durable_cache_reuses_query_subsets_without_storing_source(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache" / "objects.sqlite3"
            sha, payload = blob(b"source_not_retained\n" + b"X" * 400 + b"\nfoo\n")
            with BlobScanner(path, ["foo", "no_hit", " foo "]) as scanner:
                expected = scanner.scan(lambda _: payload, sha)
                expected["foo"]["snippets"].clear()
                self.assertTrue(scanner.scan(Mock(side_effect=AssertionError), sha)["foo"]["snippets"])

            self.assertNotIn(b"source_not_retained", path.read_bytes())
            with BlobScanner(path, ["no_hit", "foo"]) as scanner:
                never_fetch = Mock(side_effect=AssertionError)
                result = scanner.scan(never_fetch, sha)
                self.assertEqual(result["foo"]["count"], 1)
                self.assertEqual(result["no_hit"]["count"], 0)
                never_fetch.assert_not_called()
                self.assertEqual(scanner.stats(), {"blob_fetches": 0, "blob_cache_hits": 1, "lfs_pointer_scans": 0})

    def test_concurrent_references_share_one_fetch(self):
        sha, payload = blob(b"foo")
        started, finish = Event(), Event()

        def slow_api(_):
            started.set()
            if not finish.wait(timeout=5):
                raise TimeoutError("test did not release the fetch")
            return payload

        api = Mock(side_effect=slow_api)
        with BlobScanner(None, ["foo"]) as scanner, ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(scanner.scan, api, sha)
            try:
                self.assertTrue(started.wait(timeout=5))
                second = executor.submit(scanner.scan, api, sha)
            finally:
                finish.set()
            self.assertEqual(first.result(timeout=5), second.result(timeout=5))
            self.assertEqual(scanner.stats()["blob_cache_hits"], 1)
        api.assert_called_once_with(f"git/blobs/{sha}")

    def test_concurrent_failure_lets_waiter_fetch_from_another_repository(self):
        sha, payload = blob(b"foo")
        started, finish = Event(), Event()

        def unavailable(_):
            started.set()
            if not finish.wait(timeout=5):
                raise TimeoutError("test did not release the fetch")
            raise ValueError("repository is unavailable")

        with BlobScanner(None, ["foo"]) as scanner, ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(scanner.scan, unavailable, sha)
            try:
                self.assertTrue(started.wait(timeout=5))
                alternate = Mock(return_value=payload)
                second = executor.submit(scanner.scan, alternate, sha)
            finally:
                finish.set()
            with self.assertRaisesRegex(ValueError, "repository is unavailable"):
                first.result(timeout=5)
            self.assertEqual(second.result(timeout=5)["foo"]["count"], 1)
        alternate.assert_called_once_with(f"git/blobs/{sha}")

    def test_pointer_and_empty_git_objects_are_scanned_as_tracked(self):
        pointer_sha, pointer = blob(b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64 + b"\nsize 999\n")
        empty_sha, empty = blob(b"")
        with BlobScanner(None, ["git-lfs", "foo"]) as scanner:
            self.assertEqual(scanner.scan(lambda _: pointer, pointer_sha)["git-lfs"]["count"], 1)
            self.assertEqual(scanner.scan(lambda _: empty, empty_sha)["foo"]["count"], 0)
            self.assertEqual(scanner.stats()["lfs_pointer_scans"], 1)


if __name__ == "__main__":
    unittest.main()
