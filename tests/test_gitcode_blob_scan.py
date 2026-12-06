import base64
import hashlib
import random
import sqlite3
import unicodedata
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch
from zlib import crc32

from scripts import gitcode_blob_scan
from scripts.gitcode_blob_scan import MAX_PUBLISHED_FILTER_BYTES, PUBLISHED_SHORT_ALIASES, BlobScanner, build_published_filter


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
                self.assertEqual(scanner.stats(), {"blob_fetches": 0, "blob_cache_hits": 1, "blob_filter_negatives": 0, "lfs_pointer_scans": 0})

    def test_new_alias_can_skip_an_old_blob_but_still_fetch_a_new_sha(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.sqlite3"
            original_sha, original = blob(b"existing text before daily changes")
            updated_sha, updated = blob(b"existing text adds new_kernel")
            with BlobScanner(path, ["existing"]) as scanner:
                scanner.scan(lambda _: original, original_sha)

            with BlobScanner(path, [" new_kernel ", "some_other_operator"]) as scanner:
                api = Mock(return_value=updated)
                self.assertEqual(scanner.scan(api, original_sha)["new_kernel"], {"count": 0, "snippets": []})
                api.assert_not_called()
                self.assertEqual(scanner.stats()["blob_filter_negatives"], 2)
                self.assertEqual(scanner.scan(api, updated_sha)["new_kernel"]["count"], 1)
                api.assert_called_once_with(f"git/blobs/{updated_sha}")

    def test_filter_candidates_fall_back_to_exact_unicode_and_binary_search(self):
        cases = (
            ("Straße".encode("utf-8"), "STRASSE"),
            ("Straße".encode("utf-16"), "STRASSE"),
            ("Straße".encode("utf-32"), "STRASSE"),
            *((b"\xff\xff\xfe\n" + "ExampleOp".encode(encoding) + b"\xf8", "exampleop") for encoding in ("utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be")),
        )
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.sqlite3"
            for raw, query in cases:
                with self.subTest(raw=raw, query=query):
                    sha, payload = blob(raw)
                    with BlobScanner(path, ["bootstrap"]) as scanner:
                        scanner.scan(lambda _: payload, sha)
                    with BlobScanner(path, [query, "unrelated_artifact"]) as scanner:
                        api = Mock(return_value=payload)
                        result = scanner.scan(api, sha)
                        self.assertEqual(result[query]["count"], 1)
                        self.assertEqual(result["unrelated_artifact"]["count"], 0)
                        self.assertEqual(scanner.stats()["blob_filter_negatives"], 1)
                        api.assert_called_once_with(f"git/blobs/{sha}")

    def test_broken_unknown_and_legacy_filters_trigger_verified_fetches(self):
        mutations = (
            "UPDATE blob_scan_published_filters SET bitmap=zeroblob(length(bitmap))",
            "UPDATE blob_scan_published_filters SET version='unknown-filter-version'",
            "DROP TABLE blob_scan_published_filters",
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation), TemporaryDirectory() as temporary:
                path = Path(temporary) / "cache.sqlite3"
                sha, payload = blob(b"original bootstrap proof and target_kernel")
                with BlobScanner(path, ["bootstrap"]) as scanner:
                    scanner.scan(lambda _: payload, sha)
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute(mutation)
                with BlobScanner(path, ["bootstrap"]) as scanner:
                    self.assertEqual(scanner.scan(Mock(side_effect=AssertionError), sha)["bootstrap"]["count"], 1)
                with BlobScanner(path, ["target_kernel"]) as scanner:
                    api = Mock(return_value=payload)
                    self.assertEqual(scanner.scan(api, sha)["target_kernel"]["count"], 1)
                    api.assert_called_once_with(f"git/blobs/{sha}")
                    self.assertEqual(scanner.stats()["blob_filter_negatives"], 0)

    def test_casefold_cache_and_filters_do_not_cross_unicode_versions(self):
        class LegacyUnicode(str):
            def casefold(self):
                return str(self)

        class UpdatedUnicode(str):
            def casefold(self):
                return self.replace("\ua7cb", "\u0264")

        self.assertTrue(gitcode_blob_scan.SOURCE_MATCHER_VERSION.endswith(f"-unicode-{unicodedata.unidata_version}"))
        source = "kernel_\ua7cb_generation"
        query = "kernel_\u0264_generation"
        alias = "KERNEL_\u0264_GENERATION"
        sha, payload = blob(source.encode("utf-8"))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.sqlite3"
            with (
                patch.object(gitcode_blob_scan, "SOURCE_MATCHER_VERSION", "v1-unicode-15.0.0"),
                patch.object(gitcode_blob_scan, "_text", return_value=LegacyUnicode(source)),
            ):
                with BlobScanner(path, [query]) as scanner:
                    self.assertEqual(scanner.scan(lambda _: payload, sha)[query]["count"], 0)
                with BlobScanner(path, [alias]) as scanner:
                    never_fetch = Mock(side_effect=AssertionError)
                    self.assertEqual(scanner.scan(never_fetch, sha)[alias]["count"], 0)
                    self.assertEqual(scanner.stats()["blob_filter_negatives"], 1)
                    never_fetch.assert_not_called()

            with (
                patch.object(gitcode_blob_scan, "SOURCE_MATCHER_VERSION", "v1-unicode-16.0.0"),
                patch.object(gitcode_blob_scan, "_text", return_value=UpdatedUnicode(source)),
                BlobScanner(path, [query, alias]) as scanner,
            ):
                api = Mock(return_value=payload)
                result = scanner.scan(api, sha)
                api.assert_called_once_with(f"git/blobs/{sha}")
                self.assertEqual(result[query]["count"], 1)
                self.assertEqual(result[alias]["count"], 1)
                self.assertEqual(scanner.stats()["blob_filter_negatives"], 0)

    def test_old_integer_schema_preserves_but_does_not_trust_unversioned_evidence(self):
        sha, payload = blob(b"target_kernel")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.sqlite3"
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute(
                    """CREATE TABLE blob_scan_evidence (
                        sha TEXT NOT NULL, version INTEGER NOT NULL, query TEXT NOT NULL,
                        match_count INTEGER NOT NULL, snippets TEXT NOT NULL, lfs_pointer INTEGER NOT NULL,
                        PRIMARY KEY (sha, version, query)
                    ) WITHOUT ROWID"""
                )
                connection.execute("INSERT INTO blob_scan_evidence VALUES (?, 1, 'target_kernel', 0, '[]', 0)", (sha,))
            with BlobScanner(path, ["target_kernel"]) as scanner:
                api = Mock(return_value=payload)
                self.assertEqual(scanner.scan(api, sha)["target_kernel"]["count"], 1)
                api.assert_called_once_with(f"git/blobs/{sha}")
            with closing(sqlite3.connect(path)) as connection:
                self.assertCountEqual(
                    connection.execute("SELECT version, match_count FROM blob_scan_evidence WHERE sha=?", (sha,)).fetchall(),
                    [(1, 0), (gitcode_blob_scan.SOURCE_MATCHER_VERSION, 1)],
                )

    def test_short_queries_and_unusable_filters_use_exact_search(self):
        for raw, query in ((b"known declarations", "zz"), (random.Random(1).randbytes(65000), "unseen_kernel"), (b"X" * (MAX_PUBLISHED_FILTER_BYTES + 1), "unseen_kernel")):
            with self.subTest(size=len(raw), query=query), TemporaryDirectory() as temporary:
                path = Path(temporary) / "cache.sqlite3"
                sha, payload = blob(raw)
                with BlobScanner(path, ["bootstrap"]) as scanner:
                    scanner.scan(lambda _: payload, sha)
                with BlobScanner(path, [query]) as scanner:
                    api = Mock(return_value=payload)
                    self.assertEqual(scanner.scan(api, sha)[query], {"count": 0, "snippets": []})
                    api.assert_called_once_with(f"git/blobs/{sha}")
                    self.assertEqual(scanner.stats()["blob_filter_negatives"], 0)

    def test_published_mask_matches_short_aliases_in_text_and_binary_domains(self):
        cases = (
            ("perform BMM with coſ".encode("utf-16"), ["bmm", "cos"], 1),
            (b"\xff\xff\xfe\n" + "BMM then NMS".encode("utf-32-be") + b"\xff", ["bmm", "nms"], 2),
        )
        for raw, positives, flags in cases:
            with self.subTest(domain=flags), BlobScanner(None, [*positives, "abs", "topk"]) as scanner:
                sha, payload = blob(raw)
                built_flags, bitmap, mask = build_published_filter(raw)
                self.assertEqual(built_flags, flags)
                self.assertEqual(len(bitmap), 128)
                for alias in (*positives, "abs", "topk"):
                    self.assertEqual(bool(mask & (1 << PUBLISHED_SHORT_ALIASES.index(alias))), alias in positives)
                self.assertEqual(scanner.install_published_filters([(sha, built_flags, b"", mask)]), 1)
                api = Mock(return_value=payload)
                result = scanner.scan(api, sha)
                self.assertEqual({query for query, evidence in result.items() if evidence["count"] > 0}, set(positives))
                self.assertEqual(scanner.stats()["blob_filter_negatives"], 2)
                api.assert_called_once_with(f"git/blobs/{sha}")

    def test_corrupted_short_mask_cannot_suppress_an_exact_match(self):
        sha, payload = blob(b"relu input")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.sqlite3"
            with BlobScanner(path, ["relu"]) as scanner, closing(sqlite3.connect(path)) as connection:
                scanner.install_published_filters([(sha, *build_published_filter(b"relu input"))])
                with connection:
                    connection.execute("UPDATE blob_scan_published_filters SET short_mask = 0")
                api = Mock(return_value=payload)
                self.assertEqual(scanner.scan(api, sha)["relu"]["count"], 1)
                self.assertEqual(scanner.stats()["blob_filter_negatives"], 0)
                api.assert_called_once_with(f"git/blobs/{sha}")

    def test_binary_unicode_query_does_not_use_the_ascii_short_alias_mask(self):
        query = "topK"
        raw = b"\xff\xff\xfe\n" + query.encode("utf-16-le") + b"\xff"
        sha, payload = blob(raw)
        flags, _, mask = build_published_filter(raw)
        self.assertEqual(flags, 2)
        self.assertFalse(mask & (1 << PUBLISHED_SHORT_ALIASES.index("topk")))
        with BlobScanner(None, [query]) as scanner:
            scanner.install_published_filters([(sha, flags, b"", mask)])
            api = Mock(return_value=payload)
            self.assertEqual(scanner.scan(api, sha)[query]["count"], 1)
            api.assert_called_once_with(f"git/blobs/{sha}")

    def test_dense_complete_bitmap_still_filters_without_losing_matches(self):
        query = "rare_vision_alias"
        raw = random.Random(42).randbytes(4096 - len(query)) + query.encode("ascii")
        flags, bitmap, short_mask = build_published_filter(raw)
        self.assertEqual(len(bitmap), 256)
        self.assertGreater(sum(byte.bit_count() for byte in bitmap), len(bitmap) * 6)
        with BlobScanner(None, [query]) as scanner:
            sha, _ = blob(raw)
            scanner.install_published_filters([(sha, flags, bitmap, short_mask)])
            self.assertGreater(scanner.scan(lambda _: raw, sha)[query]["count"], 0)

    def test_large_published_bitmap_preserves_a_match_at_the_end_of_the_blob(self):
        raw = b"X" * (2 * 1024 * 1024 + 1) + b"target_kernel_near_end"
        sha, payload = blob(raw)
        flags, bitmap, mask = build_published_filter(raw)
        self.assertEqual(len(bitmap), 4096)
        with BlobScanner(None, ["target_kernel_near_end", "another_unrelated_operator"]) as scanner:
            self.assertEqual(scanner.install_published_filters([(sha, flags, bitmap, mask)]), 1)
            api = Mock(return_value=payload)
            results = scanner.scan(api, sha)
            self.assertEqual(results["target_kernel_near_end"]["count"], 1)
            self.assertEqual(results["another_unrelated_operator"]["count"], 0)
            self.assertEqual(scanner.stats()["blob_filter_negatives"], 1)
            api.assert_called_once_with(f"git/blobs/{sha}")

    def test_published_filter_installation_validates_rows_and_supports_caller_rollback(self):
        first_sha, _ = blob(b"baseline")
        second_sha, _ = blob(b"second object")
        first = (first_sha, *build_published_filter(b"baseline"))
        second = (second_sha, *build_published_filter(b"second object"))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.sqlite3"
            with BlobScanner(path, ["relu"]) as scanner, closing(sqlite3.connect(path)) as connection:
                base = "SELECT count(*) FROM blob_scan_published_filters"
                invalid = (
                    ("sha", *second[1:]),
                    (second_sha, True, second[2], second[3]),
                    (second_sha, 0, second[2], second[3]),
                    (second_sha, second[1], b"incomplete", second[3]),
                    (second_sha, second[1], second[2], True),
                    (second_sha, second[1], second[2], 1 << len(PUBLISHED_SHORT_ALIASES)),
                )
                for row in invalid:
                    with self.subTest(row=row), self.assertRaises(ValueError):
                        scanner.install_published_filters([first, row])
                    self.assertEqual(connection.execute(base).fetchone()[0], 0)

                connection.execute("BEGIN")
                self.assertEqual(scanner.install_published_filters([first, second], connection=connection), 2)
                self.assertEqual(connection.execute(base).fetchone()[0], 2)
                connection.rollback()
                self.assertEqual(connection.execute(base).fetchone()[0], 0)

                with connection:
                    scanner.install_published_filters([first, second], connection=connection)
                never_fetch = Mock(side_effect=AssertionError)
                self.assertEqual(scanner.scan(never_fetch, first_sha)["relu"]["count"], 0)
                self.assertEqual(scanner.scan(never_fetch, second_sha)["relu"]["count"], 0)
                never_fetch.assert_not_called()

    def test_version_one_filter_is_safe_fallback_when_version_two_is_absent_or_empty(self):
        raw = b"contains an immutable baseline"
        sha, _ = blob(raw)
        version = f"v1:{gitcode_blob_scan.SOURCE_MATCHER_VERSION}"
        bitmap = bytearray(256)
        for offset in range(len(raw) - 3):
            value = crc32(raw[offset : offset + 4])
            for index in (value & 2047, (value >> 16) & 2047):
                bitmap[index // 8] |= 1 << (index % 8)
        digest = hashlib.sha256(f"{version}:{sha}:text:0".encode("ascii") + b"\0" + bitmap).digest()
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.sqlite3"
            with BlobScanner(path, ["unknown_kernel_name"]) as scanner, closing(sqlite3.connect(path)) as connection:
                with connection:
                    connection.execute("INSERT INTO blob_scan_filters VALUES (?, ?, ?, ?, ?, ?)", (sha, version, "text", bitmap, 0, digest))
                api = Mock(side_effect=AssertionError)
                self.assertEqual(scanner.scan(api, sha)["unknown_kernel_name"]["count"], 0)
                flags, _, mask = build_published_filter(raw)
                scanner.install_published_filters([(sha, flags, b"", mask)])
                self.assertEqual(scanner.scan(api, sha)["unknown_kernel_name"]["count"], 0)
                self.assertEqual(scanner.stats()["blob_filter_negatives"], 2)
                api.assert_not_called()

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
