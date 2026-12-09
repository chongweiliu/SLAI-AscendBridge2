import hashlib
import json
import sqlite3
import unittest
from argparse import Namespace
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import search_operator_communities as search
from scripts.gitcode_blob_scan import SOURCE_MATCHER_VERSION, BlobScanner, build_published_filter
from scripts.gitcode_index_pack import BlobRecord, TreeRecord, write_index_package
from scripts.gitcode_source_tree import SourceTreeCache
from scripts.import_gitcode_source_index import install_index


def git_id(kind, body):
    return hashlib.sha1(f"{kind} {len(body)}\0".encode("ascii") + body, usedforsecurity=False).hexdigest()


REPO = search.Repository("cann", "ops", "https://gitcode.com/cann/ops", "master")
HEAD = "1" * 40
BODY = b"void existing_operator() {}\n"
BLOB = git_id("blob", BODY)
TREE_BODY = b"100644 implementation.cpp\0" + bytes.fromhex(BLOB)
TREE = git_id("tree", TREE_BODY)


def write_package(directory, extra_blobs=()):
    records = [BlobRecord(BLOB, *build_published_filter(BODY)), *extra_blobs]
    return write_index_package(
        directory,
        matcher_version=SOURCE_MATCHER_VERSION,
        repositories={REPO.html_url: (HEAD, TREE)},
        blobs=sorted(records, key=lambda record: record.sha),
        trees=[TreeRecord(TREE, TREE_BODY)],
    )


class PublishedIndexImportTests(unittest.TestCase):
    def test_source_scan_uses_package_after_fresh_head_check(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "package"
            digest = write_package(directory)
            args = Namespace(operator="nms", timeout=5, workers=1, source_checkpoint=Path(temporary) / "checkpoint.sqlite3", source_index=directory, source_index_sha256=digest)
            with (
                patch.object(search, "_default_branch_head", return_value=HEAD) as head,
                patch.object(search, "_repo_response", side_effect=AssertionError("package must provide the pinned tree")),
                patch.object(search, "_repo_api", side_effect=AssertionError("exact short alias evidence must rule out this blob")),
            ):
                first = search._build_pinned_source_report(args, ["nms"], [REPO], [], [], {})
                next_report = search._build_pinned_source_report(args, ["nms"], [REPO], [], [], {})
            self.assertEqual(head.call_count, 2)
            self.assertEqual(first["repositories_scanned"], 1)
            self.assertEqual(first["source_index"]["blobs"], 1)
            self.assertEqual(first["source_scan_stats"]["blob_fetches"], 0)
            self.assertEqual(first["source_tree_stats"]["tree_fetches"], 0)
            self.assertTrue(next_report["source_index"]["already_installed"])

    def test_corrupt_package_does_not_leave_a_cache_receipt_or_evidence(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "package"
            bodies = [f"void example_operator_{index}() {{}}\n".encode("ascii") for index in range(300)]
            digest = write_package(directory, [BlobRecord(git_id("blob", body), *build_published_filter(body)) for body in bodies])
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            tree_shard = directory / next(item["name"] for item in manifest["shards"] if item["kind"] == "T")
            tree_shard.write_bytes(tree_shard.read_bytes()[:-1])
            checkpoint = Path(temporary) / "checkpoint.sqlite3"
            with SourceTreeCache(checkpoint) as tree_cache, BlobScanner(checkpoint, ["nms"]) as scanner:
                with self.assertRaises((ValueError, OSError)):
                    install_index(directory, digest, tree_cache, scanner)
                with closing(sqlite3.connect(checkpoint)) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM blob_scan_published_filters").fetchone(), (0,))
                scanner.scan(lambda _: BODY, BLOB)
                self.assertEqual(scanner.stats()["blob_fetches"], 1)
            with closing(sqlite3.connect(checkpoint)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM source_index_receipts").fetchone(), (0,))
                self.assertEqual(db.execute("SELECT count(*) FROM source_tree_roots").fetchone(), (0,))

    def test_offline_index_scans_without_gitcode_api_calls(self):
        from scripts.check_operator_acceptance import validate_community_report

        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "package"
            digest = write_index_package(
                directory,
                matcher_version=SOURCE_MATCHER_VERSION,
                repositories={
                    "https://gitcode.com/Ascend/sample": (HEAD, TREE),
                    "https://gitcode.com/cann/ops": (HEAD, TREE),
                },
                blobs=[BlobRecord(BLOB, *build_published_filter(BODY))],
                trees=[TreeRecord(TREE, TREE_BODY)],
            )
            args = Namespace(
                operator="custom_offline_op",
                query=["custom_offline_op"],
                timeout=5,
                workers=1,
                verify_repositories=False,
                verify_sources=True,
                resume_report=None,
                source_checkpoint=Path(temporary) / "checkpoint.sqlite3",
                source_index=directory,
                source_index_sha256=digest,
                offline_index=True,
                source_progress=False,
            )
            with (
                patch.object(search, "enumerate_repositories", side_effect=AssertionError("offline index must not enumerate via network")),
                patch.object(search, "_default_branch_head", side_effect=AssertionError("offline index must not query remote HEAD")),
                patch.object(search, "_repo_response", side_effect=AssertionError("offline index must use packaged trees")),
                patch.object(search, "_repo_api", side_effect=AssertionError("offline index must use packaged blob filters")),
            ):
                report = search.build_report(args)
            self.assertTrue(report["complete"])
            self.assertTrue(report["offline_index"])
            self.assertEqual(report["repositories_scanned"], 2)
            self.assertEqual(validate_community_report(report, require_scoped=True), [])


if __name__ == "__main__":
    unittest.main()
