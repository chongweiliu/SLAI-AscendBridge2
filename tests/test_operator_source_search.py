import base64
import hashlib
import json
import unittest
import urllib.error
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import search_operator_communities as search
from scripts.check_operator_acceptance import validate_community_report

REPOSITORIES = [search.Repository(org, "ops", f"https://gitcode.com/{org}/ops", "master") for org in ("Ascend", "cann")]
SOURCES = [{**source, "repositories_enumerated": 1} for source in search.SOURCES.values()]
HEAD = "a" * 40
QUERY = "example_op"
BODY = b"// a shared implementation\nvoid example_op() {}\n"
SHA = hashlib.sha1(f"blob {len(BODY)}\0".encode() + BODY).hexdigest()
BLOB = {"encoding": "base64", "content": base64.b64encode(BODY).decode(), "size": len(BODY), "sha": SHA}


class PinnedOperatorSourceTests(unittest.TestCase):
    def test_new_inventory_and_head_changes_only_read_new_blobs(self):
        updated = "b" * 40
        added_head = "c" * 40
        added_repo = search.Repository("cann", "new-ops", "https://gitcode.com/cann/new-ops", "master")
        added_body = b"void example_op(int extra) {}\n"
        added_sha = hashlib.sha1(f"blob {len(added_body)}\0".encode() + added_body, usedforsecurity=False).hexdigest()
        current_heads = {repo.html_url: HEAD for repo in REPOSITORIES}
        inventories = {repo.organization: [repo] for repo in REPOSITORIES}
        trees = {
            HEAD: [("original.cpp", SHA)],
            updated: [("renamed.cpp", SHA)],
            added_head: [("new.cpp", added_sha)],
        }

        def inventory(organization, timeout):
            return inventories[organization]

        def fetch(_repo, resource, _timeout):
            return {SHA: BODY, added_sha: added_body}[resource.rsplit("/", 1)[1]]

        with TemporaryDirectory() as directory:
            path = Path(directory)
            args = Namespace(operator=QUERY, query=[QUERY], verify_sources=True, workers=2, timeout=5, source_checkpoint=path / "checkpoint.sqlite3")
            with (
                patch.object(search, "enumerate_repositories", side_effect=inventory) as enumerate_repos,
                patch.object(search, "_default_branch_head", side_effect=lambda repo, timeout: current_heads[repo.html_url]) as head,
                patch.object(search, "list_source_blobs", side_effect=lambda api, revision, **kwargs: trees[revision]) as list_tree,
                patch.object(search, "_repo_api", side_effect=fetch) as fetch_blob,
            ):
                first = search.build_report(args)
                args.resume_report = path / "prior.json"
                args.resume_report.write_text(json.dumps(first), encoding="utf-8")
                current_heads[REPOSITORIES[0].html_url] = updated
                current_heads[added_repo.html_url] = added_head
                inventories[added_repo.organization].append(added_repo)
                second = search.build_report(args)

        self.assertEqual(first["repositories_scanned"], 2)
        self.assertEqual(second["repositories_scanned"], 3)
        self.assertEqual(second["repositories_reused"], 1)
        self.assertEqual(enumerate_repos.call_count, 4)
        self.assertEqual(head.call_count, 5)
        self.assertEqual(list_tree.call_count, 4)
        self.assertEqual(fetch_blob.call_count, 2)
        self.assertEqual(second["source_scan_stats"]["blob_fetches"], 1)
        self.assertEqual({(hit["path"], hit["revision"]) for hit in second["matches"]}, {("renamed.cpp", updated), ("original.cpp", HEAD), ("new.cpp", added_head)})
        self.assertEqual(validate_community_report(second, require_scoped=True), [])

    def test_pinned_scan_deduplicates_shared_blobs_and_resumes_at_the_same_head(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = Namespace(operator=QUERY, query=[QUERY], verify_sources=True, workers=2, timeout=5, source_checkpoint=root / "checkpoint.sqlite3")
            with (
                patch.object(search, "enumerate_repositories", side_effect=[[REPOSITORIES[0]], [REPOSITORIES[1]]]),
                patch.object(search, "_default_branch_head", return_value=HEAD),
                patch.object(search, "list_source_blobs", return_value=[("implementation.cpp", SHA)]),
                patch.object(search, "_repo_api", return_value=BLOB) as fetch,
                patch.object(search, "search_namespace", side_effect=AssertionError("index is not source proof")),
            ):
                report = search.build_report(args)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(report["source_scan_stats"]["blob_fetches"], 1)
            self.assertEqual(report["total_matches"], 2)
            self.assertEqual(validate_community_report(report, require_scoped=True), [])

            path = root / "prior.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            args.resume_report = path
            with (
                patch.object(search, "enumerate_repositories", side_effect=[[REPOSITORIES[0]], [REPOSITORIES[1]]]),
                patch.object(search, "_default_branch_head", return_value=HEAD) as head,
                patch.object(search, "list_source_blobs", side_effect=AssertionError("verified tree should be reused")),
                patch.object(search, "_repo_api", side_effect=AssertionError("verified blob should be reused")),
            ):
                resumed = search.build_report(args)
            self.assertEqual(head.call_count, 2)
            self.assertEqual(resumed["repositories_reused"], 2)
            self.assertEqual(resumed["matches"], report["matches"])
            self.assertEqual(validate_community_report(resumed, require_scoped=True), [])
            path.write_text(json.dumps(report | {"source_matcher_version": "v1-unicode-0.0.0"}), encoding="utf-8")
            self.assertEqual(search._load_source_resume(path, QUERY, [QUERY]), {})

    def test_unreadable_blob_keeps_tree_audited_and_blocks_completion(self):
        missing = "b" * 40
        with TemporaryDirectory() as directory:
            args = Namespace(operator=QUERY, workers=1, timeout=5, source_checkpoint=Path(directory) / "checkpoint.sqlite3")
            with (
                patch.object(search, "_default_branch_head", return_value=HEAD),
                patch.object(search, "list_source_blobs", side_effect=[[("implementation.cpp", SHA), ("unreadable.py", missing)], []]),
                patch.object(search, "_repo_api", side_effect=[BLOB, OSError("blob unavailable")]),
            ):
                report = search._build_pinned_source_report(args, [QUERY], REPOSITORIES, SOURCES, [], {})
        self.assertFalse(report["complete"])
        self.assertEqual(report["repositories_scanned"], 1)
        self.assertEqual(report["total_matches"], 1)
        self.assertTrue(report["repositories"][0]["source_tree_complete"])
        self.assertEqual(report["repositories"][0]["source_blobs_scanned"], 1)
        self.assertEqual(report["search_errors"][0]["blob_sha"], missing)
        self.assertTrue(validate_community_report(report, require_scoped=True))

    def test_pinned_raw_fallback_uses_the_same_tree_blob_hash(self):
        with TemporaryDirectory() as directory:
            missing = urllib.error.HTTPError("https://api.gitcode.com/", 404, "blob unavailable", {}, None)
            with (
                search.BlobScanner(Path(directory) / "checkpoint.sqlite3", [QUERY]) as scanner,
                patch.object(search, "_default_branch_head", return_value=HEAD),
                patch.object(search, "list_source_blobs", return_value=[("implementation.cpp", SHA)]),
                patch.object(search, "_repo_api", side_effect=missing),
                patch.object(search, "_repo_raw", return_value=BODY) as raw,
            ):
                row, matches, errors = search._scan_pinned_repository(REPOSITORIES[0], [QUERY], 5, scanner, None)
            raw.assert_called_once_with(REPOSITORIES[0], "implementation.cpp", HEAD, 5)
            self.assertEqual(row["status"], "covered_by_pinned_source")
            self.assertEqual(matches[0]["blob_sha"], SHA)
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
