import base64
import unittest
from unittest.mock import patch

from scripts import search_operator_communities as search

REPOSITORY = search.Repository("cann", "repo", "https://gitcode.com/cann/repo", "master")
HEAD = "a" * 40
INDEX = "b" * 40
HEAD_BLOB = "c" * 40
INDEX_BLOB = "d" * 40
PATH = "operator.cpp"
TOKEN = "long_operator_lookup"


def blob(path, raw, sha=HEAD_BLOB):
    return {"type": "file", "path": path, "encoding": "base64", "sha": sha, "size": len(raw), "content": base64.b64encode(raw).decode()}


def compare(*files, truncated=False):
    return {
        "base_commit": {"sha": INDEX},
        "merge_base_commit": {"sha": INDEX},
        "commits": [{"sha": HEAD}],
        "files": list(files),
        "truncated": truncated,
    }


def canary_match(revision=HEAD, branch="master", path=PATH):
    return {
        "query": TOKEN,
        "repository": REPOSITORY.html_url,
        "path": path,
        "branch": branch,
        "revision": revision,
    }


class SearchEvidenceTests(unittest.TestCase):
    def test_truncated_patch_uses_pinned_full_text(self):
        inventory = compare({"filename": PATH, "status": "modified", "truncated": True, "patch": "truncated"})
        full_file = blob(PATH, f"// declaration\nvoid {TOKEN}();\n".encode())

        with patch.object(search, "_repo_api", side_effect=[inventory, full_file]) as request:
            result = search._compare_head(REPOSITORY, INDEX, HEAD, [TOKEN], 5)

        self.assertTrue(result["complete"])
        self.assertEqual(result["evidence_version"], 2)
        self.assertEqual(result["files_examined"], 1)
        self.assertEqual(result["pinned_contents_reads"], 1)
        self.assertEqual(result["matches"][0]["snippets"], [{"line": 2, "content": f"void {TOKEN}();"}])
        self.assertEqual(result["matches"][0]["revision"], HEAD)
        self.assertEqual(request.call_args.args[1], f"contents/{PATH}?ref={HEAD}")

    def test_truncated_inventory_cannot_be_recovered_from_known_blobs(self):
        inventory = compare({"filename": PATH, "status": "modified", "truncated": True}, truncated=True)
        with patch.object(search, "_repo_api", return_value=inventory) as request:
            with self.assertRaisesRegex(RuntimeError, "complete indexed-revision"):
                search._compare_head(REPOSITORY, INDEX, HEAD, [TOKEN], 5)
        self.assertEqual(request.call_count, 1)

    def test_short_hunk_without_file_stats_does_not_qualify(self):
        item = {
            "filename": PATH,
            "status": "added",
            "truncated": False,
            "patch": "@@ -0,0 +1,2 @@\n+ordinary_line",
        }
        with patch.object(search, "_repo_api", return_value=compare(item)):
            with self.assertRaisesRegex(RuntimeError, "patch line counts disagree"):
                search._compare_head(REPOSITORY, INDEX, HEAD, [TOKEN], 5)

    def test_complete_hunks_preserve_new_file_line_numbers(self):
        item = {
            "filename": PATH,
            "status": "modified",
            "truncated": False,
            "patch": f"@@ -1,2 +1,2 @@\n context\n-previous\n+{TOKEN}\n@@ -8 +8 @@\n-previous\n+{TOKEN}\n\\ No newline at end of file",
        }
        with patch.object(search, "_repo_api", return_value=compare(item)):
            result = search._compare_head(REPOSITORY, INDEX, HEAD, [TOKEN], 5)
        self.assertEqual(result["evidence_version"], 2)
        self.assertEqual([snippet["line"] for snippet in result["matches"][0]["snippets"]], [2, 8])

    def test_pinned_file_size_must_match_decoded_contents(self):
        inventory = compare({"filename": PATH, "status": "added", "truncated": False})
        inconsistent_blob = blob(PATH, TOKEN.encode()) | {"size": 99}
        with patch.object(search, "_repo_api", side_effect=[inventory, inconsistent_blob]):
            with self.assertRaisesRegex(RuntimeError, "reported size"):
                search._compare_head(REPOSITORY, INDEX, HEAD, [TOKEN], 5)

    def test_only_recognized_binary_can_be_counted_without_text(self):
        path = "comparison.png"
        inventory = compare({"filename": path, "status": "added", "truncated": False})
        with patch.object(search, "_repo_api", side_effect=[inventory, blob(path, b"\x89PNG\r\n\x1a\n\x00")]):
            result = search._compare_head(REPOSITORY, INDEX, HEAD, [TOKEN], 5)
        self.assertTrue(result["complete"])
        self.assertEqual(result["matches"], [])

        with patch.object(search, "_repo_api", side_effect=[inventory, blob(path, b"\x00unknown\x00")]):
            with self.assertRaisesRegex(RuntimeError, "unclassified binary"):
                search._compare_head(REPOSITORY, INDEX, HEAD, [TOKEN], 5)

    def test_canary_requires_exact_path_and_branch(self):
        tree = {"tree": [{"type": "blob", "path": PATH, "sha": HEAD_BLOB}]}
        head_source = blob(PATH, TOKEN.encode())
        for near_hit in (canary_match(path="other.cpp"), canary_match(branch="feature")):
            with (
                self.subTest(hit=near_hit),
                patch.object(search, "_repo_api", side_effect=[tree, head_source]),
                patch.object(search, "search_namespace", return_value={"matches": [near_hit]}),
            ):
                self.assertIsNone(search._index_canary(REPOSITORY, HEAD, 5))

    def test_filtered_search_cannot_supply_canary_witness(self):
        tree = {"tree": [{"type": "blob", "path": PATH, "sha": HEAD_BLOB}]}
        for issue in ("search_results_filtered", "result_count_mismatch"):
            with (
                self.subTest(issue=issue),
                patch.object(search, "_repo_api", side_effect=[tree, blob(PATH, TOKEN.encode())]),
                patch.object(search, "search_namespace", return_value={"matches": [canary_match()], "issues": [issue]}),
            ):
                evidence = search._index_canary(REPOSITORY, HEAD, 5)
            self.assertEqual(evidence is None, issue == "search_results_filtered")

    def test_stale_canary_rechecks_token_on_the_index_revision(self):
        tree = {"tree": [{"type": "blob", "path": PATH, "sha": HEAD_BLOB}]}
        head_source = blob(PATH, TOKEN.encode())
        with (
            patch.object(search, "_repo_api", side_effect=[tree, head_source, blob(PATH, f"{TOKEN}_prefix".encode(), INDEX_BLOB)]) as request,
            patch.object(search, "search_namespace", return_value={"matches": [canary_match(INDEX)]}),
        ):
            self.assertIsNone(search._index_canary(REPOSITORY, HEAD, 5))
        self.assertEqual(request.call_args.args[1], f"contents/{PATH}?ref={INDEX}")

        with (
            patch.object(search, "_repo_api", side_effect=[tree, head_source, blob(PATH, TOKEN.encode(), INDEX_BLOB)]),
            patch.object(search, "search_namespace", return_value={"matches": [canary_match(INDEX)]}),
        ):
            evidence = search._index_canary(REPOSITORY, HEAD, 5)
        self.assertEqual(evidence["revision"], INDEX)
        self.assertEqual(evidence["index_blob_sha"], INDEX_BLOB)
        self.assertEqual(evidence["head_blob_sha"], HEAD_BLOB)

    def test_canary_page_zero_cannot_be_accepted(self):
        tree = {"tree": [{"type": "blob", "path": PATH, "sha": HEAD_BLOB}]}
        with (
            patch.object(search, "_repo_api", side_effect=[tree, blob(PATH, TOKEN.encode())]),
            patch.object(search, "_request_json", return_value=({"page_num": 0, "content": []}, {})),
        ):
            with self.assertRaisesRegex(RuntimeError, "returned page 0"):
                search._index_canary(REPOSITORY, HEAD, 5)


if __name__ == "__main__":
    unittest.main()
