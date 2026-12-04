import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from scripts import search_operator_communities as search


def search_page(page, results, *, total, page_count, page_size=100, has_more=False, displayable_total=None):
    return {
        "page_num": page,
        "page_size": page_size,
        "page_count": page_count,
        "total": total,
        "displayable_total": total if displayable_total is None else displayable_total,
        "has_more": has_more,
        "is_truncated": False,
        "content": results,
    }, {}


def hit(repo, name):
    return {
        "path_with_namespace": repo,
        "file_name": name,
        "branch": "master",
        "commit_id": "test-commit",
        "match_count": 1,
    }


class OperatorCommunitySearchTests(unittest.TestCase):
    def test_authenticated_inventory_uses_official_endpoint_and_filters_private_repos(self):
        public = {"path": "public", "html_url": "https://gitcode.com/cann/public", "default_branch": "main"}
        with (
            patch.dict(search.os.environ, {"GITCODE_TOKEN": "unit-test-placeholder"}),
            patch.object(search, "_request_json", return_value=([public, {"private": True}], {"total_count": "2"})) as request,
        ):
            repositories = search.enumerate_repositories("cann")
        self.assertTrue(request.call_args.args[0].startswith(f"{search.DETAIL_API_ROOT}/orgs/cann/repos?"))
        self.assertEqual(repositories, [search.Repository("cann", "public", public["html_url"], "main")])

    def test_early_has_more_keeps_candidates_from_advertised_page(self):
        responses = [
            search_page(1, [hit("cann/a", "a.cpp")], total=2, page_count=2),
            search_page(2, [hit("cann/b", "b.cpp")], total=2, page_count=2),
        ]
        with patch.object(search, "_request_json", side_effect=responses) as request:
            result = search.search_namespace("cann", "selective_scan")

        self.assertEqual(result["pages_fetched"], 2)
        self.assertEqual(result["results_fetched"], 2)
        self.assertFalse(result["complete"])
        self.assertIn("inconsistent_pagination", result["issues"])
        url = urlsplit(request.call_args.args[0])
        self.assertEqual(url.netloc, "web-api.gitcode.com")
        self.assertEqual(parse_qs(url.query)["namespace"], ["cann"])

    def test_page_cap_without_server_truncation_flag(self):
        page = search_page(1, [hit("cann/a", "a.cpp")], total=2, page_count=1, page_size=1)
        with patch.object(search, "_request_json", return_value=page):
            result = search.search_namespace("cann", "selective_scan")

        self.assertTrue(result["is_truncated"])
        self.assertFalse(result["complete"])

    def test_duplicate_and_outside_namespace_are_not_counted(self):
        repeated_hit = hit("Ascend/a", "a.py")
        responses = [
            search_page(1, [repeated_hit], total=3, page_count=2, has_more=True),
            search_page(2, [repeated_hit, hit("other/b", "b.py")], total=3, page_count=2),
        ]
        with patch.object(search, "_request_json", side_effect=responses):
            result = search.search_namespace("Ascend", "op")

        self.assertEqual(result["results_fetched"], 1)
        self.assertFalse(result["complete"])
        self.assertIn("duplicate_match", result["issues"])
        self.assertIn("match_outside_namespace", result["issues"])

    def test_retains_candidates_when_inventory_endpoint_is_unavailable(self):
        args = Namespace(operator="op", query=["op"], timeout=5, workers=1)
        results = (
            search_page(1, [hit("Ascend/a", "impl.cpp")], total=1, page_count=1),
            search_page(1, [], total=0, page_count=0),
        )
        with patch.object(search, "enumerate_repositories", side_effect=RuntimeError("HTTP 429")), patch.object(search, "_request_json", side_effect=results):
            report = search.build_report(args)
        self.assertFalse(report["complete"])
        self.assertEqual(report["repositories_expected"], 0)
        self.assertEqual(report["matches"][0]["path"], "impl.cpp")
        self.assertIn("inventory_unavailable", report["query_audits"][0]["issues"])

    def test_clean_namespace_pagination_does_not_claim_inventory_coverage(self):
        args = Namespace(operator="op", query=["op"], timeout=5, workers=1)
        no_results = search_page(1, [], total=0, page_count=0)

        def inventory(organization, timeout):
            return [search.Repository(organization, "a", f"https://gitcode.com/{organization}/a", "master")]

        with patch.object(search, "enumerate_repositories", side_effect=inventory), patch.object(search, "_request_json", return_value=no_results):
            report = search.build_report(args)

        self.assertTrue(report["queries_complete"])
        self.assertEqual(report["repositories_expected"], 2)
        self.assertEqual(report["repositories_scanned"], 0)
        self.assertFalse(report["repository_index_coverage_verified"])
        self.assertFalse(report["complete"])
        self.assertEqual(report["decision"], "search_incomplete")

    def test_scoped_query_accepts_only_proven_full_early_pagination(self):
        repository = search.Repository("cann", "a", "https://gitcode.com/cann/a", "master")
        for displayable_total, good in ((2, True), (1, False)):
            with self.subTest(displayable_total=displayable_total):
                responses = [
                    search_page(1, [hit("cann/a", "a.cpp")], total=2, page_count=2, displayable_total=displayable_total),
                    search_page(2, [hit("cann/a", "b.cpp")], total=2, page_count=2, displayable_total=displayable_total),
                ]
                with patch.object(search, "_request_json", side_effect=responses) as request:
                    audit = search.search_namespace("cann", "selective_scan", repository=repository)
                self.assertEqual(audit["complete"], good)
                self.assertEqual(bool(audit["warnings"]), good)
                self.assertEqual(parse_qs(urlsplit(request.call_args.args[0]).query)["repo"], ["cann/a"])

    def test_scoped_query_rejects_match_from_same_org_but_other_repository(self):
        repository = search.Repository("cann", "a", "https://gitcode.com/cann/a", "master")
        response = search_page(1, [hit("cann/b", "b.cpp")], total=1, page_count=1)
        with patch.object(search, "_request_json", return_value=response):
            audit = search.search_namespace("cann", "selective_scan", repository=repository)
        self.assertFalse(audit["complete"])
        self.assertEqual(audit["matches"], [])
        self.assertIn("match_outside_repository", audit["issues"])

    def test_scoped_zero_hits_require_positive_head_canary(self):
        repository = search.Repository("cann", "a", "https://gitcode.com/cann/a", "master")
        head = "a" * 40
        branch = {"name": "master", "default": True, "commit": {"id": head}}
        no_results = search_page(1, [], total=0, page_count=0)
        for canary in (None, {"revision": head, "query": "readme_content", "path": "README.md", "branch": "master"}):
            with self.subTest(canary=canary):
                with (
                    patch.object(search, "_request_json", return_value=no_results),
                    patch.object(search, "_repo_api", return_value=branch),
                    patch.object(search, "_index_canary", return_value=canary),
                ):
                    row, audits, errors = search._audit_repository(repository, ["op"], 5)
                self.assertEqual(row["status"] == "covered_by_repository_search", canary is not None)
                self.assertEqual(bool(errors), canary is None)
                self.assertEqual(audits[0]["head_delta"]["complete"], canary is not None)

    def test_repository_report_separates_head_delta_from_index_totals(self):
        repository = search.Repository("cann", "a", "https://gitcode.com/cann/a", "master")
        head = "a" * 40
        indexed = "b" * 40
        positive = hit("cann/a", "original.cpp") | {"commit_id": indexed}
        page = search_page(1, [positive], total=1, page_count=1)
        branch = {"name": "master", "default": True, "commit": {"id": head}}
        diff = {
            "base_commit": {"sha": indexed},
            "merge_base_commit": {"sha": indexed},
            "commits": [{"sha": head}],
            "files": [{"filename": "new.cpp", "status": "added", "truncated": False, "patch": "@@ -0,0 +1 @@\n+void op() {}"}],
            "truncated": False,
        }
        args = Namespace(operator="op", query=["op"], timeout=5, workers=1, verify_repositories=True)

        with (
            patch.object(search, "_request_json", return_value=page),
            patch.object(search, "_repo_api", side_effect=[branch, diff]) as api,
        ):
            report = search._build_repository_report(args, ["op"], [repository], [], [])

        self.assertTrue(report["complete"])
        self.assertTrue(report["repository_query_coverage_verified"])
        self.assertFalse(report["repository_index_coverage_verified"])
        self.assertEqual(report["query_audits"][0]["results_fetched"], 1)
        self.assertEqual(report["query_audits"][0]["head_delta"]["files_examined"], 1)
        self.assertEqual([match["path"] for match in report["matches"]], ["original.cpp", "new.cpp"])
        self.assertIn(f"{indexed}...{head}?straight=true", api.call_args.args[1])

    def test_repository_audit_rejects_truncated_head_delta(self):
        repository = search.Repository("cann", "a", "https://gitcode.com/cann/a", "master")
        head = "a" * 40
        indexed = "b" * 40
        positive = hit("cann/a", "original.cpp") | {"commit_id": indexed}
        page = search_page(1, [positive], total=1, page_count=1)
        branch = {"name": "master", "default": True, "commit": {"id": head}}
        with patch.object(search, "_request_json", return_value=page), patch.object(search, "_repo_api", side_effect=[branch, {"truncated": True}]):
            row, audits, errors = search._audit_repository(repository, ["op"], 5)
        self.assertEqual(row["status"], "search_incomplete")
        self.assertTrue(errors)
        self.assertFalse(audits[0]["head_delta"]["complete"])
        self.assertEqual(audits[0]["matches"][0]["path"], "original.cpp")

    def test_resume_rechecks_head_and_refreshes_changed_or_unproven_repositories(self):
        head, changed_head = "a" * 40, "b" * 40
        repositories = [search.Repository("cann", name, f"https://gitcode.com/cann/{name}", "master") for name in ("same", "changed", "pending", "malformed")]
        args = Namespace(operator="op", query=["op"], timeout=5, workers=1, verify_repositories=True)
        revisions = {repo.path: head for repo in repositories}

        def query(organization, term, timeout, *, repository):
            match = search._normalize_match(hit(f"{organization}/{repository.path}", "op.cpp") | {"commit_id": revisions[repository.path]}, term)
            return {
                "organization": organization,
                "query": term,
                "pages_expected": 1,
                "pages_fetched": 1,
                "results_expected": 1,
                "results_fetched": 1,
                "is_truncated": False,
                "evidence_truncated": False,
                "issues": [],
                "complete": True,
                "matches": [match],
            }

        with (
            patch.object(search, "_default_branch_head", return_value=head),
            patch.object(search, "search_namespace", side_effect=query),
        ):
            prior = search._build_repository_report(args, ["op"], repositories, [], [])
        prior["repositories"][2]["status"] = "search_incomplete"
        prior["query_audits"][3]["head_delta"]["complete"] = False
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.json"
            path.write_text(json.dumps(prior), encoding="utf-8")
            cached = search._load_resume_report(path, "op", ["op"])
            with self.assertRaisesRegex(ValueError, "same operator, queries"):
                search._load_resume_report(path, "op", ["other"])

        self.assertEqual(set(cached), {repository.html_url for repository in repositories[:2]})
        revisions["changed"] = changed_head
        with (
            patch.object(search, "_default_branch_head", side_effect=lambda repo, timeout: revisions[repo.path]) as recheck,
            patch.object(search, "search_namespace", side_effect=query) as fresh,
        ):
            report = search._build_repository_report(args, ["op"], repositories, [], [], cached)

        self.assertTrue(report["complete"])
        self.assertEqual(recheck.call_count, 4)
        self.assertEqual([call.kwargs["repository"].path for call in fresh.call_args_list], ["changed", "pending", "malformed"])
        self.assertEqual(report["repositories_reused"], 1)
        self.assertEqual(report["repositories"][1]["head_revision"], changed_head)
        self.assertEqual(len(report["matches"]), 4)

    def test_resume_ignores_canary_without_pinned_file_evidence(self):
        repo = search.Repository("cann", "a", "https://gitcode.com/cann/a", "master")
        head = "a" * 40
        args = Namespace(operator="op", query=["op"], timeout=5, workers=1, verify_repositories=True)
        canary = {"branch": "master", "revision": head}
        with (
            patch.object(search, "_default_branch_head", return_value=head),
            patch.object(search, "_request_json", return_value=search_page(1, [], total=0, page_count=0)),
            patch.object(search, "_index_canary", return_value=canary),
        ):
            prior = search._build_repository_report(args, ["op"], [repo], [], [])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.json"
            path.write_text(json.dumps(prior), encoding="utf-8")
            self.assertEqual(search._load_resume_report(path, "op", ["op"]), {})
            canary.update(query="searchable_name", path="op.cpp", head_blob_sha="c" * 40)
            path.write_text(json.dumps(prior), encoding="utf-8")
            self.assertIn(repo.html_url, search._load_resume_report(path, "op", ["op"]))

    def test_empty_changed_file_requires_head_blob_proof(self):
        repository = search.Repository("cann", "a", "https://gitcode.com/cann/a", "master")
        head = "a" * 40
        indexed = "b" * 40
        diff = {
            "base_commit": {"sha": indexed},
            "merge_base_commit": {"sha": indexed},
            "commits": [{"sha": head}],
            "files": [{"filename": ".gitkeep", "status": "added", "truncated": False, "patch": "", "additions": 0, "deletions": 0}],
            "truncated": False,
        }
        for size in (0, 15):
            with self.subTest(size=size), patch.object(search, "_repo_api", side_effect=[diff, {"type": "file", "size": size}]):
                if size == 0:
                    delta = search._compare_head(repository, indexed, head, ["op"], 5)
                    self.assertTrue(delta["complete"])
                    self.assertEqual(delta["files_examined"], 1)
                else:
                    with self.assertRaisesRegex(RuntimeError, "nonempty file"):
                        search._compare_head(repository, indexed, head, ["op"], 5)

    def test_compare_rejects_unflagged_patch_line_count_mismatch(self):
        repository = search.Repository("cann", "a", "https://gitcode.com/cann/a", "master")
        head = "a" * 40
        indexed = "b" * 40
        diff = {
            "base_commit": {"sha": indexed},
            "merge_base_commit": {"sha": indexed},
            "commits": [{"sha": head}],
            "files": [{"filename": "op.cpp", "status": "added", "truncated": False, "patch": "@@ -0,0 +1,2 @@\n+void op() {}", "additions": 2, "deletions": 0}],
            "truncated": False,
        }
        with patch.object(search, "_repo_api", return_value=diff), self.assertRaisesRegex(RuntimeError, "patch line counts"):
            search._compare_head(repository, indexed, head, ["op"], 5)


if __name__ == "__main__":
    unittest.main()
