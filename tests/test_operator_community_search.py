import unittest
from argparse import Namespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from scripts import search_operator_communities as search


def search_page(page, results, *, total, page_count, page_size=100, has_more=False):
    return {
        "page_num": page,
        "page_size": page_size,
        "page_count": page_count,
        "total": total,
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


if __name__ == "__main__":
    unittest.main()
