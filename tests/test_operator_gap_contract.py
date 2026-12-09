import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.check_operator_acceptance import PINNED_SOURCE_SEARCH_MODE, SOURCE_SCAN_POLICY, check_operators, validate_community_report
from scripts.check_operator_gap import load_gap
from scripts.gitcode_blob_scan import SOURCE_MATCHER_VERSION


class OperatorGapContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.operator = "sparse_conv"
        self.folder = self.base / "operators" / self.operator
        self.folder.mkdir(parents=True)
        self.folder.joinpath("run.log").write_text("npu result\n", encoding="utf-8")
        self.log = "operators/sparse_conv/run.log"
        self.gap = {
            "contract_version": 1,
            "model_id": "org/model",
            "operator": self.operator,
            "stage": "adaptation",
            "kind": "unsupported",
            "callsite": "module.py:10",
            "command": "uv run --no-sync --extra ascend python repro.py",
            "device": "npu:0",
            "inputs": [{"dtype": "float32", "shape": [1, 2]}],
            "environment": {"profile": "test", "python": "3.11", "torch": "2.9", "torch_npu": "2.9", "cann": "8.5"},
            "evidence": [self.log],
        }
        self.identity = {"model_id": "org/model", "operator": self.operator}
        self.artifact = {**self.identity, "command": self.gap["command"], "log": self.log}
        self.manifest = {
            "contract_version": 1,
            **self.identity,
            "method": "torch_native",
            "stage": "adaptation",
            "resolution": {"implementation": "torch.index_add"},
            "validation": {
                "artifact": "operators/sparse_conv/accuracy.json",
                "thresholds": {"max_abs_error": {"max": 0.01}},
            },
            "integration": {"artifact": "operators/sparse_conv/integration.json"},
        }
        self.runtime = {
            **self.artifact,
            "backend": "npu",
            "implementation": "torch.index_add",
            "invocation_count": 1,
            "fallback_count": 0,
        }

    def write(self, filename, data):
        self.folder.joinpath(filename).write_text(json.dumps(data), encoding="utf-8")

    def complete(self, *, error=0.0):
        self.write("operator_gap.json", self.gap)
        self.write("acceptance.json", self.manifest)
        self.write("accuracy.json", {**self.artifact, "metrics": {"max_abs_error": error}})
        self.write("integration.json", self.runtime)

    def test_operator_gap_rejects_paths_outside_adaptation(self):
        self.gap["evidence"] = ["../unrelated.log"]
        self.write("operator_gap.json", self.gap)
        self.assertTrue(load_gap(self.base, self.operator)[1])

    def test_native_solution_and_community_triage_only_are_accepted(self):
        self.complete()
        self.assertEqual(check_operators(self.base, stage="adaptation", model_id="org/model")[0][1], [])
        # A previously investigated operator with a search report alone need not have a custom library.
        community = self.base / "operators" / "another_operator"
        community.mkdir()
        community.joinpath("community_search.json").write_text("{}", encoding="utf-8")
        self.assertEqual(len(check_operators(self.base, stage="benchmark")), 1)

    def test_reused_community_solution_does_not_require_pinned_source_search(self):
        for method in ("gitcode_community", "ascend_community"):
            with self.subTest(method=method):
                self.manifest["method"] = method
                self.manifest["resolution"]["revision"] = "a" * 40
                self.complete()
                self.assertEqual(check_operators(self.base, stage="adaptation", model_id="org/model")[0][1], [])

    def test_accuracy_failure_or_fallback_blocks_completion(self):
        self.runtime["fallback_count"] = 1
        self.complete(error=5000)
        errors = check_operators(self.base, stage="adaptation")[0][1]
        self.assertTrue(any("maximum" in error for error in errors))
        self.assertTrue(any("zero fallback" in error for error in errors))

    def test_missing_acceptance_for_second_gap_is_detected(self):
        self.complete()
        second = self.base / "operators" / "second_op"
        second.mkdir()
        second.joinpath("operator_gap.json").write_text(json.dumps({**self.gap, "operator": "second_op"}), encoding="utf-8")
        outcomes = check_operators(self.base, stage="adaptation")
        self.assertEqual(len(outcomes), 2)
        self.assertEqual(sum(bool(errors) for _, errors in outcomes), 1)

    def test_adaptation_rejects_an_unverified_custom_kernel_directory(self):
        (self.folder / "op_kernel").mkdir()
        self.assertTrue(check_operators(self.base, stage="adaptation")[0][1])

    def test_optimization_dispatch_rejects_non_json_baseline(self):
        self.gap.update(stage="optimization", kind="performance", baseline={"artifact": self.log, "wall_clock_s": 2.0})
        self.write("operator_gap.json", self.gap)
        self.assertTrue(any("baseline.artifact is not valid JSON" in error for error in load_gap(self.base, self.operator)[1]))

    def test_optimization_requires_independent_matching_runs(self):
        workload = {**self.artifact, "comparison_id": "real-model-test", "sample_count": 50, "pretrained_weights": True}
        self.gap.update(
            stage="optimization",
            kind="cpu_fallback",
            baseline={"artifact": "operators/sparse_conv/baseline.json", "wall_clock_s": 2.0},
        )
        self.manifest["stage"] = "optimization"
        self.manifest["integration"]["baseline_artifact"] = self.gap["baseline"]["artifact"]
        self.runtime.update(workload, replacement_enabled=True, wall_clock_s=1.5, invocation_count=50)
        self.write("baseline.json", {**workload, "replacement_enabled": False, "wall_clock_s": 2.0, "backend": "npu"})
        self.complete()
        self.assertFalse(check_operators(self.base, stage="benchmark"))
        self.assertEqual(check_operators(self.base, stage="optimization")[0][1], [])
        self.runtime["invocation_count"] = 1
        self.write("integration.json", self.runtime)
        self.assertTrue(any("at least 50 actual invocations" in error for error in check_operators(self.base, stage="optimization")[0][1]))
        self.runtime["invocation_count"] = 50
        self.runtime["wall_clock_s"] = 2.5
        self.write("integration.json", self.runtime)
        self.assertTrue(any("improvement" in error for error in check_operators(self.base, stage="optimization")[0][1]))


class CommunityScopeAcceptanceTests(unittest.TestCase):
    def test_indexed_evidence_requires_each_repository_query_and_head_comparison(self):
        indexed = "a" * 40
        head = "b" * 40
        sources = [{"organization": org, "organization_url": f"https://gitcode.com/{org}", "repositories_enumerated": 1} for org in ("Ascend", "cann")]
        repositories = [
            {
                "repository": source["organization_url"] + "/operators",
                "default_branch": "master",
                "head_revision": head,
                "index_revision": indexed,
                "status": "covered_by_repository_search",
            }
            for source in sources
        ]
        queries = [
            {
                "repository": repo["repository"],
                "query": "selected_op",
                "head_revision": head,
                "index_revision": indexed,
                "head_delta": {"complete": True},
                "complete": True,
                "is_truncated": False,
                "evidence_truncated": False,
                "pages_expected": 0,
                "pages_fetched": 1,
                "results_expected": 0,
                "results_fetched": 0,
            }
            for repo in repositories
        ]
        report = {
            "contract_version": 1,
            "search_mode": "gitcode_repository_code_search",
            "complete": True,
            "downloaded_repositories": False,
            "repository_query_coverage_verified": True,
            "repositories_expected": 2,
            "repositories_scanned": 2,
            "repositories_failed": 0,
            "sources": sources,
            "repositories": repositories,
            "queries": ["selected_op"],
            "query_audits": queries,
            "matches": [],
        }
        self.assertEqual(validate_community_report(report), [])
        self.assertIn("custom generation requires a verified pinned source search", validate_community_report(report, require_scoped=True))
        wrong_revision = queries[0] | {"index_revision": "wrong"}
        wrong_scope = report | {"query_audits": [wrong_revision, queries[1]]}
        self.assertTrue(any("revisions must match" in error for error in validate_community_report(wrong_scope)))
        queries[0]["head_delta"] = {"complete": False}
        self.assertTrue(any("complete comparison" in error for error in validate_community_report(report)))

    def setUp(self):
        sources = [{"organization": org, "organization_url": f"https://gitcode.com/{org}", "repositories_enumerated": 1} for org in ("Ascend", "cann")]
        repositories = [
            {
                "repository": source["organization_url"] + "/operators",
                "default_branch": "master",
                "head_revision": "a" * 40,
                "status": "covered_by_pinned_source",
                "source_tree_complete": True,
                "source_blobs_expected": 1,
                "source_blobs_scanned": 1,
            }
            for source in sources
        ]
        repository = repositories[0]["repository"]
        head = repositories[0]["head_revision"]
        self.pinned_report = {
            "contract_version": 1,
            "operator": "selected_op",
            "search_mode": PINNED_SOURCE_SEARCH_MODE,
            "source_scan_policy": SOURCE_SCAN_POLICY,
            "source_matcher_version": SOURCE_MATCHER_VERSION,
            "complete": True,
            "downloaded_repositories": False,
            "repository_source_coverage_verified": True,
            "repositories_expected": 2,
            "repositories_scanned": 2,
            "repositories_failed": 0,
            "sources": sources,
            "repositories": repositories,
            "enumeration_errors": [],
            "search_errors": [],
            "queries": ["selected_op"],
            "query_audits": [],
            "matches": [
                {
                    "query": "selected_op",
                    "repository": repository,
                    "path": "op kernel/source.cpp",
                    "branch": "master",
                    "revision": head,
                    "blob_sha": "c" * 40,
                    "match_count": 2,
                    "evidence_truncated": False,
                    "url": f"{repository}/blob/{head}/op%20kernel/source.cpp#L1",
                }
            ],
        }

    def test_pinned_source_accepts_complete_proof_with_or_without_matches(self):
        self.assertEqual(validate_community_report(self.pinned_report, require_scoped=True), [])
        self.pinned_report["matches"] = []
        self.pinned_report["repositories"][0].update(source_blobs_expected=0, source_blobs_scanned=0)
        self.assertEqual(validate_community_report(self.pinned_report, require_scoped=True), [])

    def test_pinned_source_rejects_missing_or_inconsistent_proof(self):
        for field in ("source_scan_policy", "source_matcher_version", "repository_source_coverage_verified", "enumeration_errors", "search_errors"):
            with self.subTest(field=field):
                report = deepcopy(self.pinned_report)
                del report[field]
                self.assertTrue(validate_community_report(report, require_scoped=True))
        report = self.pinned_report | {"source_matcher_version": "v1-unicode-0.0.0"}
        self.assertTrue(validate_community_report(report, require_scoped=True))
        for field, value in (("head_revision", "unknown"), ("source_tree_complete", False), ("source_blobs_scanned", 0), ("source_blobs_expected", True)):
            with self.subTest(field=field):
                report = deepcopy(self.pinned_report)
                report["repositories"][0][field] = value
                self.assertTrue(validate_community_report(report, require_scoped=True))

    def test_pinned_source_rejects_stale_or_unverified_matches(self):
        for field, value in (
            ("revision", "b" * 40),
            ("blob_sha", "unknown"),
            ("branch", "dev"),
            ("query", "untested_op"),
            ("path", "op kernel/../source.cpp"),
            ("evidence_truncated", True),
            ("url", "https://gitcode.com/Ascend/operators/blob/master/source.cpp"),
        ):
            with self.subTest(field=field):
                report = deepcopy(self.pinned_report)
                report["matches"][0][field] = value
                self.assertTrue(validate_community_report(report, require_scoped=True))


if __name__ == "__main__":
    unittest.main()
