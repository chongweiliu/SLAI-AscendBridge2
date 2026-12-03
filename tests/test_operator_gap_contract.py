import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_operator_acceptance import check_operators, validate_community_report
from scripts.check_operator_gap import load_gap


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
    def test_new_generation_requires_each_repository_query_and_head_comparison(self):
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
        self.assertEqual(validate_community_report(report, require_scoped=True), [])
        wrong_revision = queries[0] | {"index_revision": "wrong"}
        wrong_scope = report | {"query_audits": [wrong_revision, queries[1]]}
        self.assertTrue(any("revisions must match" in error for error in validate_community_report(wrong_scope, require_scoped=True)))
        queries[0]["head_delta"] = {"complete": False}
        self.assertTrue(any("complete comparison" in error for error in validate_community_report(report, require_scoped=True)))


if __name__ == "__main__":
    unittest.main()
