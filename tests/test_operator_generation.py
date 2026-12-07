import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_operator_acceptance import PINNED_SOURCE_SEARCH_MODE, SOURCE_SCAN_POLICY
from scripts.check_operator_generation import check_generation
from scripts.gitcode_blob_scan import SOURCE_MATCHER_VERSION


class OperatorGenerationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.operator = "sample_reduce"
        self.model = "org/model"
        self.directory = self.base / "operators" / self.operator
        self.directory.mkdir(parents=True)
        self.log = self.write("repro.log", "NPU backend reports sample_reduce unsupported\n")
        native_log = self.write("native.log", "No compatible private-use dispatch; torch_npu signature differs\n")
        community_review = self.write("TRIAGE.md", "Community source sums across the wrong dimension\n")
        self.identity = {"contract_version": 1, "operator": self.operator, "model_id": self.model, "stage": "adaptation"}
        self.gap = self.identity | {
            "kind": "unsupported",
            "callsite": "model.py:57",
            "command": "uv run --extra ascend python reproduce.py",
            "device": "npu:2",
            "inputs": [{"dtype": "bfloat16", "shape": [2, 16]}],
            "environment": {"profile": "project-npu", "python": "3.11", "torch": "2.7", "torch_npu": "2.7", "cann": "8.1"},
            "evidence": [self.log],
        }
        self.reproduction = self.identity | {
            "outcome": self.gap["kind"],
            "command": self.gap["command"],
            "callsite": self.gap["callsite"],
            "device": self.gap["device"],
            "exit_code": 1,
            "operator_error": "NPU backend reports sample_reduce unsupported",
            "log": self.log,
        }
        sources = [{"organization": org, "organization_url": f"https://gitcode.com/{org}", "repositories_enumerated": 1} for org in ("Ascend", "cann")]
        repos = [
            {"repository": source["organization_url"] + "/operators", "default_branch": "main", "head_revision": "a" * 40, "status": "covered_by_pinned_source", "source_tree_complete": True, "source_blobs_expected": 1, "source_blobs_scanned": 1}
            for source in sources
        ]
        url = repos[0]["repository"]
        head = repos[0]["head_revision"]
        identity = {"repository": url, "revision": head, "path": "reduce.cpp", "blob_sha": "b" * 40}
        hit = identity | {"branch": "main", "match_count": 1, "evidence_truncated": False, "url": f"{url}/blob/{head}/reduce.cpp#L2"}
        self.report = {
            "contract_version": 1,
            "operator": self.operator,
            "search_mode": PINNED_SOURCE_SEARCH_MODE,
            "source_scan_policy": SOURCE_SCAN_POLICY,
            "source_matcher_version": SOURCE_MATCHER_VERSION,
            "complete": True,
            "downloaded_repositories": False,
            "repository_source_coverage_verified": True,
            "repositories_expected": 2,
            "repositories_scanned": 2,
            "repositories_failed": 0,
            "enumeration_errors": [],
            "search_errors": [],
            "sources": sources,
            "repositories": repos,
            "queries": ["sample_reduce", "sample reduction"],
            "query_audits": [],
            "matches": [hit | {"query": name} for name in ("sample_reduce", "sample reduction")],
        }
        native = {"disposition": "rejected", "reason": "unsupported required semantics", "log": native_log}
        self.ready = self.identity | {
            "reproduction_artifact": str((self.directory / "repro.json").relative_to(self.base)),
            "native_probes": {"torch_native": native | {"api": "aten::sample_reduce"}, "torch_npu": native | {"api": "searched torch_npu reduction APIs"}},
            "community_candidates": [identity | {"disposition": "rejected", "reason": "wrong reduction dimension", "evidence": community_review}],
            "reference": {
                "implementation_source": self.write("upstream.cu", "__global__ void sample_reduce() {}\n"),
                "golden_implementation": self.write("golden.py", "def golden(x): return x.sum(-1)\n"),
                "call_contract": self.write("call_contract.md", "Reduce the last dimension on NPU.\n"),
            },
        }

    def write(self, name, value):
        path = self.directory / name
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
        return str(path.relative_to(self.base))

    def fixture(self):
        def digest(path):
            return hashlib.sha256((self.base / path).read_bytes()).hexdigest()

        gap_hash = digest(self.write("operator_gap.json", self.gap))
        search_hash = digest(self.write("community_search.json", self.report))
        self.write("generation_ready.json", self.ready | {"gap_sha256": gap_hash, "community_report_sha256": search_hash})
        self.write("repro.json", self.reproduction | {"gap_sha256": gap_hash})

    def validate(self, *, model=None, stage=None):
        return check_generation(self.base, self.operator, model or self.model, stage or self.identity["stage"])

    def test_identical_candidates_from_multiple_queries_need_one_evidenced_rejection(self):
        self.fixture()
        self.assertEqual(self.validate(), [])

    def test_community_hit_must_be_rejected_with_evidence(self):
        decision = self.ready["community_candidates"][0]
        for change, expected in (
            ({"disposition": "usable"}, "no evidenced rejection"),
            ({"evidence": "operators/sample_reduce/missing.log"}, "community candidate evidence"),
            ({"blob_sha": "f" * 40}, "have no disposition"),
        ):
            with self.subTest(change=change):
                self.ready["community_candidates"] = [decision | change]
                self.fixture()
                self.assertTrue(any(expected in error for error in self.validate()))
        self.ready["community_candidates"] = []
        self.fixture()
        self.assertTrue(any("1 community search candidate(s) have no disposition" in error for error in self.validate()))

    def test_readiness_binds_current_gap_and_search_bytes(self):
        self.fixture()
        for name, field in (("operator_gap.json", "gap_sha256"), ("community_search.json", "community_report_sha256")):
            path = self.directory / name
            with path.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            self.assertTrue(any(field in error for error in self.validate()))

    def test_report_without_gap_or_reproduction_cannot_authorize_generation(self):
        self.fixture()
        (self.directory / "operator_gap.json").unlink()
        self.assertTrue(any("operator_gap.json" in error for error in self.validate()))
        self.fixture()
        (self.directory / "repro.json").unlink()
        self.assertTrue(any("reproduction_artifact" in error for error in self.validate()))

    def test_model_stage_callsite_device_and_failure_must_match(self):
        self.reproduction.update(callsite="other.py:1", device="npu:0", exit_code=0)
        self.fixture()
        errors = self.validate(model="another/model", stage="optimization")
        for field in ("readiness.model_id", "readiness.stage", "reproduction.callsite", "reproduction.device", "reproduction.exit_code"):
            self.assertTrue(any(field in error for error in errors), errors)

    def test_hard_gap_can_be_captured_by_a_successful_controls_harness(self):
        self.reproduction.update(exit_code=0, failure_captured=True)
        self.fixture()
        self.assertEqual(self.validate(), [])
        self.reproduction["exit_code"] = 1
        del self.reproduction["operator_error"]
        self.fixture()
        self.assertTrue(any("reproduction.operator_error" in error for error in self.validate()))

    def test_native_logs_and_reference_files_are_required(self):
        self.ready["native_probes"]["torch_native"]["log"] = self.log + ".missing"
        (self.directory / "golden.py").write_text("", encoding="utf-8")
        self.fixture()
        errors = self.validate()
        self.assertTrue(any("native_probes.torch_native.log" in error for error in errors))
        self.assertTrue(any("reference.golden_implementation" in error for error in errors))

    def test_performance_baseline_and_fallback_trace_are_checked_without_minimum_samples(self):
        self.identity["stage"] = "optimization"
        self.ready["stage"] = "optimization"
        evidence = {"model_id": self.model, "operator": self.operator, "wall_clock_s": 0.75, "sample_count": 3}
        self.gap.update(stage="optimization", kind="cpu_fallback", baseline={"artifact": self.write("baseline.json", {}), "wall_clock_s": 0.75})
        self.reproduction.update(stage="optimization", outcome="cpu_fallback", exit_code=0)
        self.fixture()
        errors = self.validate()
        for field in ("fallback_tag", "reproduction.trace", "positive wall_clock_s"):
            self.assertTrue(any(field in error for error in errors), errors)
        self.write("baseline.json", evidence)
        self.reproduction.update(trace=self.write("trace.json", {"explicit_cpu_fallback": self.operator}), fallback_tag="explicit_cpu_fallback")
        self.fixture()
        self.assertEqual(self.validate(), [])


if __name__ == "__main__":
    unittest.main()
