#!/usr/bin/env python3
"""Validate structured acceptance evidence for adaptation-local custom operators."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

try:
    from scripts.check_operator_gap import METHODS, OPERATOR_NAME, finite_number, load_gap, nonempty_local_file, nonempty_text, read_object, resolve_adaptation
except ModuleNotFoundError:
    from check_operator_gap import METHODS, OPERATOR_NAME, finite_number, load_gap, nonempty_local_file, nonempty_text, read_object, resolve_adaptation

MIN_REAL_WEIGHT_SAMPLES = 50
COMMUNITY_METHODS = {"gitcode_community", "ascend_community"}
REQUIRED_SOURCES = {
    "https://gitcode.com/Ascend",
    "https://gitcode.com/cann",
}


def _positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def complete_query_audit(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    pages_expected = item.get("pages_expected")
    pages_fetched = item.get("pages_fetched")
    results_expected = item.get("results_expected")
    results_fetched = item.get("results_fetched")
    return (
        item.get("complete") is True
        and item.get("is_truncated") is False
        and item.get("evidence_truncated") is False
        and type(pages_expected) is int
        and pages_expected >= 0
        and type(pages_fetched) is int
        and pages_fetched == max(1, pages_expected)
        and type(results_expected) is int
        and results_expected >= 0
        and type(results_fetched) is int
        and results_fetched == results_expected
    )


REPOSITORY_SEARCH_MODE = "gitcode_repository_code_search"
NAMESPACE_SEARCH_MODE = "gitcode_namespace_code_search"


def validate_community_report(report: dict, *, require_scoped: bool = False) -> list[str]:
    errors = []
    mode = report.get("search_mode")
    scoped = mode == REPOSITORY_SEARCH_MODE
    if report.get("contract_version") != 1 or mode not in (REPOSITORY_SEARCH_MODE, NAMESPACE_SEARCH_MODE):
        errors.append("community search report has an unsupported contract or search mode")
    if require_scoped and not scoped:
        errors.append("custom generation requires a verified repository-scoped search")
    if scoped and report.get("repository_query_coverage_verified") is not True:
        errors.append("community repository query coverage is unverified")
    if report.get("downloaded_repositories") is not False:
        errors.append("community search must not download repositories")
    if report.get("complete") is not True:
        errors.append("community search report is incomplete")
    if report.get("repositories_scanned") != report.get("repositories_expected"):
        errors.append("community search did not scan every enumerated repository")
    if report.get("repositories_failed") != 0:
        errors.append("community search report contains failed repositories")

    queries = report.get("queries")
    if not isinstance(queries, list) or not queries or not all(nonempty_text(query) for query in queries):
        errors.append("community search report has no valid queries")
        queries = []
    source_rows = report.get("sources")
    if not isinstance(source_rows, list) or any(not isinstance(item, dict) for item in source_rows):
        return [*errors, "community search report has invalid sources"]
    source_urls = {item["organization_url"] for item in source_rows if nonempty_text(item.get("organization_url"))}
    missing_sources = REQUIRED_SOURCES - source_urls
    if missing_sources:
        errors.append(f"community search report missing sources: {sorted(missing_sources)}")
    enumerated = sum(item.get("repositories_enumerated", 0) for item in source_rows if type(item.get("repositories_enumerated")) is int)
    expected = report.get("repositories_expected")
    if type(expected) is not int or expected <= 0 or enumerated != expected:
        errors.append("community search source counts do not match repositories_expected")

    repository_rows = report.get("repositories")
    status = "covered_by_repository_search" if scoped else "covered_by_namespace_search"
    if not isinstance(repository_rows, list) or len(repository_rows) != expected:
        return [*errors, "community search report does not contain one record per repository"]
    if any(not isinstance(item, dict) or item.get("status") != status or not nonempty_text(item.get("default_branch")) for item in repository_rows):
        return [*errors, "community search report contains an uncovered repository record"]

    if scoped:
        repos = {item["repository"]: item for item in repository_rows if nonempty_text(item.get("repository"))}
        if len(repos) != expected:
            errors.append("community repository search has missing or duplicate repositories")
        for source in source_rows:
            namespace = source.get("organization_url")
            if nonempty_text(namespace) and sum(url.casefold().startswith(namespace.casefold() + "/") for url in repos) != source.get("repositories_enumerated"):
                errors.append(f"community repository count differs from the inventory for {namespace}")
        for repo in repos.values():
            head, indexed = repo.get("head_revision"), repo.get("index_revision")
            if not nonempty_text(head) or not nonempty_text(indexed):
                errors.append("community repository evidence must identify the default branch HEAD and indexed revision")
        audit_key, scopes = "repository", repos
    else:
        audit_key = "organization"
        scopes = {source["organization"] for source in source_rows if nonempty_text(source.get("organization"))}

    query_audits = report.get("query_audits")
    if not isinstance(query_audits, list) or any(not isinstance(item, dict) or not nonempty_text(item.get(audit_key)) or not nonempty_text(item.get("query")) for item in query_audits):
        return [*errors, "community search report does not audit every source/query pair"]
    actual = {(item[audit_key], item["query"]) for item in query_audits}
    expected_audits = {(scope, query) for scope in scopes for query in queries}
    if actual != expected_audits or len(query_audits) != len(expected_audits):
        errors.append("community search report does not audit every source/query pair")
    if any(not complete_query_audit(item) for item in query_audits):
        errors.append(f"community {'repository' if scoped else 'namespace'} search is incomplete or truncated")

    if scoped:
        for item in query_audits:
            repo = repos.get(item["repository"])
            if repo is None:
                continue
            head, indexed = repo.get("head_revision"), repo.get("index_revision")
            if item.get("head_revision") != head or item.get("index_revision") != indexed:
                errors.append("community query revisions must match the repository evidence")
            if head != indexed:
                delta = item.get("head_delta")
                if not isinstance(delta, dict) or delta.get("complete") is not True:
                    errors.append("community search of a stale index requires a complete comparison to HEAD")

    matches = report.get("matches")
    if not isinstance(matches, list):
        errors.append("community search report has no structured matches list")
    elif any(not isinstance(item, dict) or item.get("evidence_truncated") is not False or not all(nonempty_text(item.get(field)) for field in ("repository", "path", "revision", "url")) for item in matches):
        errors.append("community search match evidence is incomplete or truncated")
    return errors


def check_community_report(base: Path, operator: str, path: object, *, require_scoped: bool) -> list[str]:
    if not OPERATOR_NAME.fullmatch(operator):
        return ["operator must be a single directory name"]
    if not nonempty_text(path):
        return ["search.community_report is required"]
    report_file = (base / path).resolve()
    operator_root = (base / "operators" / operator).resolve()
    if not operator_root.is_relative_to(base.resolve()) or not report_file.is_relative_to(operator_root):
        return ["search.community_report must be inside adaptation/operators/<operator>/"]
    try:
        report = read_object(report_file)
    except (OSError, ValueError) as exc:
        return [f"invalid community search report: {exc}"]
    errors = validate_community_report(report, require_scoped=require_scoped)
    if require_scoped and report.get("operator") != operator:
        errors.append("community report must match the operator")
    return errors


def validate_acceptance(data: dict[str, Any], base_dir: Path) -> list[str]:
    errors: list[str] = []
    operator_name = str(data.get("operator") or "").strip()
    operator_root = (base_dir / "operators" / operator_name).resolve()
    if data.get("contract_version") != 1:
        errors.append("contract_version must be 1")
    if not OPERATOR_NAME.fullmatch(operator_name):
        return ["operator must be a single directory name"]

    method = data.get("method", "cannbot")
    if not isinstance(method, str) or method not in METHODS:
        return ["unsupported operator resolution method"]
    if method != "cannbot":
        return errors

    search = data.get("search") if isinstance(data.get("search"), dict) else {}
    if search.get("torch_npu_native_interface_found") is not False:
        errors.append("custom operator requires torch_npu_native_interface_found=false")
    if not str(search.get("torch_npu_native_evidence") or "").strip():
        errors.append("search.torch_npu_native_evidence is required")
    if search.get("torch_npu_composed_implementation_used") is not False:
        errors.append("multiple torch_npu interfaces must not be composed to replace a missing native interface")
    if search.get("community_existing_implementation_found") is not False:
        errors.append("custom operator requires community_existing_implementation_found=false")
    if search.get("community_candidates_reviewed") is not True:
        errors.append("search.community_candidates_reviewed must be true")
    errors.extend(check_community_report(base_dir, operator_name, search.get("community_report"), require_scoped="method" in data))

    reference = data.get("reference") if isinstance(data.get("reference"), dict) else {}
    for field in ("implementation_source", "golden_implementation"):
        value = reference.get(field)
        if not isinstance(value, str) or not value:
            errors.append(f"reference.{field} is required")
            continue
        reference_path = (base_dir / value).resolve()
        try:
            reference_path.relative_to(operator_root)
        except ValueError:
            errors.append(f"reference.{field} must be inside adaptation/operators/<operator>/")
        if not reference_path.is_file() or reference_path.stat().st_size == 0:
            errors.append(f"reference.{field} missing or empty: {value}")

    build = data.get("build") if isinstance(data.get("build"), dict) else {}
    for field in ("shared_library", "registered_op"):
        if not build.get(field):
            errors.append(f"build.{field} is required")
    shared_library = build.get("shared_library")
    if nonempty_text(shared_library):
        library_path = (base_dir / shared_library).resolve()
        try:
            library_path.relative_to(operator_root)
        except ValueError:
            errors.append("build.shared_library must be inside adaptation/operators/<operator>/")
        if not library_path.is_file() or library_path.stat().st_size == 0:
            errors.append(f"build.shared_library missing or empty: {shared_library}")
    elif shared_library:
        errors.append("build.shared_library must be a path")
    for field in ("load_passed", "registration_passed"):
        if build.get(field) is not True:
            errors.append(f"build.{field} must be true")

    validation = data.get("validation") if isinstance(data.get("validation"), dict) else {}
    if validation.get("pretrained_weights") is not True:
        errors.append("validation.pretrained_weights must be true")
    if not isinstance(validation.get("sample_count"), int) or validation.get("sample_count", 0) < MIN_REAL_WEIGHT_SAMPLES:
        errors.append(f"validation.sample_count must be >= {MIN_REAL_WEIGHT_SAMPLES}")
    for field in (
        "golden_passed",
        "dtype_coverage_passed",
        "shape_coverage_passed",
        "non_contiguous_passed",
        "stream_consistency_passed",
        "thresholds_passed",
    ):
        if validation.get(field) is not True:
            errors.append(f"validation.{field} must be true")
    if not isinstance(validation.get("dtypes"), list) or not validation.get("dtypes"):
        errors.append("validation.dtypes must be a non-empty list")
    if not isinstance(validation.get("shapes"), list) or not validation.get("shapes"):
        errors.append("validation.shapes must be a non-empty list")
    if not isinstance(validation.get("repeat_calls"), int) or validation.get("repeat_calls", 0) < MIN_REAL_WEIGHT_SAMPLES:
        errors.append(f"validation.repeat_calls must be >= {MIN_REAL_WEIGHT_SAMPLES}")
    metrics = validation.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        errors.append("validation.metrics must contain measured accuracy values")
    elif not any(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in metrics.values()):
        errors.append("validation.metrics must contain at least one finite numeric measurement")

    integration = data.get("integration") if isinstance(data.get("integration"), dict) else {}
    if integration.get("enabled") is not True:
        errors.append("integration.enabled must be true")
    if integration.get("fallback_used") is not False:
        errors.append("integration.fallback_used must be false during acceptance")
    if not isinstance(integration.get("invocation_count"), int) or integration.get("invocation_count", 0) < MIN_REAL_WEIGHT_SAMPLES:
        errors.append(f"integration.invocation_count must be >= {MIN_REAL_WEIGHT_SAMPLES}")

    return errors


def _load_runtime_artifact(base: Path, path: object, label: str, errors: list[str]) -> dict:
    if not nonempty_local_file(base, path):
        errors.append(f"{label} must reference a nonempty local file")
        return {}
    try:
        return read_object(base / path)
    except (OSError, ValueError) as exc:
        errors.append(f"invalid {label}: {exc}")
        return {}


def validate_gap_resolution(data: dict, gap: dict, base: Path) -> list[str]:
    """Validate new operator work against the originating gap and runtime evidence."""
    errors = []
    for field in ("operator", "model_id", "stage"):
        if data.get(field) != gap[field]:
            errors.append(f"{field} must match operator_gap.json")
    method = data.get("method")
    if not isinstance(method, str) or method not in METHODS:
        return [*errors, "method must identify the actual repair"]
    resolution = data.get("resolution")
    if not isinstance(resolution, dict):
        resolution = {}
    if not nonempty_text(resolution.get("implementation")):
        errors.append("resolution.implementation must identify the replacement API or source")
    if method in COMMUNITY_METHODS and not nonempty_text(resolution.get("revision")):
        errors.append("community implementations must record the source revision")
    if method == "cannbot":
        build = data.get("build")
        if not isinstance(build, dict) or not nonempty_local_file(base, build.get("shared_library")):
            errors.append("CANNBot requires a nonempty adaptation-local library")
        if not isinstance(build, dict) or not nonempty_text(build.get("cannbot_commit")) or not nonempty_text(build.get("command")):
            errors.append("CANNBot requires the upstream commit and build command")

    validation = data.get("validation")
    if not isinstance(validation, dict):
        validation = {}
    measurement = _load_runtime_artifact(base, validation.get("artifact"), "validation.artifact", errors)
    metrics = measurement.get("metrics")
    thresholds = validation.get("thresholds")
    if not isinstance(metrics, dict) or not metrics or not isinstance(thresholds, dict) or not thresholds:
        errors.append("validation requires measured metrics and explicit thresholds")
    else:
        for name, bounds in thresholds.items():
            actual = metrics.get(name)
            if not finite_number(actual) or not isinstance(bounds, dict) or not bounds or set(bounds) - {"min", "max"}:
                errors.append(f"invalid accuracy measurement or bounds for {name}")
                continue
            if "min" in bounds and (not finite_number(bounds["min"]) or actual < bounds["min"]):
                errors.append(f"accuracy metric {name} is below its minimum")
            if "max" in bounds and (not finite_number(bounds["max"]) or actual > bounds["max"]):
                errors.append(f"accuracy metric {name} exceeds its maximum")

    integration = data.get("integration")
    if not isinstance(integration, dict):
        integration = {}
    runtime = _load_runtime_artifact(base, integration.get("artifact"), "integration.artifact", errors)
    for label, artifact in (("validation", measurement), ("integration", runtime)):
        if any(artifact.get(field) != gap[field] for field in ("model_id", "operator")):
            errors.append(f"{label} artifact must match the model and operator")
        if not nonempty_text(artifact.get("command")) or not nonempty_local_file(base, artifact.get("log")):
            errors.append(f"{label} artifact must record its command and a nonempty local log")
    if runtime.get("backend") != "npu" or runtime.get("implementation") != resolution.get("implementation"):
        errors.append("integration artifact must identify the selected implementation on NPU")
    invocations, fallbacks = runtime.get("invocation_count"), runtime.get("fallback_count")
    required_invocations = MIN_REAL_WEIGHT_SAMPLES if method == "cannbot" or gap["stage"] == "optimization" else 1
    if type(invocations) is not int or invocations < required_invocations or type(fallbacks) is not int or fallbacks != 0:
        errors.append(f"integration must record at least {required_invocations} actual invocations with zero fallback")
    if method == "cannbot" and integration.get("invocation_count") != invocations:
        errors.append("CANNBot integration invocation count must match the runtime artifact")

    if gap["stage"] == "optimization":
        baseline_path = integration.get("baseline_artifact")
        if baseline_path != gap["baseline"]["artifact"]:
            errors.append("integration must use the independent baseline recorded in the gap")
        baseline = _load_runtime_artifact(base, baseline_path, "integration.baseline_artifact", errors)
        if any(baseline.get(field) != gap[field] for field in ("model_id", "operator")):
            errors.append("baseline artifact must match the model and operator")
        if baseline.get("backend") != "npu" or not nonempty_text(baseline.get("command")) or not nonempty_local_file(base, baseline.get("log")):
            errors.append("baseline artifact must record its NPU backend, command and nonempty local log")
        if not nonempty_text(baseline.get("comparison_id")) or baseline.get("comparison_id") != runtime.get("comparison_id"):
            errors.append("baseline and perf must have the same workload comparison_id")
        baseline_time, perf_time = baseline.get("wall_clock_s"), runtime.get("wall_clock_s")
        if baseline_time != gap["baseline"]["wall_clock_s"]:
            errors.append("baseline wall clock must match the recorded gap evidence")
        if not finite_number(baseline_time) or not finite_number(perf_time) or not 0 < perf_time < baseline_time:
            errors.append("performance repair requires an independent baseline and measured wall-clock improvement")
        if baseline.get("replacement_enabled") is not False or runtime.get("replacement_enabled") is not True:
            errors.append("performance repair must compare replacement disabled and enabled")
        for artifact in (baseline, runtime):
            samples = artifact.get("sample_count")
            if type(samples) is not int or samples < MIN_REAL_WEIGHT_SAMPLES or artifact.get("pretrained_weights") is not True:
                errors.append("baseline and perf require at least 50 real-weight samples")
                break
        if baseline.get("sample_count") != runtime.get("sample_count"):
            errors.append("baseline and perf sample counts must match")
    return errors


def check_operators(adaptation: Path, *, stage: str | None = None, model_id: str | None = None, operator: str | None = None) -> list[tuple[Path, list[str]]]:
    adaptation = adaptation.resolve()
    operators = adaptation / "operators"
    results = []
    for directory in sorted(operators.iterdir()) if operators.is_dir() else []:
        if not directory.is_dir() or (operator is not None and directory.name != operator):
            continue
        manifest = directory / "acceptance.json"
        gap_path = directory / "operator_gap.json"
        gap = {}
        if gap_path.exists() or gap_path.is_symlink():
            gap, gap_errors = load_gap(adaptation, directory.name)
            if gap_errors:
                results.append((gap_path, gap_errors))
                continue
            if model_id is not None and model_id != gap["model_id"]:
                results.append((gap_path, ["gap report belongs to a different model"]))
                continue
            if stage in {"adaptation", "benchmark"} and gap["stage"] != "adaptation":
                continue
        elif not (manifest.is_file() or (directory / "op_kernel").is_dir() or (directory / "op_extension").is_dir()):
            # Searching for a candidate alone does not create a custom operator.
            continue

        try:
            if not manifest.resolve().is_relative_to(adaptation) or manifest.is_symlink():
                raise ValueError("acceptance manifest must be inside its operator directory")
            data = read_object(manifest)
            errors = validate_acceptance(data, adaptation)
            if data.get("operator") != directory.name:
                errors.append("manifest operator must match its directory name")
            if gap:
                errors.extend(validate_gap_resolution(data, gap, adaptation))
            elif "method" in data:
                errors.append("new operator manifests require operator_gap.json")
        except (OSError, RuntimeError, ValueError) as exc:
            errors = [str(exc)]
        results.append((manifest, errors))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapt", required=True, type=Path, help="Adaptation directory or name under adaptations/")
    parser.add_argument("--stage", choices=("adaptation", "benchmark", "optimization"))
    parser.add_argument("--model-id")
    parser.add_argument("--operator")
    parser.add_argument("--community-report", help="Check a repository-scoped report before starting custom generation")
    args = parser.parse_args()
    adaptation = resolve_adaptation(args.adapt)
    if args.community_report:
        if not args.operator:
            parser.error("--community-report requires --operator")
        errors = check_community_report(adaptation, args.operator, args.community_report, require_scoped=True)
        for error in errors:
            print(f"[operator-community] {error}")
        if not errors:
            print(f"[operator-community] report verified: {args.operator}")
        return int(bool(errors))
    results = check_operators(adaptation, stage=args.stage, model_id=args.model_id, operator=args.operator)
    if not results and (args.stage is None or args.operator is not None):
        print(f"[operator-acceptance] no operator acceptance evidence found under {adaptation / 'operators'}")
        return 1
    failures = 0
    for manifest, errors in results:
        if errors:
            failures += 1
            print(f"[operator-acceptance] FAIL {manifest}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"[operator-acceptance] PASS {manifest}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
