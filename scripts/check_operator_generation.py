#!/usr/bin/env python3
"""Check that a verified operator gap is ready for CANNBot generation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

try:
    from scripts.check_operator_acceptance import validate_community_report
    from scripts.check_operator_gap import OPERATOR_NAME, STAGE_KINDS, finite_number, nonempty_local_file, nonempty_text, read_object, resolve_adaptation, validate_gap
except ModuleNotFoundError:
    from check_operator_acceptance import validate_community_report
    from check_operator_gap import OPERATOR_NAME, STAGE_KINDS, finite_number, nonempty_local_file, nonempty_text, read_object, resolve_adaptation, validate_gap

_CANDIDATE_ID = ("repository", "revision", "path", "blob_sha")
_NATIVE_ROUTES = ("torch_native", "torch_npu")
_FALLBACK_TAGS = ("explicit_cpu_fallback", "npu_to_cpu_and_cpu_compute")


def _proof_file(base: Path, operator_dir: Path, value: object, label: str, errors: list[str]) -> Path | None:
    if nonempty_text(value):
        relative = Path(value)
        if not relative.is_absolute() and ".." not in relative.parts:
            path = base / relative
            try:
                if path.resolve().is_relative_to(operator_dir) and not path.is_symlink() and path.is_file() and path.stat().st_size > 0:
                    return path
            except (OSError, RuntimeError):
                pass
    errors.append(f"{label} must reference a nonempty local file in the operator directory")
    return None


def _read_proof(base: Path, operator_dir: Path, value: object, label: str, errors: list[str]) -> tuple[dict, str] | None:
    path = _proof_file(base, operator_dir, value, label, errors)
    if path is not None:
        try:
            raw = path.read_bytes()
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
        except (OSError, ValueError) as exc:
            errors.append(f"invalid {label}: {exc}")
        else:
            return data, hashlib.sha256(raw).hexdigest()
    return None


def _check_identity(data: dict, expected: dict, label: str, errors: list[str]) -> None:
    if type(data.get("contract_version")) is not int or data["contract_version"] != 1:
        errors.append(f"{label}.contract_version must be 1")
    for key, value in expected.items():
        if data.get(key) != value:
            errors.append(f"{label}.{key} does not match the selected operator gap")


def _check_reproduction(base: Path, operator_dir: Path, ready: dict, gap: dict, identity: dict, gap_digest: str, errors: list[str]) -> None:
    proof = _read_proof(base, operator_dir, ready.get("reproduction_artifact"), "reproduction_artifact", errors)
    if proof is None:
        return
    reproduction, _digest = proof
    expected = identity | {key: gap.get(key) for key in ("callsite", "device", "command")} | {"gap_sha256": gap_digest, "outcome": gap.get("kind")}
    _check_identity(reproduction, expected, "reproduction", errors)
    exit_code = reproduction.get("exit_code")
    if type(exit_code) is not int:
        errors.append("reproduction.exit_code must record the integer process exit code")
    if gap.get("kind") == "unsupported":
        if not nonempty_text(reproduction.get("operator_error")):
            errors.append("reproduction.operator_error must record the observed unsupported NPU operation error")
        if type(exit_code) is int and exit_code == 0 and reproduction.get("failure_captured") is not True:
            errors.append("reproduction.exit_code=0 for an unsupported operator requires failure_captured=true")
    elif type(exit_code) is int and exit_code != 0:
        errors.append("reproduction.exit_code must be zero for a measured performance gap")
    _proof_file(base, operator_dir, reproduction.get("log"), "reproduction.log", errors)
    if gap.get("kind") == "cpu_fallback" and reproduction.get("fallback_tag") not in _FALLBACK_TAGS:
        errors.append("reproduction.fallback_tag must identify explicit CPU fallback or correlated NPU-to-CPU transfer and CPU compute")
    if identity["stage"] != "optimization":
        return
    _proof_file(base, operator_dir, reproduction.get("trace"), "optimization reproduction.trace", errors)

    baseline = gap.get("baseline")
    if not isinstance(baseline, dict) or not nonempty_local_file(base, baseline.get("artifact")):
        return  # The gap validator already reports this missing artifact.
    try:
        measurement = read_object(base / baseline["artifact"])
    except (OSError, ValueError) as exc:
        errors.append(f"optimization baseline is invalid: {exc}")
        return
    if any(measurement.get(key) != identity[key] for key in ("model_id", "operator")):
        errors.append("optimization baseline must identify the selected model and operator")
    wall_clock = measurement.get("wall_clock_s")
    if not finite_number(wall_clock) or wall_clock <= 0 or wall_clock != baseline.get("wall_clock_s"):
        errors.append("optimization baseline must record the same positive wall_clock_s as the gap")


def _check_native(base: Path, operator_dir: Path, ready: dict, errors: list[str]) -> None:
    probes = ready.get("native_probes")
    if not isinstance(probes, dict) or probes.keys() != set(_NATIVE_ROUTES):
        errors.append("native_probes must include torch_native and torch_npu")
        return
    for route in _NATIVE_ROUTES:
        probe = probes[route]
        label = f"native_probes.{route}"
        if not isinstance(probe, dict) or probe.get("disposition") != "rejected" or not all(nonempty_text(probe.get(key)) for key in ("api", "reason")):
            errors.append(f"{label} must reject the route and name the tested or searched API and reason")
            continue
        _proof_file(base, operator_dir, probe.get("log"), f"{label}.log", errors)


def _check_candidates(base: Path, operator_dir: Path, ready: dict, report: dict, errors: list[str]) -> None:
    decisions = ready.get("community_candidates")
    if not isinstance(decisions, list):
        errors.append("community_candidates must list all reviewed candidates")
        return
    expected = {tuple(hit[key] for key in _CANDIDATE_ID) for hit in report["matches"]}
    seen = set()
    for decision in decisions:
        if not isinstance(decision, dict) or not all(nonempty_text(decision.get(key)) for key in _CANDIDATE_ID):
            errors.append("community candidate needs its exact repository, revision, path and blob SHA")
            continue
        key = tuple(decision[field] for field in _CANDIDATE_ID)
        if key not in expected or key in seen:
            errors.append(f"unexpected or repeated community candidate: {decision['repository']} {decision['path']}")
            continue
        seen.add(key)
        if decision.get("disposition") != "rejected" or not nonempty_text(decision.get("reason")):
            errors.append(f"community candidate has no evidenced rejection: {decision['repository']} {decision['path']}")
        _proof_file(base, operator_dir, decision.get("evidence"), "community candidate evidence", errors)
    if missing := expected - seen:
        errors.append(f"{len(missing)} community search candidate(s) have no disposition")


def check_generation(adaptation: Path, operator: str, model_id: str, stage: str) -> list[str]:
    """Validate the selected model and stage before any generation is started."""
    if not OPERATOR_NAME.fullmatch(operator) or not nonempty_text(model_id) or stage not in STAGE_KINDS:
        return ["model, stage and operator must select one operator gap"]
    base = adaptation.resolve()
    directory = base / "operators" / operator
    try:
        if directory.resolve() != directory:
            return ["operator directory must be local and must not use symlinks"]
    except (OSError, RuntimeError) as exc:
        return [f"invalid operator directory: {exc}"]

    errors: list[str] = []
    files = ("generation_ready.json", "operator_gap.json", "community_search.json")
    documents = [_read_proof(base, directory, str((directory / name).relative_to(base)), name, errors) for name in files]
    if any(document is None for document in documents):
        return errors
    (ready, _ready_digest), (gap, gap_digest), (report, report_digest) = documents
    identity = {"operator": operator, "model_id": model_id, "stage": stage}
    _check_identity(ready, identity, "readiness", errors)
    _check_identity(gap, identity, "gap", errors)
    errors.extend(validate_gap(gap, base, operator))
    for field, digest in (("gap_sha256", gap_digest), ("community_report_sha256", report_digest)):
        if ready.get(field) != digest:
            errors.append(f"readiness.{field} does not match its current file")

    community_errors = validate_community_report(report, require_scoped=True)
    errors.extend(community_errors)
    if report.get("operator") != operator:
        errors.append("community report does not match the selected operator")
    if not community_errors:
        _check_candidates(base, directory, ready, report, errors)
    _check_reproduction(base, directory, ready, gap, identity, gap_digest, errors)
    _check_native(base, directory, ready, errors)
    reference = ready.get("reference")
    reference = reference if isinstance(reference, dict) else {}
    for field in ("implementation_source", "golden_implementation", "call_contract"):
        _proof_file(base, directory, reference.get(field), f"reference.{field}", errors)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapt", required=True, type=Path)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--stage", required=True, choices=tuple(STAGE_KINDS))
    args = parser.parse_args()
    errors = check_generation(resolve_adaptation(args.adapt), args.operator, args.model_id, args.stage)
    for error in errors:
        print(f"[operator-generation] {error}")
    if not errors:
        print(f"[operator-generation] ready for CANNBot: {args.model_id} {args.stage} {args.operator}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
